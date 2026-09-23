"""Query router: classify the question, then retrieve the way that question needs.

Built as a LangGraph state machine rather than a function because query
decomposition comes next, and that genuinely branches — decompose, retrieve per
sub-question, merge, synthesise. Building the router as a graph node now means
decomposition slots in rather than requiring a rewrite. As a single classify-
then-retrieve path it is admittedly more machinery than a function call.

WHY ROUTE AT ALL
The eval says different question types want different retrieval depth. Lookup
scored 0.92 at top_k=5 and 0.95 at 15 — a small gain for triple the context.
Multihop went 0.45 to 0.70 at 15, because it needs both source chunks in the
window and they rank 6-11. A single global top_k either starves multihop or
makes every simple question pay 4,500 prompt tokens and ~4s of latency.

Routing is also the only way to reach the SQL path, which answers aggregate and
cross-version questions vector retrieval cannot touch.

CLASSIFICATION COST
Keyword matching runs first and is free. The LLM classifier only fires when
keywords are inconclusive, which keeps the common cases fast. Every golden
question carries its true category, so router accuracy is directly measurable —
see scripts/router_accuracy.py.
"""

import json
import re
from dataclasses import dataclass
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import AsyncOpenAI

from src.agents.sql_agent import sql_query
from src.common import cache
from src.common.db import get_conn
from src.common.settings import settings
from src.common.usage import add_usage
from src.embeddings.embedder import embed_texts
from src.generation.answer import generate_answer
from src.retrieval.hybrid import hybrid_search

Route = Literal["simple", "multihop", "sql"]

ROUTER_MODEL = "gpt-4o-mini"


@dataclass(frozen=True)
class RouteConfig:
    """What each route changes. top_k is the lever that matters — it trades
    tokens and latency against recall, and the right trade differs by question
    type."""

    top_k: int
    use_sql: bool = False


ROUTES: dict[Route, RouteConfig] = {
    # Two routes for retrieval, not three. The classifier could not reliably
    # separate "simple" from "table" — and reading the misroutes, it was right
    # not to: "what is the default port the kube-apiserver listens on" is the
    # same question shape whether the answer sits in prose or a table. The
    # golden labels reflect how each question was generated, not how it should
    # be retrieved. With no measured accuracy difference between top_k 5 and 10,
    # a third route bought nothing but misclassification.
    "simple": RouteConfig(top_k=5),
    "multihop": RouteConfig(top_k=15),
    "sql": RouteConfig(top_k=0, use_sql=True),
}


# --- keyword pre-classification -------------------------------------------
# Free, instant, and unambiguous where it fires. The SQL patterns are the ones
# worth catching here: aggregate language is distinctive, and an LLM call to
# recognise "how many" is wasted money.

SQL_PATTERNS = (
    r"\bhow many\b",
    r"\bcount\b",
    r"\blist all\b",
    r"\bwhich .* (were|are) (alpha|beta|stable|deprecated)\b",
    r"\bfeature gates?\b.*\b(stable|alpha|beta|deprecated|graduated)\b",
    r"\b(stable|alpha|beta|deprecated)\b.*\bfeature gates?\b",
)

MULTIHOP_PATTERNS = (
    r"\band what\b",
    r"\band how\b",
    r"\bas well as\b",
    r"\bwhat are the (implications|considerations|differences)\b",
    r"\bhow (do|does) .* (and|while|when) .*\?",
)

_sql_re = re.compile("|".join(SQL_PATTERNS), re.IGNORECASE)
_multihop_re = re.compile("|".join(MULTIHOP_PATTERNS), re.IGNORECASE)


# Aggregate phrasing alone over-triggers: "list all Secrets currently in use by
# a pod" is not a SQL question. Both an aggregate cue AND a feature-gate term
# must be present.
SQL_AGGREGATE = re.compile(
    r"\b(how many|count|list all|which .*(were|are)|compare)\b", re.IGNORECASE
)
SQL_SUBJECT = re.compile(
    r"\bfeature gates?\b|\b(alpha|beta|stable|deprecated|graduated)\b", re.IGNORECASE
)


def keyword_route(question: str) -> Route | None:
    if SQL_AGGREGATE.search(question) and SQL_SUBJECT.search(question):
        return "sql"
    if _multihop_re.search(question):
        return "multihop"
    return None


CLASSIFY_PROMPT = """Classify a documentation question into exactly one route.

simple    — answerable from a single passage. One fact: a default value, a
            definition, what a command does, a parameter's meaning. This is the
            default; choose it unless the question clearly needs more.
multihop  — needs information from two or more separate sections to answer
            completely. Answering from one alone would be incomplete, not just
            shorter.
sql       — aggregate or cross-version questions about Kubernetes FEATURE GATES
            specifically: counts, which gates changed stage between versions.
            Do not route here for any other subject.

Return JSON only: {"route": "simple|multihop|sql"}"""


_client: AsyncOpenAI | None = None


def get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client


async def llm_route(question: str) -> Route:
    resp = await get_client().chat.completions.create(
        model=ROUTER_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": CLASSIFY_PROMPT},
            {"role": "user", "content": question},
        ],
    )
    usage = {
        "prompt_tokens": resp.usage.prompt_tokens,
        "completion_tokens": resp.usage.completion_tokens,
    }
    raw = resp.choices[0].message.content.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        route = json.loads(raw).get("route")
    except json.JSONDecodeError:
        route = None
    # Unknown or malformed output falls back to simple rather than failing —
    # a misrouted answer beats no answer.
    return (route if route in ROUTES else "simple"), usage


async def classify(question: str) -> tuple[Route, dict]:
    """Keyword routing is free, so it reports zero usage."""
    route = keyword_route(question)
    if route:
        return route, {}
    return await llm_route(question)


# --- graph ------------------------------------------------------------------


class RouterState(TypedDict, total=False):
    question: str
    pipeline: str
    tenant_id: int
    product: str | None
    version: str | None
    route: Route
    chunks: list[dict]
    answer: str
    usage: dict
    sql: str | None
    cached: bool
    cache_similarity: float


async def classify_node(state: RouterState) -> RouterState:
    route, usage = await classify(state["question"])
    return {**state, "route": route, "usage": usage}


async def retrieve_node(state: RouterState) -> RouterState:
    cfg = ROUTES[state["route"]]
    async with get_conn() as conn:
        chunks = await hybrid_search(
            conn,
            state["question"],
            tenant_id=state["tenant_id"],
            pipeline=state["pipeline"],
            top_k=cfg.top_k,
            product=state.get("product"),
            version=state.get("version"),
        )
    return {**state, "chunks": chunks}


async def generate_node(state: RouterState) -> RouterState:
    answer, usage = await generate_answer(state["question"], state["chunks"])
    return {**state, "answer": answer, "usage": add_usage(state.get("usage"), usage)}


async def sql_node(state: RouterState) -> RouterState:
    answer, usage, sql = await sql_query(state["question"])
    return {
        **state,
        "answer": answer,
        "usage": add_usage(state.get("usage"), usage),
        "sql": sql,
        "chunks": [],
    }


def route_edge(state: RouterState) -> str:
    return "sql" if ROUTES[state["route"]].use_sql else "retrieve"


def build_graph():
    graph = StateGraph(RouterState)
    graph.add_node("classify", classify_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("sql", sql_node)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", route_edge, {"retrieve": "retrieve", "sql": "sql"})
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    graph.add_edge("sql", END)

    return graph.compile()


_graph = None


def get_graph():
    """Compiled once. Compilation is cheap but not free, and this runs per
    request."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


async def route_and_answer(
    question: str,
    tenant_id: int,
    pipeline: str,
    product: str | None = None,
    version: str | None = None,
) -> RouterState:
    """Semantic cache in front of the graph.

    The check sits here rather than as a graph node so a hit skips
    classification as well as retrieval and generation — the whole point is
    ~5ms instead of ~4.7s, and a node would still pay for classification.

    This embeds the question a second time on a miss: the retrievers embed
    internally. bge-small on CPU is a few milliseconds, which is not worth
    restructuring the retrieval signatures to avoid.
    """
    embedding = embed_texts([question])[0]

    hit = await cache.lookup(question, embedding, pipeline, product, version)
    if hit:
        return {
            "question": question,
            "pipeline": pipeline,
            "tenant_id": tenant_id,
            "product": product,
            "version": version,
            "route": hit.get("route"),
            "answer": hit["answer"],
            "chunks": hit.get("chunks") or [],
            "sql": hit.get("sql"),
            # Zeroed deliberately. Replaying the original usage would bill the
            # dashboard for tokens this request never spent.
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
            "cached": True,
            "cache_similarity": hit.get("cache_similarity"),
        }

    state = await get_graph().ainvoke(
        {
            "question": question,
            "pipeline": pipeline,
            "tenant_id": tenant_id,
            "product": product,
            "version": version,
        }
    )

    if cache.cacheable(state.get("answer"), state.get("route"), state.get("sql")):
        await cache.store(
            question,
            embedding,
            pipeline,
            product,
            version,
            payload={
                "answer": state["answer"],
                "chunks": state.get("chunks") or [],
                "route": state.get("route"),
                "sql": state.get("sql"),
            },
            route=state.get("route"),
        )

    return {**state, "cached": False}
