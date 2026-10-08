import json
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from src.agents.meta import answer_meta, classify
from src.agents.router import ROUTES, route_and_answer
from src.agents.router import classify as classify_route
from src.agents.sql_agent import sql_query
from src.api.schemas import Citation, QueryRequest, QueryResponse, UploadResponse
from src.common import cache
from src.common.cache import ensure_index
from src.common.config import get_pipeline
from src.common.db import close_pool, get_conn, open_pool
from src.common.settings import settings
from src.common.usage import add_usage, queries_today, record_usage
from src.common.usage import stats as usage_stats
from src.embeddings.embedder import embed_texts
from src.generation.answer import generate_answer, generate_answer_stream
from src.retrieval.dense import dense_search
from src.retrieval.hybrid import hybrid_search


@asynccontextmanager
async def lifespan(app: FastAPI):
    await open_pool()
    await ensure_index()
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    yield
    await close_pool()


app = FastAPI(title="DocIntel", version="0.1.0", lifespan=lifespan)

# Rate limiting must be wired after the app exists.
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


def _sse(event: str, data: dict) -> str:
    """Format one server-sent event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/health")
async def health():
    async with get_conn() as conn:
        cur = await conn.execute("SELECT 1")
        await cur.fetchone()
    return {"status": "ok", "pipeline": settings.pipeline_version}


async def _tenant_id(conn, slug: str) -> int:
    cur = await conn.execute("SELECT id FROM tenants WHERE slug = %s", (slug,))
    row = await cur.fetchone()
    if not row:
        raise HTTPException(404, f"unknown tenant: {slug}")
    return row[0]


@app.post("/upload", response_model=UploadResponse)
async def upload(
    file: UploadFile = File(...),
    tenant_slug: str = Form("demo"),
    product: str | None = Form(None),
    version: str | None = Form(None),
):
    if not file.filename.lower().endswith((".pdf", ".md", ".txt")):
        raise HTTPException(400, "only .pdf, .md, .txt supported")

    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"file exceeds {settings.max_upload_mb}MB")

    dest = Path(settings.upload_dir) / f"{uuid.uuid4().hex}_{file.filename}"
    dest.write_bytes(data)

    async with get_conn() as conn:
        tid = await _tenant_id(conn, tenant_slug)
        cur = await conn.execute(
            """
            INSERT INTO documents (tenant_id, title, source_path, product, version, doc_type)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, source_path) DO UPDATE SET title = EXCLUDED.title
            RETURNING id
            """,
            (tid, file.filename, str(dest), product, version, dest.suffix.lstrip(".")),
        )
        doc_id = (await cur.fetchone())[0]

    return UploadResponse(
        document_id=doc_id,
        title=file.filename,
        tenant_slug=tenant_slug,
        status="stored",
    )


@app.post("/query", response_model=QueryResponse)
@limiter.limit("10/minute;100/day")
async def query(request: Request, req: QueryRequest):
    started = time.perf_counter()
    pipeline = req.pipeline or settings.pipeline_version

    intent = classify(req.question)

    async with get_conn() as conn:
        tid = await _tenant_id(conn, req.tenant_slug)

        # Meta questions (greetings, capabilities, corpus inventory) are answered
        # from the database and never reach the LLM, so they cost nothing and do
        # not consume the daily budget.
        if intent:
            answer = await answer_meta(conn, intent, tid, pipeline)
            return QueryResponse(
                answer=answer,
                citations=[],
                pipeline=pipeline,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )

        # Check the daily ceiling before spending anything. The OpenAI spend cap
        # protects the wallet; this protects availability — without it a traffic
        # burst could exhaust the balance and take the public demo offline.
        if await queries_today(conn) >= settings.daily_query_limit:
            raise HTTPException(
                429,
                "This demo has reached its daily query limit. Please try again tomorrow.",
            )

        # chunks = await dense_search(
        #     conn,
        #     req.question,
        #     tid,
        #     pipeline,
        #     top_k=req.top_k,
        #     product=req.product,
        #     version=req.version,
        # )

        # Retrieval strategy comes from the pipeline config, so v0 stays
        # dense-only as the baseline while v1 uses hybrid dense + keyword.
        cfg = get_pipeline(pipeline)
        search = hybrid_search if cfg.retrieval == "hybrid" else dense_search
        chunks = await search(
            conn,
            req.question,
            tid,
            pipeline,
            top_k=req.top_k,
            product=req.product,
            version=req.version,
        )

    # Connection released before the slow LLM call so it is not held from the pool
    # for several seconds.
    answer, usage = await generate_answer(req.question, chunks)
    latency_ms = int((time.perf_counter() - started) * 1000)

    # The router classifies the question and retrieves the way that question
    # needs — top_k 5 for single-fact lookups, 15 for multi-hop, or the SQL
    # path for feature-gate aggregates. A single global top_k either starves
    # multi-hop or makes every simple question pay 4,500 prompt tokens.
    state = await route_and_answer(
        req.question,
        tenant_id=tid,
        pipeline=pipeline,
        product=req.product,
        version=req.version,
    )

    answer = state["answer"]
    chunks = state.get("chunks", [])
    usage = state.get("usage", {})
    latency_ms = int((time.perf_counter() - started) * 1000)

    async with get_conn() as conn:
        await record_usage(
            conn,
            tid,
            pipeline,
            settings.llm_model,
            usage,
            latency_ms,
            cached=state.get("cached", False),
            route=state.get("route"),
        )

    return QueryResponse(
        answer=answer,
        citations=[
            Citation(
                chunk_id=c["chunk_id"],
                document_title=f"{c['product']} {c['version']}",
                page_number=c.get("page_number"),
                product=c.get("product"),
                version=c.get("version"),
                snippet=c["content"][:200],
            )
            for c in chunks
        ],
        pipeline=pipeline,
        latency_ms=latency_ms,
        route=state.get("route"),
        sql=state.get("sql"),
        cached=state.get("cached", False),
        cache_similarity=state.get("cache_similarity"),
    )


@app.post("/query/stream")
@limiter.limit("10/minute;100/day")
async def query_stream(request: Request, req: QueryRequest):
    """Server-sent events version of /query.

    Citations are emitted first — they are known once retrieval finishes, before
    the LLM is called — then answer tokens as they arrive, then a final event
    with timing. The buffered /query endpoint is unchanged; the eval suite uses
    it and gains nothing from streaming.

    route_and_answer returns a completed state, which does not fit a stream that
    needs tokens as they arrive — so the semantic cache check, classification,
    and generation all happen here directly instead of via the router graph.
    A cache hit short-circuits before classification, same placement and reason
    as route_and_answer's (see its docstring). simple/multihop retrieve at the
    router's top_k and stream generation as usual. sql has no chunks and no
    token stream (its answer comes whole from sql_query), so it is handled
    separately: the full answer goes out as one token frame, plus an sql event
    carrying the query itself — for a route that generates SQL, showing the
    query is the citation.
    """
    started = time.perf_counter()
    pipeline = req.pipeline or settings.pipeline_version
    intent = classify(req.question)

    async def event_stream():
        async with get_conn() as conn:
            tid = await _tenant_id(conn, req.tenant_slug)

            if intent:
                answer = await answer_meta(conn, intent, tid, pipeline)
                yield _sse("token", {"text": answer})
                yield _sse(
                    "done",
                    {
                        "pipeline": pipeline,
                        "latency_ms": int((time.perf_counter() - started) * 1000),
                    },
                )
                return

            if await queries_today(conn) >= settings.daily_query_limit:
                yield _sse(
                    "error",
                    {
                        "message": "This demo has reached its daily query limit. "
                        "Please try again tomorrow.",
                    },
                )
                return

            # Semantic cache in front of classification, mirroring
            # route_and_answer — a hit skips classification, retrieval and
            # generation entirely. Computed here rather than reused from
            # route_and_answer because this path streams tokens as they
            # arrive, which a completed RouterState cannot do.
            embedding = embed_texts([req.question])[0]
            hit = await cache.lookup(req.question, embedding, pipeline, req.product, req.version)
            if hit:
                citations = [
                    {
                        "chunk_id": c["chunk_id"],
                        "document_title": f"{c['product']} {c['version']}",
                        "page_number": c.get("page_number"),
                        "product": c.get("product"),
                        "version": c.get("version"),
                        "snippet": c["content"][:200],
                    }
                    for c in (hit.get("chunks") or [])
                ]
                yield _sse("citations", {"citations": citations})
                if hit.get("sql"):
                    yield _sse("sql", {"sql": hit["sql"]})
                yield _sse("token", {"text": hit["answer"]})
                latency_ms = int((time.perf_counter() - started) * 1000)
                # Zeroed deliberately — replaying the original usage would
                # bill the dashboard for tokens this request never spent.
                await record_usage(
                    conn,
                    tid,
                    pipeline,
                    settings.llm_model,
                    {"prompt_tokens": 0, "completion_tokens": 0},
                    latency_ms,
                    cached=True,
                    route=hit.get("route"),
                )
                yield _sse(
                    "done",
                    {
                        "pipeline": pipeline,
                        "latency_ms": latency_ms,
                        "route": hit.get("route"),
                        "cached": True,
                        "cache_similarity": hit.get("cache_similarity"),
                    },
                )
                return

            route, classify_usage = await classify_route(req.question)
            route_cfg = ROUTES[route]

            if route_cfg.use_sql:
                answer, usage, sql = await sql_query(req.question)
                yield _sse("citations", {"citations": []})
                if sql:
                    yield _sse("sql", {"sql": sql})
                yield _sse("token", {"text": answer})
                latency_ms = int((time.perf_counter() - started) * 1000)
                await record_usage(
                    conn,
                    tid,
                    pipeline,
                    settings.llm_model,
                    add_usage(classify_usage, usage),
                    latency_ms,
                    cached=False,
                    route=route,
                )
                if cache.cacheable(answer, route, sql):
                    await cache.store(
                        req.question,
                        embedding,
                        pipeline,
                        req.product,
                        req.version,
                        payload={"answer": answer, "chunks": [], "route": route, "sql": sql},
                        route=route,
                    )
                yield _sse(
                    "done",
                    {
                        "pipeline": pipeline,
                        "latency_ms": latency_ms,
                        "route": route,
                        "top_k": route_cfg.top_k,
                        "cached": False,
                        "cache_similarity": None,
                    },
                )
                return

            cfg = get_pipeline(pipeline)
            search = hybrid_search if cfg.retrieval == "hybrid" else dense_search
            chunks = await search(
                conn,
                req.question,
                tid,
                pipeline,
                top_k=route_cfg.top_k,
                product=req.product,
                version=req.version,
            )

        # Citations go out before the LLM call, so sources appear while the
        # answer is still being generated.
        yield _sse(
            "citations",
            {
                "citations": [
                    {
                        "chunk_id": c["chunk_id"],
                        "document_title": f"{c['product']} {c['version']}",
                        "page_number": c.get("page_number"),
                        "product": c.get("product"),
                        "version": c.get("version"),
                        "snippet": c["content"][:200],
                    }
                    for c in chunks
                ]
            },
        )

        usage: dict = {}
        answer_parts: list[str] = []
        async for kind, payload in generate_answer_stream(req.question, chunks):
            if kind == "token":
                answer_parts.append(payload)
                yield _sse("token", {"text": payload})
            else:
                usage = payload

        answer = "".join(answer_parts)
        latency_ms = int((time.perf_counter() - started) * 1000)
        async with get_conn() as conn:
            await record_usage(
                conn,
                tid,
                pipeline,
                settings.llm_model,
                add_usage(classify_usage, usage),
                latency_ms,
                cached=False,
                route=route,
            )

        if cache.cacheable(answer, route, None):
            await cache.store(
                req.question,
                embedding,
                pipeline,
                req.product,
                req.version,
                payload={"answer": answer, "chunks": chunks, "route": route, "sql": None},
                route=route,
            )

        yield _sse(
            "done",
            {
                "pipeline": pipeline,
                "latency_ms": latency_ms,
                "route": route,
                "top_k": route_cfg.top_k,
                "cached": False,
                "cache_similarity": None,
            },
        )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/stats")
async def stats_endpoint(days: int = 7):
    async with get_conn() as conn:
        return await usage_stats(conn, days=days)


# src/api/main.py -> src/api -> src -> repo root
ROOT = Path(__file__).resolve().parents[2]
EVAL_REPORT = ROOT / "eval" / "dashboard.html"


@app.get("/eval", response_class=HTMLResponse)
async def eval_report():
    """Static evaluation report, regenerated by scripts/build_eval_dashboard.py."""
    if not EVAL_REPORT.exists():
        return HTMLResponse("<p>No evaluation report generated yet.</p>", status_code=404)
    return FileResponse(EVAL_REPORT, media_type="text/html")
