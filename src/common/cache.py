"""Semantic answer cache backed by RediSearch vector similarity.

An exact-match cache is nearly useless here: "what is the default max_wal_size"
and "what's max_wal_size default" are the same question and different strings.
Embedding the question and doing a nearest-neighbour lookup catches both.

THRESHOLD
0.93 cosine similarity, derived from the golden set rather than guessed. Across
all 8,515 question pairs, the closest pair with *different* answers and the same
scope sits at 0.8335 (kube-proxy default mode vs kube-apiserver default port);
the closest across scopes is 0.8801. Everything above 0.85 is a pair of
unanswerable questions that share the same expected answer, where a cache hit is
correct. 0.93 leaves a wide margin over the danger line.

The golden set is adversarially diverse — it was built to cover distinct facts —
so real traffic will produce closer pairs than anything measured here. That
argues for keeping the margin wide rather than tuning for hit rate.

SCOPE
Cache entries are namespaced by (cache_version, pipeline, product, version) and
the scope is also a TAG field, so the KNN search filters before it searches. A
PostgreSQL 13 question can never match a PostgreSQL 16 entry regardless of how
similar the text is. On a corpus that deliberately holds two versions of each
product, that isolation is load-bearing — the threshold alone should not be the
only thing preventing version confusion.

INVALIDATION
cache_version is part of the key prefix. Bump it when the prompt, model,
chunking or retrieval changes and the whole cache is logically flushed without
touching Redis. TTL is a memory bound, not the invalidation mechanism.
"""

import hashlib
import json
import logging
import time

import numpy as np
import redis.asyncio as redis
from redis.commands.search.field import TagField, TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from src.common.settings import settings

log = logging.getLogger(__name__)

INDEX_NAME = "idx:qcache"
KEY_PREFIX = "qcache:"
EMBED_DIM = 384  # bge-small-en-v1.5

_client: redis.Redis | None = None


def get_client() -> redis.Redis:
    global _client
    if _client is None:
        _client = redis.from_url(settings.redis_url, decode_responses=False)
    return _client


def _scope(pipeline: str, product: str | None, version: str | None) -> str:
    """Scope tag. 'any' rather than empty so the TAG filter always matches
    something — an empty TAG value is not indexable."""
    return f"{settings.cache_version}|{pipeline}|{product or 'any'}|{version or 'any'}"


def _key(scope: str, question: str) -> str:
    h = hashlib.sha1(question.strip().lower().encode()).hexdigest()[:16]
    return f"{KEY_PREFIX}{scope}|{h}"


def _vec(embedding: list[float]) -> bytes:
    v = np.asarray(embedding, dtype=np.float32)
    v /= np.linalg.norm(v) or 1.0  # normalise: cosine distance assumes unit vectors
    return v.tobytes()


async def ensure_index() -> None:
    """Create the index if absent. Safe to call on every startup."""
    r = get_client()
    try:
        await r.ft(INDEX_NAME).info()
        return
    except Exception:
        pass

    schema = (
        TagField("scope"),
        TextField("question"),
        VectorField(
            "embedding",
            "HNSW",
            {"TYPE": "FLOAT32", "DIM": EMBED_DIM, "DISTANCE_METRIC": "COSINE"},
        ),
    )
    await r.ft(INDEX_NAME).create_index(
        schema,
        definition=IndexDefinition(prefix=[KEY_PREFIX], index_type=IndexType.HASH),
    )


async def lookup(
    question: str,
    embedding: list[float],
    pipeline: str,
    product: str | None,
    version: str | None,
) -> dict | None:
    """Nearest cached answer within the same scope, or None.

    RediSearch returns cosine *distance*, so the comparison is inverted:
    similarity 0.93 means distance <= 0.07. Easy to get backwards.
    """
    if not settings.cache_enabled:
        return None

    scope = _scope(pipeline, product, version)
    escaped = scope.replace("|", "\\|")
    q = (
        Query(f"(@scope:{{{escaped}}})=>[KNN 1 @embedding $vec AS dist]")
        .sort_by("dist")
        .return_fields("body", "dist", "question")
        .dialect(2)
    )
    try:
        res = await get_client().ft(INDEX_NAME).search(q, {"vec": _vec(embedding)})
    except Exception as exc:
        # A cache failure must never break a query — but silent is not the
        # same as safe, so it's worth knowing when Redis is unreachable or the
        # index is missing.
        log.warning("cache lookup failed: %s", exc)
        return None

    if not res.docs:
        return None

    doc = res.docs[0]
    distance = float(doc.dist)
    if distance > (1.0 - settings.cache_threshold):
        return None

    payload = json.loads(doc.body)
    payload["cache_similarity"] = round(1.0 - distance, 4)
    payload["cache_matched_question"] = (
        doc.question.decode() if isinstance(doc.question, bytes) else doc.question
    )
    return payload


async def store(
    question: str,
    embedding: list[float],
    pipeline: str,
    product: str | None,
    version: str | None,
    payload: dict,
    route: str | None = None,
) -> None:
    """Cache an answer. Failures are swallowed — caching is an optimisation."""
    if not settings.cache_enabled:
        return

    scope = _scope(pipeline, product, version)
    ttl = settings.cache_ttl_sql_seconds if route == "sql" else settings.cache_ttl_seconds
    body = {**payload, "cached_at": int(time.time()), "route": route}

    try:
        key = _key(scope, question)
        await get_client().hset(
            key,
            mapping={
                "scope": scope,
                "question": question,
                "embedding": _vec(embedding),
                # Named "body", not "payload" — RediSearch's Document object
                # reserves "payload" as a constructor kwarg (WITHPAYLOADS), and
                # a return field of the same name collides with it, raising
                # "got multiple values for keyword argument 'payload'".
                "body": json.dumps(body),
            },
        )
        await get_client().expire(key, ttl)
    except Exception as exc:
        log.warning("cache store failed: %s", exc)


def cacheable(answer: str | None, route: str | None, sql: str | None) -> bool:
    """Whether an answer is worth caching.

    Do not cache failures. A stored "no relevant content found" would be
    served for the full TTL, turning one bad retrieval into a day of them.
    Shared between the graph path (route_and_answer) and the streaming path
    (/query/stream), which reach an answer through different code but must
    agree on what gets stored.
    """
    text = (answer or "").strip()
    if not text or text.startswith("No relevant content found"):
        return False
    if route == "sql" and not sql:
        return False  # CANNOT_ANSWER or a validation failure
    return True


async def stats() -> dict:
    """Entry count, for the cost dashboard."""
    try:
        info = await get_client().ft(INDEX_NAME).info()
        return {"entries": int(info["num_docs"])}
    except Exception:
        return {"entries": 0}
