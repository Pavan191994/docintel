"""Hybrid retrieval: dense vector search fused with BM25-style keyword search.

Dense embeddings encode meaning and fail on literal identifiers. The v0 baseline
returned five wrong chunks for "--registry-qps" with similarity scores spread
across 0.014 — no discrimination at all, because a CLI flag has almost no
semantic content to embed. Postgres full-text search matches it exactly.

Fusion is Reciprocal Rank Fusion rather than weighted score blending: dense
cosine similarity (clustered around 0.7-0.8) and ts_rank (unbounded, different
scale) are not comparable, and normalising tightly-clustered dense scores
amplifies noise. RRF uses only rank position, which sidesteps both problems.
"""

from src.common.config import get_pipeline
from src.embeddings.embedder import embed_texts
from src.retrieval.rerank import rerank

RRF_K = 60  # conventional smoothing constant; larger k flattens rank influence


async def hybrid_search(
    conn,
    question: str,
    tenant_id: int,
    pipeline: str,
    top_k: int = 5,
    candidates: int = 30,
    # rerank_candidates: int = 20,
    product: str | None = None,
    version: str | None = None,
) -> list[dict]:
    """Retrieve by dense and keyword search separately, then fuse by rank.

    `candidates` is how deep each arm searches before fusion. Wider than top_k
    so a result ranked poorly by one method can still surface if the other
    ranks it well — which is the entire point of fusing.
    """
    query_vec = str(embed_texts([question])[0])

    filters = "AND product = %s" if product else ""
    filters += " AND version = %s" if version else ""
    extra: list = []
    if product:
        extra.append(product)
    if version:
        extra.append(version)

    sql = f"""
        WITH dense AS (
            SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS rank
            FROM chunks
            WHERE tenant_id = %s AND pipeline = %s AND embedding IS NOT NULL {filters}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        ),
        keyword AS (
            SELECT id, ROW_NUMBER() OVER (
                       ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', %s)) DESC
                   ) AS rank
            FROM chunks
            WHERE tenant_id = %s AND pipeline = %s
              AND tsv @@ plainto_tsquery('english', %s) {filters}
            LIMIT %s
        ),
        fused AS (
            SELECT COALESCE(d.id, k.id) AS id,
                   COALESCE(1.0 / (%s + d.rank), 0) + COALESCE(1.0 / (%s + k.rank), 0)
                       AS score
            FROM dense d
            FULL OUTER JOIN keyword k ON d.id = k.id
        )
        SELECT c.id, c.content, c.page_number, c.section_path,
               c.product, c.version, f.score
        FROM fused f
        JOIN chunks c ON c.id = f.id
        ORDER BY f.score DESC
        LIMIT %s
    """

    cfg = get_pipeline(pipeline)
    # # When reranking, fetch a wider set and let the cross-encoder pick. RRF
    # # ranks on position across two arms; the cross-encoder reads query and
    # # passage together and scores relevance directly, which is what recovers
    # # answers that were retrieved but ranked below the cut.
    # fetch_k = max(rerank_candidates, top_k * 3) if cfg.use_reranker else top_k

    params = (
        [query_vec, tenant_id, pipeline]
        + extra
        + [query_vec, candidates]
        + [question, tenant_id, pipeline, question]
        + extra
        + [candidates]
        + [RRF_K, RRF_K, top_k]
    )

    cur = await conn.execute(sql, params)
    rows = await cur.fetchall()
    results = [
        {
            "chunk_id": r[0],
            "content": r[1],
            "page_number": r[2],
            "section": r[3],
            "product": r[4],
            "version": r[5],
            "similarity": float(r[6]),
        }
        for r in rows
    ]

    if cfg.use_reranker:
        results = rerank(question, results, top_k)

    return results
