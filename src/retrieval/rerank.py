"""Cross-encoder reranking over hybrid retrieval candidates.

Hybrid search fixed the case where the answer was never retrieved. It did not
fix the case where the answer was retrieved but ranked below the cut — observed
on CSIDriverRegistry and runAsUser, both present in the corpus in clean form and
both absent from the top 5.

Bi-encoders (the embedding model) encode query and document separately, so they
can only compare vectors. A cross-encoder reads query and passage together and
scores relevance directly. Far more accurate, far too slow to run over 23,000
chunks — which is why it reranks a small candidate set rather than replacing
retrieval.

Model choice matters more here than for embeddings: this runs on every query, so
its latency is permanent. bge-reranker-base is the smaller model; v2-m3 scores
better but is twice the size.
"""

from sentence_transformers import CrossEncoder

from src.common.settings import settings

_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(settings.reranker_model, max_length=512)
    return _reranker


def rerank(question: str, chunks: list[dict], top_k: int) -> list[dict]:
    if not chunks:
        return []
    if len(chunks) <= top_k:
        return chunks

    pairs = [(question, c["content"]) for c in chunks]
    scores = get_reranker().predict(pairs)

    for chunk, score in zip(chunks, scores, strict=True):
        chunk["rerank_score"] = float(score)
        chunk["similarity"] = float(score)

    return sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)[:top_k]
