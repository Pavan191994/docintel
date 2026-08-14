import torch
from sentence_transformers import SentenceTransformer

from src.common.settings import settings

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    """Load once and reuse. Loading is slow (~2GB); embedding is fast."""
    global _model
    if _model is None:
        # MPS = Apple Silicon GPU. Falls back to CPU on the x86 server.
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        _model = SentenceTransformer(settings.embedding_model, device=device)
        print(f"embedding model loaded on: {device}")
    return _model


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Embed document chunks. Returns 1024-dim vectors matching the schema."""
    model = get_model()
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,   # required: cosine distance assumes unit vectors
        show_progress_bar=False,
    )
    return [v.tolist() for v in vectors]