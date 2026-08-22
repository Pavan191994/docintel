import os
from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineConfig:
    """v0 = naive baseline, v1 = hardened. Both must stay runnable
    so the eval dashboard can compare them side by side."""

    version: str
    chunk_strategy: str
    chunk_size: int
    chunk_overlap: int
    retrieval: str
    use_reranker: bool
    use_guardrails: bool
    top_k: int


V0 = PipelineConfig("v0", "fixed", 500, 0, "dense", False, False, 5)
V1 = PipelineConfig("v1", "semantic", 500, 60, "hybrid", False, True, 20)


def get_pipeline(version: str | None = None) -> PipelineConfig:
    v = version or os.getenv("PIPELINE_VERSION", "v1")
    return {"v0": V0, "v1": V1}[v]
