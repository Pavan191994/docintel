from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    tenant_slug: str = "demo"
    pipeline: str | None = None  # override v0/v1 per request
    top_k: int = Field(default=5, ge=1, le=50)
    product: str | None = None  # filter: 'postgresql' | 'kubernetes'
    version: str | None = None  # filter: '13' | '16' | '1.24' | '1.31'


class Citation(BaseModel):
    chunk_id: int
    document_title: str
    page_number: int | None = None
    product: str | None = None
    version: str | None = None
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    pipeline: str
    latency_ms: int
    route: str | None = None
    sql: str | None = None
    cached: bool = False
    cache_similarity: float | None = None


class UploadResponse(BaseModel):
    document_id: int
    title: str
    tenant_slug: str
    status: str
