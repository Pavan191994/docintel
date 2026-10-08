from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://docintel:changeme@localhost:5432/docintel"
    pipeline_version: str = "v1"
    upload_dir: str = "data/uploads"
    max_upload_mb: int = 50
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32
    openai_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    # Point the answering model at any OpenAI-compatible endpoint (Mistral,
    # Together, a self-hosted vLLM server). None means OpenAI. The judge in
    # eval/runners/metrics.py deliberately does NOT read these — swapping the
    # judge and the model under test at the same time would make the
    # comparison meaningless.
    llm_base_url: str | None = None
    llm_api_key: str | None = None  # falls back to openai_api_key
    daily_query_limit: int = 500
    reranker_model: str = "BAAI/bge-reranker-base"
    database_url_ro: str = ""
    redis_url: str = "redis://localhost:6379"
    cache_enabled: bool = True
    cache_threshold: float = 0.93
    cache_ttl_seconds: int = 86400
    cache_ttl_sql_seconds: int = 3600
    cache_version: str = "v1"


settings = Settings()
