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
    daily_query_limit: int = 500
    reranker_model: str = "BAAI/bge-reranker-base"
    database_url_ro: str = ""


settings = Settings()
