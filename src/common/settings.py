from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://docintel:changeme@localhost:5432/docintel"
    pipeline_version: str = "v1"
    upload_dir: str = "data/uploads"
    max_upload_mb: int = 50


settings = Settings()