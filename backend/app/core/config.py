from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql+asyncpg://lab:lab@localhost:5432/llm_experiment_lab"

    anthropic_api_key: str | None = None
    openai_api_key: str | None = None

    max_concurrency: int = 8
    request_timeout_seconds: float = 60.0
    max_retries: int = 3

    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
