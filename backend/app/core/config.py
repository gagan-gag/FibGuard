
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "SentinelGuard AI"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = True

    OLLAMA_BASE_URL: str = "http://localhost:11434"
    DEFAULT_MODEL: str = "qwen2.5:3b"

    EVALUATION_PASS_THRESHOLD: int = 70
    EVALUATION_REVIEW_THRESHOLD: int = 40

    API_PREFIX: str = "/api/v1"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()