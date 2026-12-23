"""12-factor configuration for ai-service using pydantic-settings."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    log_level: str = "INFO"

    # Data plane
    mongo_uri: str = (
        "mongodb://synapse:synapse_dev_password@mongo:27017/synapsemed?authSource=admin"
    )
    mongo_db: str = "synapsemed"
    rabbitmq_url: str = "amqp://synapse:synapse_dev_password@rabbitmq:5672/%2F"
    chroma_url: str = "http://chroma:8000"

    # LLM serving (host-first Ollama default)
    llm_backend: Literal["ollama", "vllm"] = "ollama"
    llm_base_url: str = "http://host.docker.internal:11434/v1"
    llm_model: str = "qwen2.5:3b"  # Ollama's qwen2.5:3b tag is the instruct model
    llm_api_key: str = "ollama"

    # Healthcheck timeout in seconds
    readiness_timeout_seconds: float = 3.0


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
