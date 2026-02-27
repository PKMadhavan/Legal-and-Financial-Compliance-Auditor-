"""
Application configuration via pydantic-settings.
All settings are read from environment variables / .env file.
Secrets are typed as SecretStr to prevent accidental logging.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- Application ----
    app_name: str = "legal-financial-auditor"
    environment: Literal["development", "staging", "production"] = "development"
    log_level: str = "INFO"
    debug: bool = False

    # ---- LLM Provider ----
    llm_provider: Literal["anthropic", "openai"] = "openai"

    # OpenAI — default provider
    openai_api_key: SecretStr = Field(default=SecretStr(""), alias="OPENAI_API_KEY")
    openai_model: str = "gpt-4o"

    # Anthropic (Claude) — optional, switch via LLM_PROVIDER=anthropic
    anthropic_api_key: SecretStr = Field(default=SecretStr(""), alias="ANTHROPIC_API_KEY")
    anthropic_model: str = "claude-opus-4-6"

    # ---- Embeddings ----
    embedding_provider: Literal["sentence_transformers", "openai"] = "openai"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536  # 1536 for text-embedding-3-small, 384 for MiniLM

    # ---- Qdrant ----
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: SecretStr = Field(default=SecretStr(""), alias="QDRANT_API_KEY")
    qdrant_prefer_grpc: bool = False

    # ---- Audit Graph Tuning ----
    max_iterations: int = 3
    confidence_threshold: float = 0.85
    retrieval_top_k: int = 20
    retrieval_score_threshold: float = 0.70
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # ---- FastAPI ----
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 1
    upload_dir: str = "/tmp/auditor_uploads"
    max_upload_size_mb: int = 50
    allowed_origins: list[str] = ["*"]

    # ---- Redis (optional async job queue) ----
    redis_url: str = "redis://localhost:6379/0"
    use_redis: bool = False

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def anthropic_api_key_str(self) -> str:
        return self.anthropic_api_key.get_secret_value()

    @property
    def openai_api_key_str(self) -> str:
        return self.openai_api_key.get_secret_value()

    @property
    def qdrant_api_key_str(self) -> str | None:
        val = self.qdrant_api_key.get_secret_value()
        return val if val else None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
