"""Application configuration with environment variable support and safe path validation."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "DOTMappers Agentic Research Review System"
    app_env: str = "development"
    demo_mode: bool = True
    mcp_failure_simulation: bool = False
    malformed_output_simulation: bool = False
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"

    # Ollama (Local LLM)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:latest"
    ollama_fallback_models: list[str] = Field(
        default_factory=lambda: ["llama3.2:3b", "llama3.2:latest", "qwen2.5:3b"]
    )
    ollama_timeout_seconds: float = 240.0
    ollama_temperature: float = 0.1

    # MCP Server / Client
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8001
    mcp_transport: str = "streamable-http"
    mcp_server_url: Optional[str] = None
    mcp_timeout_seconds: float = 15.0
    mcp_max_retries: int = 3
    mcp_retry_base_delay: float = 0.5

    # Knowledge Base & Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 750
    chunk_overlap: int = 150
    vector_top_k: int = 5

    # Agent & Orchestration Thresholds
    confidence_threshold: float = 0.70
    max_revision_cycles: int = 2
    max_graph_iterations: int = 12
    structured_output_max_retries: int = 2

    # Storage Paths (relative to project root unless absolute)
    sqlite_db_path: str = "data/research_system.db"
    documents_dir: str = "data/documents"
    vector_store_dir: str = "data/vector_store"
    reports_dir: str = "data/reports"

    @field_validator("confidence_threshold")
    @classmethod
    def validate_confidence(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0")
        return value

    @field_validator("max_revision_cycles")
    @classmethod
    def validate_revisions(cls, value: int) -> int:
        if value < 0 or value > 10:
            raise ValueError("max_revision_cycles must be between 0 and 10")
        return value

    def resolve_safe_path(self, configured_path: str) -> Path:
        """Resolve a configured path and prevent escaping outside the project root."""
        candidate = Path(configured_path)
        if not candidate.is_absolute():
            candidate = (PROJECT_ROOT / candidate).resolve()
        else:
            candidate = candidate.resolve()

        # Allow temp directories during pytest runs, otherwise restrict to PROJECT_ROOT
        if self.app_env != "test":
            try:
                candidate.relative_to(PROJECT_ROOT.resolve())
            except ValueError as exc:
                raise ValueError(f"Path traversal outside project root is forbidden: {configured_path}") from exc
        return candidate

    @property
    def resolved_db_path(self) -> Path:
        return self.resolve_safe_path(self.sqlite_db_path)

    @property
    def resolved_documents_dir(self) -> Path:
        return self.resolve_safe_path(self.documents_dir)

    @property
    def resolved_vector_store_dir(self) -> Path:
        return self.resolve_safe_path(self.vector_store_dir)

    @property
    def resolved_reports_dir(self) -> Path:
        return self.resolve_safe_path(self.reports_dir)

    @property
    def effective_mcp_url(self) -> str:
        if self.mcp_server_url:
            return self.mcp_server_url.rstrip("/")
        return f"http://{self.mcp_host}:{self.mcp_port}/mcp"

    def ensure_directories(self) -> None:
        """Ensure required local storage directories exist."""
        self.resolved_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.resolved_documents_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_vector_store_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_reports_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    settings = Settings()
    settings.ensure_directories()
    return settings
