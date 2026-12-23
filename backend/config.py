"""Centralized configuration for DevDocs."""

from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Ollama settings
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_llm_model: str = Field(default="qwen3:1.7b")
    ollama_embed_model: str = Field(default="nomic-embed-text")
    embedding_dimension: int = Field(default=768, ge=1)
    embedding_batch_size: int = Field(default=8, ge=1, le=64)

    # Generation settings (conservative for 8 GB RAM)
    llm_context_window: int = Field(default=2048, ge=256)
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_request_timeout: int = Field(default=120, ge=5)

    # Qdrant local storage settings
    qdrant_path: Path = Field(default=Path("./data/qdrant"))
    qdrant_collection_name: str = Field(default="devdocs_m1_default")

    # Ingestion & chunking settings (Milestone 2)
    max_file_size_mb: int = Field(default=15, ge=1, le=200)
    max_url_size_mb: int = Field(default=5, ge=1, le=50)
    http_timeout_seconds: int = Field(default=20, ge=3, le=120)
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)
    metadata_db_path: Path = Field(default=Path("./data/devdocs_metadata.db"))

    # Basic RAG retrieval & verification settings (Milestone 3)
    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    min_retrieval_score: float = Field(default=0.45, ge=0.0, le=1.0)
    max_context_chars: int = Field(default=4500, ge=500, le=16000)

    # Advanced Retrieval settings (Milestone 4)
    bm25_index_path: Path = Field(default=Path("./data/bm25_corpus.json"))
    rrf_k: int = Field(default=60, ge=1, le=200)
    hybrid_candidate_k: int = Field(default=15, ge=1, le=100)
    enable_reranking: bool = Field(default=False)
    reranker_model: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranker_batch_size: int = Field(default=8, ge=1, le=64)

    # GitHub Repository Ingestion limits (Milestone 5)
    max_repo_files: int = Field(default=50, ge=1, le=500)
    max_repo_file_kb: int = Field(default=256, ge=16, le=2048)
    max_repo_total_mb: int = Field(default=5, ge=1, le=50)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
