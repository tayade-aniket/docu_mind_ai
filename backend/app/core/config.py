"""Application configuration loaded from environment variables.

Keeping all tunable parameters (chunking, RRF constant, thresholds, provider
pricing) in one validated Settings object makes experiments easier to reproduce
and prevents magic numbers from scattering across modules.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "DocuMind AI"
    app_version: str = "0.1.0"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"

    # Security & Rate Limiting
    api_key: str = ""
    rate_limit_per_minute: int = 60
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    # Database (Postgres + pgvector in Docker/prod; SQLite locally if Docker isn't running)
    database_url: str = "sqlite+aiosqlite:///./data/documind.db"

    # Ingestion & Storage
    upload_dir: str = "./data/uploads"
    max_upload_size_mb: int = 25
    enable_ocr: bool = False
    min_chars_per_pdf_page: int = 25

    # Chunking defaults (these match our baseline experiment config)
    default_chunk_size: int = 400
    default_chunk_overlap: int = 60
    chunking_strategy: Literal["recursive", "fixed"] = "recursive"

    # Embeddings & Reranking
    embedding_provider: Literal["sentence_transformers", "mock"] = "sentence_transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_batch_size: int = 32
    reranker_enabled: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_top_n: int = 20

    # Retrieval & Reliability
    rrf_k: int = 60
    default_top_k: int = 5
    # Empirically calibrated on dev split (separates out-of-corpus queries while
    # avoiding false refusals on broad/ambiguous phrasing)
    min_evidence_score: float = 0.10
    min_lexical_overlap_for_answer: float = 0.08

    # LLM Generation
    llm_provider: Literal["openai_compatible", "local_grounded"] = "local_grounded"
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 700
    llm_timeout_seconds: float = 45.0

    # Pricing (USD per 1M tokens) — zeroed automatically when llm_provider == "local_grounded"
    llm_input_cost_per_1m: float = 0.15
    llm_output_cost_per_1m: float = 0.60
    embedding_cost_per_1m: float = 0.02

    # Evaluation
    eval_reports_dir: str = "./evaluation/reports"
    eval_dataset_path: str = "./evaluation/datasets/golden_120.json"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")

    def ensure_directories(self) -> None:
        Path(self.upload_dir).mkdir(parents=True, exist_ok=True)
        Path(self.eval_reports_dir).mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite"):
            db_path = self.database_url.split("///")[-1]
            if db_path and db_path != ":memory:":
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
