"""Shared health, readiness, and system telemetry schemas."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    app: str
    version: str
    environment: str
    timestamp: datetime


class ReadinessResponse(BaseModel):
    ready: bool
    database: str
    embedding_model: str
    embedding_loaded: bool
    reranker_model: str
    reranker_loaded: bool
    llm_provider: str


class LatencySummary(BaseModel):
    count: int = 0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    avg_embedding_ms: float = 0.0
    avg_retrieval_ms: float = 0.0
    avg_rerank_ms: float = 0.0
    avg_generation_ms: float = 0.0
    avg_ttft_ms: float | None = None


class SystemStatsResponse(BaseModel):
    documents_total: int = 0
    documents_ready: int = 0
    documents_failed: int = 0
    chunks_total: int = 0
    queries_total: int = 0
    abstention_rate: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_estimated_cost_usd: float = 0.0
    latency: LatencySummary = Field(default_factory=LatencySummary)
    recent_queries: list[dict[str, Any]] = Field(default_factory=list)
