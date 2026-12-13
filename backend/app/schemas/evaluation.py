"""Pydantic schemas for evaluation benchmarks and run comparisons."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.retrieval import RetrievalStrategy


class EvaluationRunRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    strategy: RetrievalStrategy = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1, le=200)
    rerank_top_n: int = Field(default=20, ge=1, le=100)
    split: Literal["dev", "test", "all"] = "all"
    include_generation: bool = True


class EvaluationRunOut(BaseModel):
    id: str
    name: str
    status: str
    dataset_version: str
    git_commit: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    latency_stats: dict[str, Any] = Field(default_factory=dict)
    cost_stats: dict[str, Any] = Field(default_factory=dict)
    failure_summary: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None
    created_at: datetime
    completed_at: datetime | None = None


class EvaluationCompareResponse(BaseModel):
    baseline_id: str | None = None
    runs: list[EvaluationRunOut]
    comparison_rows: list[dict[str, Any]] = Field(default_factory=list)
