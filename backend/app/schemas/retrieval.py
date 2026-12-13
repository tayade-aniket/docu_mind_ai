"""Pydantic schemas for retrieval strategies and stage-level scores."""

from typing import Literal

from pydantic import BaseModel, Field

RetrievalStrategy = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    strategy: RetrievalStrategy = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1, le=200)
    rerank_top_n: int = Field(default=20, ge=1, le=100)
    document_ids: list[str] | None = None


class RetrievedChunkOut(BaseModel):
    chunk_id: str
    document_id: str
    document_filename: str
    chunk_index: int
    content: str
    page_number: int | None = None
    section_heading: str | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    final_score: float
    prompt_injection_flagged: bool = False


class RetrievalTimings(BaseModel):
    embedding_ms: float = 0.0
    bm25_ms: float = 0.0
    dense_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0


class SearchResponse(BaseModel):
    query: str
    strategy: RetrievalStrategy
    results: list[RetrievedChunkOut]
    timings: RetrievalTimings
