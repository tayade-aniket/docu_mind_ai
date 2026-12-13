"""Pydantic schemas for grounded Q&A, streaming citations, and conversation history."""

from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.retrieval import RetrievalStrategy, RetrievedChunkOut


class CitationOut(BaseModel):
    citation_index: int
    chunk_id: str
    document_id: str
    document_filename: str
    page_number: int | None = None
    section_heading: str | None = None
    snippet: str
    verified: bool = True
    score: float = 0.0


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=3000)
    conversation_id: str | None = None
    strategy: RetrievalStrategy = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    document_ids: list[str] | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=50, le=2000)


class ChatResponse(BaseModel):
    conversation_id: str
    message_id: str
    question: str
    answer: str
    abstained: bool
    abstention_reason: str | None = None
    strategy: RetrievalStrategy
    citations: list[CitationOut]
    invalid_citations_stripped: int = 0
    retrieved_chunks: list[RetrievedChunkOut]
    faithfulness_score: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    ttft_ms: float | None = None
    llm_provider: str
    llm_model: str


class ChatMessageOut(BaseModel):
    id: str
    role: str
    content: str
    retrieval_method: str | None = None
    abstained: bool = False
    citations: list[CitationOut] = Field(default_factory=list)
    latency_ms: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    created_at: datetime


class ConversationOut(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[ChatMessageOut] = Field(default_factory=list)
