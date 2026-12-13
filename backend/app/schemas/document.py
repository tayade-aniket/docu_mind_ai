"""Pydantic schemas for document management and chunk inspection."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ChunkOut(BaseModel):
    id: str
    document_id: str
    chunk_index: int
    content: str
    content_hash: str
    page_number: int | None = None
    section_heading: str | None = None
    token_count: int
    char_count: int
    embedding_model: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"from_attributes": True}


class DocumentOut(BaseModel):
    id: str
    filename: str
    file_type: str
    file_size_bytes: int
    content_hash: str
    status: str
    error_message: str | None = None
    title: str | None = None
    page_count: int
    chunk_count: int
    char_count: int
    chunk_size: int
    chunk_overlap: int
    chunking_strategy: str
    embedding_model: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class DocumentDetailOut(DocumentOut):
    chunks: list[ChunkOut] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    items: list[DocumentOut]
    total: int


class ReindexRequest(BaseModel):
    chunk_size: int = Field(default=400, ge=80, le=2000)
    chunk_overlap: int = Field(default=60, ge=0, le=500)
    chunking_strategy: Literal["recursive", "fixed"] = "recursive"
    force_reembed: bool = False
