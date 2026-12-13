"""Document upload, listing, inspection, deletion, and re-indexing endpoints."""

from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import ResourceNotFoundError
from app.core.security import limiter, verify_api_key
from app.database.session import get_db
from app.ingestion.service import IngestionService
from app.models.entities import Document, DocumentChunk
from app.monitoring.metrics import DOCUMENTS_INGESTED_TOTAL
from app.schemas.document import (
    ChunkOut,
    DocumentDetailOut,
    DocumentListResponse,
    DocumentOut,
    ReindexRequest,
)

router = APIRouter(prefix="/documents", tags=["Documents"], dependencies=[Depends(verify_api_key)])


def _to_document_out(doc: Document) -> DocumentOut:
    return DocumentOut(
        id=doc.id,
        filename=doc.filename,
        file_type=doc.file_type,
        file_size_bytes=doc.file_size_bytes,
        content_hash=doc.content_hash,
        status=doc.status,
        error_message=doc.error_message,
        title=doc.title,
        page_count=doc.page_count,
        chunk_count=doc.chunk_count,
        char_count=doc.char_count,
        chunk_size=doc.chunk_size,
        chunk_overlap=doc.chunk_overlap,
        chunking_strategy=doc.chunking_strategy,
        embedding_model=doc.embedding_model,
        metadata=doc.metadata_json or {},
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


@router.post("/upload", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
@limiter.limit("30/minute")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    chunk_size: int | None = Form(default=None),
    chunk_overlap: int | None = Form(default=None),
    chunking_strategy: str | None = Form(default=None),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DocumentOut:
    raw = await file.read()
    service = IngestionService(settings)
    doc = await service.ingest_upload(
        db=db,
        filename=file.filename or "untitled.txt",
        raw_bytes=raw,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunking_strategy=chunking_strategy,
    )
    DOCUMENTS_INGESTED_TOTAL.labels(status=doc.status, file_type=doc.file_type).inc()
    return _to_document_out(doc)


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    status_filter: str | None = Query(default=None, alias="status"),
    db: AsyncSession = Depends(get_db),
) -> DocumentListResponse:
    stmt = select(Document).order_by(Document.created_at.desc())
    if status_filter:
        stmt = stmt.where(Document.status == status_filter)
    docs = (await db.scalars(stmt)).all()
    items = [_to_document_out(d) for d in docs]
    return DocumentListResponse(items=items, total=len(items))


@router.get("/{document_id}", response_model=DocumentDetailOut)
async def get_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
) -> DocumentDetailOut:
    doc = await db.get(Document, document_id)
    if doc is None:
        raise ResourceNotFoundError("Document", document_id)
    chunks = (
        await db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        )
    ).all()

    base = _to_document_out(doc)
    return DocumentDetailOut(
        **base.model_dump(),
        chunks=[
            ChunkOut(
                id=c.id,
                document_id=c.document_id,
                chunk_index=c.chunk_index,
                content=c.content,
                content_hash=c.content_hash,
                page_number=c.page_number,
                section_heading=c.section_heading,
                token_count=c.token_count,
                char_count=c.char_count,
                embedding_model=c.embedding_model,
                metadata=c.metadata_json or {},
            )
            for c in chunks
        ],
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
) -> None:
    doc = await db.get(Document, document_id)
    if doc is None:
        raise ResourceNotFoundError("Document", document_id)

    storage = Path(doc.storage_path)
    await db.delete(doc)
    await db.commit()
    if storage.exists():
        storage.unlink(missing_ok=True)


@router.post("/{document_id}/reindex", response_model=DocumentOut)
async def reindex_document(
    document_id: str,
    body: ReindexRequest,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DocumentOut:
    service = IngestionService(settings)
    doc = await service.reindex_document(
        db=db,
        document_id=document_id,
        chunk_size=body.chunk_size,
        chunk_overlap=body.chunk_overlap,
        chunking_strategy=body.chunking_strategy,
        force_reembed=body.force_reembed,
    )
    return _to_document_out(doc)
