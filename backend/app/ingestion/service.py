"""Document ingestion orchestrator: validation, dedup, extraction, chunking, and indexing."""

import hashlib
import time
import uuid
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    DocumentValidationError,
    DocuMindError,
    DuplicateDocumentError,
    ResourceNotFoundError,
)
from app.core.logging import get_logger
from app.embeddings.service import EmbeddingService, get_embedding_service
from app.ingestion.extractors import extract_document, validate_file_extension
from app.models.entities import Document, DocumentChunk
from app.preprocessing.chunker import DocumentChunker

logger = get_logger(__name__)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class IngestionService:
    def __init__(
        self,
        settings: Settings | None = None,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_service = embedding_service or get_embedding_service()

    async def ingest_upload(
        self,
        db: AsyncSession,
        filename: str,
        raw_bytes: bytes,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        chunking_strategy: str | None = None,
        allow_duplicate: bool = False,
    ) -> Document:
        """Validate, persist, extract, chunk, and embed an uploaded file."""
        file_type = validate_file_extension(filename)
        if not raw_bytes:
            raise DocumentValidationError(f"Uploaded file '{filename}' is empty", code="EMPTY_FILE")
        if len(raw_bytes) > self.settings.max_upload_bytes:
            raise DocumentValidationError(
                f"File '{filename}' exceeds {self.settings.max_upload_size_mb} MB limit",
                code="FILE_TOO_LARGE",
                details={
                    "size_bytes": len(raw_bytes),
                    "limit_bytes": self.settings.max_upload_bytes,
                },
            )

        content_hash = sha256_bytes(raw_bytes)
        existing = await db.scalar(select(Document).where(Document.content_hash == content_hash))
        if existing is not None:
            if allow_duplicate:
                return existing
            raise DuplicateDocumentError(document_id=existing.id, filename=existing.filename)

        doc_id = str(uuid.uuid4())
        safe_name = Path(filename).name
        storage_dir = Path(self.settings.upload_dir)
        storage_dir.mkdir(parents=True, exist_ok=True)
        storage_path = storage_dir / f"{doc_id}_{safe_name}"
        storage_path.write_bytes(raw_bytes)

        c_size = chunk_size or self.settings.default_chunk_size
        c_overlap = (
            chunk_overlap if chunk_overlap is not None else self.settings.default_chunk_overlap
        )
        c_strategy = chunking_strategy or self.settings.chunking_strategy

        doc = Document(
            id=doc_id,
            filename=safe_name,
            file_type=file_type,
            file_size_bytes=len(raw_bytes),
            content_hash=content_hash,
            storage_path=str(storage_path),
            status="processing",
            chunk_size=c_size,
            chunk_overlap=c_overlap,
            chunking_strategy=c_strategy,
        )
        db.add(doc)
        await db.commit()
        await db.refresh(doc)

        return await self._process_document(db, doc, storage_path)

    async def _process_document(
        self,
        db: AsyncSession,
        doc: Document,
        storage_path: Path,
        existing_embeddings_by_hash: dict[str, tuple[list[float], str]] | None = None,
    ) -> Document:
        t0 = time.perf_counter()
        try:
            extracted = extract_document(
                file_path=storage_path,
                filename=doc.filename,
                enable_ocr=self.settings.enable_ocr,
                min_chars_per_pdf_page=self.settings.min_chars_per_pdf_page,
            )

            chunker = DocumentChunker(
                chunk_size=doc.chunk_size,
                chunk_overlap=doc.chunk_overlap,
                strategy=doc.chunking_strategy,  # type: ignore[arg-type]
            )
            chunks = chunker.chunk_sections(extracted.sections, deduplicate=True)
            if not chunks:
                raise DocumentValidationError(
                    f"No valid text chunks remained after preprocessing '{doc.filename}'",
                    code="EMPTY_CHUNKS",
                )

            target_model = self.settings.embedding_model
            reuse_map = existing_embeddings_by_hash or {}

            # Only embed chunks whose content_hash or embedding_model changed
            to_embed_indices: list[int] = []
            to_embed_texts: list[str] = []
            vectors: list[list[float] | None] = [None] * len(chunks)

            for i, ch in enumerate(chunks):
                cached = reuse_map.get(ch.content_hash)
                if cached and cached[1] == target_model:
                    vectors[i] = cached[0]
                else:
                    to_embed_indices.append(i)
                    to_embed_texts.append(ch.content)

            if to_embed_texts:
                new_vecs, embed_ms = self.embedding_service.embed_texts(
                    to_embed_texts, model_name=target_model
                )
                for idx, vec in zip(to_embed_indices, new_vecs, strict=True):
                    vectors[idx] = vec
            else:
                embed_ms = 0.0

            for idx, ch in enumerate(chunks):
                vec = vectors[idx]
                db.add(
                    DocumentChunk(
                        id=str(uuid.uuid4()),
                        document_id=doc.id,
                        chunk_index=ch.chunk_index,
                        content=ch.content,
                        content_hash=ch.content_hash,
                        page_number=ch.page_number,
                        section_heading=ch.section_heading,
                        token_count=ch.token_count,
                        char_count=ch.char_count,
                        start_char=ch.start_char,
                        end_char=ch.end_char,
                        embedding_model=target_model,
                        embedding_dim=len(vec) if vec else None,
                        embedding=vec,
                        metadata_json=ch.metadata,
                    )
                )

            doc.title = extracted.title
            doc.page_count = extracted.page_count
            doc.chunk_count = len(chunks)
            doc.char_count = sum(c.char_count for c in chunks)
            doc.embedding_model = target_model
            doc.status = "ready"
            doc.error_message = None
            doc.metadata_json = {
                **extracted.metadata,
                "ingestion_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "embedding_ms": round(embed_ms, 2),
                "reused_embeddings": len(chunks) - len(to_embed_texts),
            }
            await db.commit()
            await db.refresh(doc)
            return doc

        except DocuMindError as exc:
            doc.status = "failed"
            doc.error_message = exc.message
            await db.commit()
            raise
        except Exception as exc:
            logger.exception("Unexpected failure processing document %s", doc.id)
            doc.status = "failed"
            doc.error_message = str(exc)
            await db.commit()
            raise DocuMindError(
                message=f"Failed to process document '{doc.filename}': {exc}",
                code="INGESTION_FAILED",
                status_code=500,
            ) from exc

    async def reindex_document(
        self,
        db: AsyncSession,
        document_id: str,
        chunk_size: int,
        chunk_overlap: int,
        chunking_strategy: str,
        force_reembed: bool = False,
    ) -> Document:
        doc = await db.get(Document, document_id)
        if doc is None:
            raise ResourceNotFoundError("Document", document_id)

        storage_path = Path(doc.storage_path)
        if not storage_path.exists():
            raise DocumentValidationError(
                f"Source file for '{doc.filename}' is missing on disk",
                code="SOURCE_FILE_MISSING",
            )

        existing_map: dict[str, tuple[list[float], str]] = {}
        if not force_reembed:
            rows = (
                await db.scalars(
                    select(DocumentChunk).where(DocumentChunk.document_id == document_id)
                )
            ).all()
            for row in rows:
                if row.embedding and row.embedding_model:
                    existing_map[row.content_hash] = (row.embedding, row.embedding_model)

        await db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document_id))
        doc.chunk_size = chunk_size
        doc.chunk_overlap = chunk_overlap
        doc.chunking_strategy = chunking_strategy
        doc.status = "processing"
        doc.chunk_count = 0
        await db.commit()

        return await self._process_document(
            db, doc, storage_path, existing_embeddings_by_hash=existing_map
        )
