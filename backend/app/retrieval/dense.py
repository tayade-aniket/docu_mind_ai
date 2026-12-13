"""Dense semantic retrieval using pgvector (Postgres) or vectorized NumPy (SQLite)."""

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.models.entities import Document, DocumentChunk
from app.retrieval.bm25 import ChunkRecord, RankedCandidate


class DenseRetriever:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def search_records(
        self,
        query_embedding: list[float],
        records: list[ChunkRecord],
        top_k: int = 20,
    ) -> list[RankedCandidate]:
        """Compute exact cosine similarity against preloaded normalized chunk vectors."""
        valid = [(idx, r) for idx, r in enumerate(records) if r.embedding]
        if not valid:
            return []

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec = q_vec / q_norm

        mat = np.asarray([r.embedding for _, r in valid], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        mat = mat / norms

        sims = mat @ q_vec
        top_indices = np.argsort(-sims)[:top_k]

        results: list[RankedCandidate] = []
        for rank, pos in enumerate(top_indices, start=1):
            _, record = valid[int(pos)]
            score = float(sims[int(pos)])
            results.append(
                RankedCandidate(
                    chunk=record,
                    dense_score=score,
                    dense_rank=rank,
                    final_score=score,
                )
            )
        return results

    async def search_pgvector(
        self,
        db: AsyncSession,
        query_embedding: list[float],
        top_k: int = 20,
        document_ids: list[str] | None = None,
    ) -> list[RankedCandidate]:
        """Use native pgvector HNSW cosine distance operator when running on PostgreSQL."""
        distance_expr = DocumentChunk.embedding.cosine_distance(query_embedding).label("distance")
        stmt = (
            select(DocumentChunk, Document.filename, distance_expr)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.status == "ready")
            .where(DocumentChunk.embedding.is_not(None))
        )
        if document_ids:
            stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))

        stmt = stmt.order_by(distance_expr).limit(top_k)
        rows = (await db.execute(stmt)).all()

        results: list[RankedCandidate] = []
        for rank, (chunk, filename, distance) in enumerate(rows, start=1):
            sim = max(-1.0, min(1.0, 1.0 - float(distance)))
            rec = ChunkRecord(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                document_filename=filename,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                page_number=chunk.page_number,
                section_heading=chunk.section_heading,
                embedding=None,
            )
            results.append(
                RankedCandidate(
                    chunk=rec,
                    dense_score=sim,
                    dense_rank=rank,
                    final_score=sim,
                )
            )
        return results
