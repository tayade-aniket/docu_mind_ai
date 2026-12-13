"""Reciprocal Rank Fusion (RRF) and unified retrieval orchestration."""

import time
from collections import defaultdict

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.embeddings.service import EmbeddingService, get_embedding_service
from app.models.entities import Document, DocumentChunk
from app.reranking.cross_encoder import CrossEncoderReranker, get_reranker
from app.retrieval.bm25 import BM25Retriever, ChunkRecord, RankedCandidate
from app.retrieval.dense import DenseRetriever
from app.schemas.retrieval import RetrievalStrategy, RetrievalTimings


def reciprocal_rank_fusion(
    bm25_results: list[RankedCandidate],
    dense_results: list[RankedCandidate],
    rrf_k: int = 60,
    top_k: int = 20,
) -> list[RankedCandidate]:
    """Combine sparse and dense rankings using Reciprocal Rank Fusion.

    RRF(d) = sum_i 1 / (k + rank_i(d))

    Why RRF instead of min-max score normalization?
    BM25 scores are unbounded TF-IDF-like values while cosine similarity lives in
    [-1, 1]. RRF depends only on ordinal rank, making it invariant to scale
    shifts across queries and corpus sizes.
    """
    merged: dict[str, RankedCandidate] = {}
    rrf_scores: dict[str, float] = defaultdict(float)

    for cand in bm25_results:
        cid = cand.chunk.chunk_id
        merged[cid] = RankedCandidate(
            chunk=cand.chunk,
            bm25_score=cand.bm25_score,
            bm25_rank=cand.bm25_rank,
        )
        if cand.bm25_rank is not None:
            rrf_scores[cid] += 1.0 / (rrf_k + cand.bm25_rank)

    for cand in dense_results:
        cid = cand.chunk.chunk_id
        if cid not in merged:
            merged[cid] = RankedCandidate(chunk=cand.chunk)
        merged[cid].dense_score = cand.dense_score
        merged[cid].dense_rank = cand.dense_rank
        if cand.dense_rank is not None:
            rrf_scores[cid] += 1.0 / (rrf_k + cand.dense_rank)

    for cid, cand in merged.items():
        score = rrf_scores[cid]
        cand.rrf_score = score
        cand.final_score = score

    ranked = sorted(merged.values(), key=lambda c: c.final_score, reverse=True)
    return ranked[:top_k]


class RetrievalPipeline:
    """Coordinates BM25, dense search, RRF fusion, and optional cross-encoder reranking."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedding_service: EmbeddingService | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_service = embedding_service or get_embedding_service()
        self.dense_retriever = DenseRetriever(self.settings)
        self.reranker = reranker or get_reranker(self.settings)

    async def load_corpus_records(
        self,
        db: AsyncSession,
        document_ids: list[str] | None = None,
    ) -> list[ChunkRecord]:
        stmt = (
            select(DocumentChunk, Document.filename)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.status == "ready")
        )
        if document_ids:
            stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))
        stmt = stmt.order_by(DocumentChunk.document_id, DocumentChunk.chunk_index)
        rows = (await db.execute(stmt)).all()
        return [
            ChunkRecord(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                document_filename=filename,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                page_number=chunk.page_number,
                section_heading=chunk.section_heading,
                embedding=chunk.embedding,
                content_hash=chunk.content_hash,
            )
            for chunk, filename in rows
        ]

    async def retrieve(
        self,
        db: AsyncSession,
        query: str,
        strategy: RetrievalStrategy = "hybrid_rerank",
        top_k: int = 5,
        rrf_k: int = 60,
        rerank_top_n: int = 20,
        document_ids: list[str] | None = None,
        preloaded_records: list[ChunkRecord] | None = None,
        precomputed_bm25: BM25Retriever | None = None,
        embedding_model: str | None = None,
    ) -> tuple[list[RankedCandidate], RetrievalTimings]:
        t_start = time.perf_counter()
        timings = RetrievalTimings()

        records = (
            preloaded_records
            if preloaded_records is not None
            else await self.load_corpus_records(db, document_ids=document_ids)
        )
        if not records:
            timings.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return [], timings

        pool_size = max(top_k, rerank_top_n) if strategy in {"hybrid", "hybrid_rerank"} else top_k

        bm25_results: list[RankedCandidate] = []
        dense_results: list[RankedCandidate] = []

        if strategy in {"bm25", "hybrid", "hybrid_rerank"}:
            t_bm25 = time.perf_counter()
            bm25 = precomputed_bm25 or BM25Retriever(records)
            bm25_results = bm25.search(query, top_k=pool_size)
            timings.bm25_ms = round((time.perf_counter() - t_bm25) * 1000.0, 2)

        if strategy in {"dense", "hybrid", "hybrid_rerank"}:
            q_vec, embed_ms = self.embedding_service.embed_query(query, model_name=embedding_model)
            timings.embedding_ms = round(embed_ms, 2)

            t_dense = time.perf_counter()
            if self.settings.is_postgres and preloaded_records is None:
                dense_results = await self.dense_retriever.search_pgvector(
                    db, q_vec, top_k=pool_size, document_ids=document_ids
                )
            else:
                dense_results = self.dense_retriever.search_records(q_vec, records, top_k=pool_size)
            timings.dense_ms = round((time.perf_counter() - t_dense) * 1000.0, 2)

        if strategy == "bm25":
            candidates = bm25_results[:top_k]
        elif strategy == "dense":
            candidates = dense_results[:top_k]
        elif strategy == "hybrid":
            t_fuse = time.perf_counter()
            candidates = reciprocal_rank_fusion(
                bm25_results, dense_results, rrf_k=rrf_k, top_k=top_k
            )
            timings.fusion_ms = round((time.perf_counter() - t_fuse) * 1000.0, 2)
        else:
            t_fuse = time.perf_counter()
            pool = reciprocal_rank_fusion(
                bm25_results, dense_results, rrf_k=rrf_k, top_k=rerank_top_n
            )
            timings.fusion_ms = round((time.perf_counter() - t_fuse) * 1000.0, 2)
            if self.settings.reranker_enabled and pool:
                candidates, rerank_ms = self.reranker.rerank(query, pool, top_k=top_k)
                timings.rerank_ms = round(rerank_ms, 2)
            else:
                candidates = pool[:top_k]

        timings.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return candidates, timings
