"""Unit tests for BM25, dense cosine similarity, RRF fusion, and reranking."""

from app.core.config import Settings
from app.embeddings.service import EmbeddingService
from app.reranking.cross_encoder import CrossEncoderReranker
from app.retrieval.bm25 import BM25Retriever, ChunkRecord, RankedCandidate
from app.retrieval.dense import DenseRetriever
from app.retrieval.hybrid import reciprocal_rank_fusion


def _sample_records(emb: EmbeddingService) -> list[ChunkRecord]:
    texts = [
        "PostgreSQL pgvector uses HNSW with m=16 and ef_construction=64 for cosine search.",
        "Kubernetes OOMKilled containers exit with code 137 when exceeding memory limits.",
        "CloudScale gRPC calls enforce a 1200ms deadline and a 30-second circuit breaker.",
    ]
    vecs, _ = emb.embed_texts(texts)
    return [
        ChunkRecord(
            chunk_id=f"c{i}",
            document_id="doc1",
            document_filename="doc1.md",
            chunk_index=i,
            content=t,
            page_number=1,
            section_heading="Spec",
            embedding=v,
        )
        for i, (t, v) in enumerate(zip(texts, vecs, strict=True))
    ]


def test_bm25_exact_identifier_match():
    emb = EmbeddingService(Settings(embedding_provider="mock"))
    records = _sample_records(emb)
    bm25 = BM25Retriever(records)
    hits = bm25.search("What does ef_construction=64 configure?", top_k=3)
    assert hits
    assert hits[0].chunk.chunk_id == "c0"


def test_dense_cosine_similarity_order():
    emb = EmbeddingService(Settings(embedding_provider="mock"))
    records = _sample_records(emb)
    q_vec, _ = emb.embed_query("Kubernetes OOMKilled exit code 137")
    dense = DenseRetriever(Settings(embedding_provider="mock"))
    hits = dense.search_records(q_vec, records, top_k=3)
    assert hits[0].chunk.chunk_id == "c1"
    assert hits[0].dense_score >= hits[1].dense_score


def test_reciprocal_rank_fusion_math():
    c1 = ChunkRecord("c1", "d1", "d1.md", 0, "alpha", 1, None)
    c2 = ChunkRecord("c2", "d1", "d1.md", 1, "beta", 1, None)
    bm25 = [
        RankedCandidate(chunk=c1, bm25_score=5.0, bm25_rank=1),
        RankedCandidate(chunk=c2, bm25_score=3.0, bm25_rank=2),
    ]
    dense = [RankedCandidate(chunk=c2, dense_score=0.9, dense_rank=1)]

    fused = reciprocal_rank_fusion(bm25, dense, rrf_k=60, top_k=2)
    # c2 appears in both (1/62 + 1/61) > c1 (1/61)
    assert fused[0].chunk.chunk_id == "c2"
    expected_c2 = (1.0 / 62.0) + (1.0 / 61.0)
    assert abs((fused[0].rrf_score or 0.0) - expected_c2) < 1e-6


def test_cross_encoder_mock_rerank():
    settings = Settings(embedding_provider="mock")
    emb = EmbeddingService(settings)
    records = _sample_records(emb)
    candidates = [RankedCandidate(chunk=r, rrf_score=0.01) for r in records]
    reranker = CrossEncoderReranker(settings)
    ranked, elapsed = reranker.rerank("Kubernetes exit code 137", candidates, top_k=2)
    assert len(ranked) == 2
    assert ranked[0].chunk.chunk_id == "c1"
    assert elapsed >= 0.0
