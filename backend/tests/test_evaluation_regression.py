"""CI evaluation regression test verifying dataset integrity and baseline quality floor."""

import json
from pathlib import Path

import pytest
from app.core.config import Settings
from app.database.session import get_engine, get_session_factory, init_db, reset_engine
from app.embeddings.service import EmbeddingService
from app.evaluation.service import resolve_relevant_chunks
from app.ingestion.service import IngestionService
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import RetrievalPipeline

from evaluation.metrics.retrieval_metrics import aggregate_retrieval_metrics

ROOT = Path(__file__).resolve().parents[2]


def test_golden_120_dataset_structure():
    ds_path = ROOT / "evaluation" / "datasets" / "golden_120.json"
    data = json.loads(ds_path.read_text(encoding="utf-8"))
    questions = data["questions"]

    assert len(questions) == 120
    assert data["counts"]["dev"] == 40
    assert data["counts"]["test"] == 80
    assert data["counts"]["by_category"] == {
        "factual_lookup": 30,
        "conceptual": 20,
        "multi_hop": 20,
        "technical_terminology": 15,
        "ambiguous": 15,
        "unanswerable": 20,
    }


@pytest.mark.asyncio
async def test_hybrid_retrieval_regression_floor(tmp_path: Path):
    """Ensure hybrid retrieval beats a minimum Recall@5 regression gate on dev split."""
    reset_engine()
    settings = Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'reg.db'}",
        upload_dir=str(tmp_path / "uploads"),
        embedding_provider="mock",
        llm_provider="local_grounded",
    )
    await init_db(settings)

    emb = EmbeddingService(settings)
    ingestor = IngestionService(settings, embedding_service=emb)
    factory = get_session_factory(settings)

    async with factory() as db:
        for p in sorted((ROOT / "evaluation" / "corpus").iterdir()):
            if p.is_file():
                await ingestor.ingest_upload(db, p.name, p.read_bytes())

        pipeline = RetrievalPipeline(settings, embedding_service=emb)
        records = await pipeline.load_corpus_records(db)
        bm25 = BM25Retriever(records)

        ds = json.loads((ROOT / "evaluation" / "datasets" / "golden_120.json").read_text("utf-8"))
        dev_answerable = [q for q in ds["questions"] if q["split"] == "dev" and q["answerable"]]

        ret_lists = []
        rel_sets = []
        for q in dev_answerable:
            rel = resolve_relevant_chunks(records, q)
            assert rel, f"No chunks matched anchors for {q['question_id']}"
            cands, _ = await pipeline.retrieve(
                db=db,
                query=q["question"],
                strategy="hybrid",
                top_k=10,
                preloaded_records=records,
                precomputed_bm25=bm25,
            )
            ret_lists.append([c.chunk.chunk_id for c in cands])
            rel_sets.append(rel)

        metrics = aggregate_retrieval_metrics(ret_lists, rel_sets)
        # Documented regression floor even with mock embeddings (BM25 + fusion)
        assert metrics["recall@5"] >= 0.70
        assert metrics["mrr@10"] >= 0.65

    await get_engine().dispose()
    reset_engine()
