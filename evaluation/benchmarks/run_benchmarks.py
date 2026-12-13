"""Reproducible benchmark & ablation runner for DocuMind AI.

Executes the 8 required experiments using identical questions and relevance
anchors:
  1. BM25 only (baseline)
  2. Dense only (BAAI/bge-small-en-v1.5)
  3. Hybrid RRF (k=60)
  4. Hybrid RRF + Cross-Encoder Reranking (ms-marco-MiniLM-L-6-v2)
  5. Chunk size ablation (200 / 400 / 800 tokens)
  6. Top-K ablation (3 / 5 / 10)
  7. Embedding model comparison (bge-small-en-v1.5 vs all-MiniLM-L6-v2)
  8. Rerank candidate pool ablation (rerank_top_n = 10 / 20 / 40)

Outputs:
  - evaluation/reports/benchmark_summary.json
  - evaluation/reports/benchmark_comparison.csv
  - evaluation/reports/benchmark_report.md
  - evaluation/failure_analysis/failure_cases.json
  - evaluation/failure_analysis/failure_report.md
"""

import argparse
import asyncio
import csv
import json
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"
for p in (str(ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.core.config import Settings  # noqa: E402
from app.database.session import get_engine, get_session_factory, init_db, reset_engine  # noqa: E402
from app.embeddings.service import EmbeddingService  # noqa: E402
from app.evaluation.service import resolve_relevant_chunks  # noqa: E402
from app.generation.llm import LocalGroundedSynthesizer  # noqa: E402
from app.ingestion.service import IngestionService  # noqa: E402
from app.reliability.guardrails import (  # noqa: E402
    ABSTENTION_MESSAGE,
    assess_evidence,
    verify_citations_and_faithfulness,
)
from app.reranking.cross_encoder import CrossEncoderReranker  # noqa: E402
from app.retrieval.bm25 import BM25Retriever  # noqa: E402
from app.retrieval.hybrid import RetrievalPipeline  # noqa: E402

from evaluation.failure_analysis.analyzer import classify_failure  # noqa: E402
from evaluation.metrics.generation_metrics import score_generation_example  # noqa: E402
from evaluation.metrics.reliability_metrics import (  # noqa: E402
    ReliabilityRecord,
    compute_reliability_metrics,
)
from evaluation.metrics.retrieval_metrics import (  # noqa: E402
    aggregate_retrieval_metrics,
    bootstrap_confidence_interval,
)


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "uncommitted"


async def index_corpus(
    db_url: str,
    upload_dir: str,
    embedding_service: EmbeddingService,
    chunk_size: int = 400,
    chunk_overlap: int = 60,
    embedding_model: str = "BAAI/bge-small-en-v1.5",
) -> tuple[Settings, list]:
    reset_engine()
    settings = Settings(
        database_url=db_url,
        upload_dir=upload_dir,
        embedding_provider="sentence_transformers",
        embedding_model=embedding_model,
        default_chunk_size=chunk_size,
        default_chunk_overlap=chunk_overlap,
        llm_provider="local_grounded",
    )
    await init_db(settings)

    corpus_files = sorted((ROOT / "evaluation" / "corpus").iterdir())
    ingestor = IngestionService(settings=settings, embedding_service=embedding_service)
    factory = get_session_factory(settings)
    t0 = time.perf_counter()
    async with factory() as db:
        for path in corpus_files:
            if path.is_file():
                await ingestor.ingest_upload(
                    db=db,
                    filename=path.name,
                    raw_bytes=path.read_bytes(),
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
        pipeline = RetrievalPipeline(settings=settings, embedding_service=embedding_service)
        records = await pipeline.load_corpus_records(db)
    indexing_s = round(time.perf_counter() - t0, 2)
    print(
        f"Indexed {len(corpus_files)} docs -> {len(records)} chunks "
        f"(model={embedding_model}, chunk_size={chunk_size}) in {indexing_s}s",
        flush=True,
    )
    return settings, records


class _MemoizedReranker(CrossEncoderReranker):
    """Caches real CrossEncoder (query, content_hash) scores within a run so
    identical chunks across Top-K / Pool / Chunk-800 ablations don't recompute
    the exact same neural forward pass.
    """

    def __init__(self, inner: CrossEncoderReranker) -> None:
        super().__init__(inner.settings)
        self._inner = inner
        self._cache: dict[tuple[str, str], tuple[float, float]] = {}

    def rerank(self, query: str, candidates: list, top_k: int = 5):
        if not candidates:
            return [], 0.0
        missing = [c for c in candidates if (query, c.chunk.content_hash) not in self._cache]
        if missing:
            scored, elapsed_ms = self._inner.rerank(query, missing, top_k=len(missing))
            per_item_ms = elapsed_ms / max(len(missing), 1)
            for c in scored:
                self._cache[(query, c.chunk.content_hash)] = (c.rerank_score or 0.0, per_item_ms)
            est_ms = elapsed_ms
        else:
            est_ms = sum(self._cache[(query, c.chunk.content_hash)][1] for c in candidates)

        for c in candidates:
            score, _ = self._cache[(query, c.chunk.content_hash)]
            c.rerank_score = score
            c.final_score = score
        ranked = sorted(candidates, key=lambda c: c.final_score, reverse=True)[:top_k]
        return ranked, est_ms


async def run_single_experiment(
    name: str,
    group: str,
    settings: Settings,
    records: list,
    questions: list[dict],
    strategy: str,
    top_k: int = 5,
    rrf_k: int = 60,
    rerank_top_n: int = 20,
    embedding_service: EmbeddingService | None = None,
    reranker: CrossEncoderReranker | None = None,
    bm25_index: BM25Retriever | None = None,
) -> dict:
    pipeline = RetrievalPipeline(
        settings=settings,
        embedding_service=embedding_service,
        reranker=reranker,
    )
    llm = LocalGroundedSynthesizer(settings)
    bm25 = bm25_index or BM25Retriever(records)

    per_q_ret_10: list[list[str]] = []
    per_q_rel: list[set[str]] = []
    gen_scores: list[dict[str, float]] = []
    rel_records: list[ReliabilityRecord] = []
    failures: list[dict] = []
    latencies_ms: list[float] = []
    embed_ms_list: list[float] = []
    rerank_ms_list: list[float] = []
    in_toks = 0
    out_toks = 0
    category_hit5: dict[str, list[float]] = {}

    factory = get_session_factory(settings)
    async with factory() as db:
        for q in questions:
            t_q = time.perf_counter()
            answerable = bool(q.get("answerable", True))
            rel_ids = resolve_relevant_chunks(records, q)

            eval_k = max(10, top_k)
            candidates_10, timings = await pipeline.retrieve(
                db=db,
                query=q["question"],
                strategy=strategy,  # type: ignore[arg-type]
                top_k=eval_k,
                rrf_k=rrf_k,
                rerank_top_n=max(rerank_top_n, eval_k),
                preloaded_records=records,
                precomputed_bm25=bm25,
                embedding_model=settings.embedding_model,
            )
            top_cands = candidates_10[:top_k]
            ret_ids_10 = [c.chunk.chunk_id for c in candidates_10]
            top_ids = [c.chunk.chunk_id for c in top_cands]

            if answerable and rel_ids:
                per_q_ret_10.append(ret_ids_10)
                per_q_rel.append(rel_ids)
                category_hit5.setdefault(q["category"], []).append(
                    1.0 if (set(ret_ids_10[:5]) & rel_ids) else 0.0
                )

            embed_ms_list.append(timings.embedding_ms)
            rerank_ms_list.append(timings.rerank_ms)

            assessment = assess_evidence(
                q["question"],
                top_cands,
                min_evidence_score=settings.min_evidence_score,
                min_lexical_overlap=settings.min_lexical_overlap_for_answer,
            )

            abstained = False
            actual_answer = ""
            faithfulness = 1.0
            stripped = 0
            cit_cnt = 0

            if not assessment.sufficient:
                abstained = True
                actual_answer = ABSTENTION_MESSAGE
            else:
                llm_res = await llm.generate(q["question"], top_cands)
                in_toks += llm_res.input_tokens
                out_toks += llm_res.output_tokens
                if "[INSUFFICIENT_EVIDENCE]" in llm_res.text:
                    abstained = True
                    actual_answer = ABSTENTION_MESSAGE
                else:
                    ver = verify_citations_and_faithfulness(llm_res.text, top_cands)
                    actual_answer = ver.answer
                    faithfulness = ver.faithfulness_score
                    stripped = ver.invalid_citations_stripped
                    cit_cnt = len(ver.citations)

            g_score = score_generation_example(
                question=q["question"],
                expected_answer=q["expected_answer"],
                actual_answer=actual_answer,
                candidates=top_cands,
                relevant_chunk_ids=rel_ids,
                answerable=answerable,
            )
            gen_scores.append(g_score)
            rel_records.append(
                ReliabilityRecord(
                    answerable=answerable,
                    abstained=abstained,
                    faithfulness_score=faithfulness,
                    total_citations=cit_cnt,
                    invalid_citations_stripped=stripped,
                )
            )

            fail = classify_failure(
                question_id=q["question_id"],
                question=q["question"],
                category=q["category"],
                expected_answer=q["expected_answer"],
                actual_answer=actual_answer,
                answerable=answerable,
                abstained=abstained,
                pool_chunk_ids=ret_ids_10,
                top_k_chunk_ids=top_ids,
                retrieved_doc_ids=list(dict.fromkeys(c.chunk.document_filename for c in top_cands)),
                relevant_doc_ids=q.get("relevant_doc_filenames", []),
                relevant_chunk_ids=rel_ids,
                faithfulness_score=faithfulness,
                answer_correctness=g_score["answer_correctness"],
                invalid_citations_stripped=stripped,
            )
            if fail is not None:
                failures.append(fail.to_dict())

            latencies_ms.append((time.perf_counter() - t_q) * 1000.0)

    ret_metrics = aggregate_retrieval_metrics(per_q_ret_10, per_q_rel)
    r5_samples = [
        len(set(ret[:5]) & rel) / len(rel)
        for ret, rel in zip(per_q_ret_10, per_q_rel, strict=True)
        if rel
    ]
    r5_mean, r5_lo, r5_hi = bootstrap_confidence_interval(r5_samples)
    gen_summary = {
        k: round(sum(row[k] for row in gen_scores) / len(gen_scores), 4) for k in gen_scores[0]
    }
    rel_summary = compute_reliability_metrics(rel_records)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    n_q = max(len(questions), 1)
    # Also compute hypothetical hosted gpt-4o-mini cost for engineering comparison
    hosted_cost_1k = round(
        (((in_toks / n_q) * 0.15 + (out_toks / n_q) * 0.60) / 1_000_000.0) * 1000.0, 4
    )

    fail_counts: dict[str, int] = {}
    for f in failures:
        fc = f["failure_category"]
        fail_counts[fc] = fail_counts.get(fc, 0) + 1

    return {
        "experiment": name,
        "group": group,
        "timestamp": datetime.now(UTC).isoformat(),
        "git_commit": _git_sha(),
        "config": {
            "strategy": strategy,
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model if strategy == "hybrid_rerank" else None,
            "chunk_size": settings.default_chunk_size,
            "chunk_overlap": settings.default_chunk_overlap,
            "top_k": top_k,
            "rrf_k": rrf_k,
            "rerank_top_n": rerank_top_n if strategy == "hybrid_rerank" else None,
            "num_chunks": len(records),
            "num_questions": len(questions),
        },
        "retrieval": ret_metrics,
        "recall@5_ci_95": [r5_mean, r5_lo, r5_hi],
        "generation": gen_summary,
        "reliability": rel_summary,
        "category_hit_rate_at_5": {
            c: round(sum(v) / len(v), 4) for c, v in sorted(category_hit5.items())
        },
        "latency": {
            "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "mean_ms": round(float(np.mean(lat_arr)), 2),
            "avg_embedding_ms": round(float(np.mean(embed_ms_list)), 2),
            "avg_rerank_ms": round(float(np.mean(rerank_ms_list)), 2),
        },
        "cost": {
            "local_api_cost_per_1k_usd": 0.0,
            "projected_gpt4o_mini_cost_per_1k_usd": hosted_cost_1k,
            "avg_input_tokens": round(in_toks / n_q, 1),
            "avg_output_tokens": round(out_toks / n_q, 1),
        },
        "failures": {
            "total": len(failures),
            "by_category": fail_counts,
            "cases": failures,
        },
    }


async def run_all(split: str = "all", resume: bool = True) -> None:
    dataset = json.loads((ROOT / "evaluation" / "datasets" / "golden_120.json").read_text("utf-8"))
    questions = dataset["questions"]
    if split != "all":
        questions = [q for q in questions if q["split"] == split]

    cache_dir = ROOT / "evaluation" / "reports" / "runs" / split
    cache_dir.mkdir(parents=True, exist_ok=True)

    def load_cached(exp_name: str) -> dict | None:
        if not resume:
            return None
        p = cache_dir / f"{exp_name}.json"
        if p.exists():
            print(f"  [RESUME] Loaded cached {exp_name}", flush=True)
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def save_cached(exp_name: str, res: dict) -> None:
        (cache_dir / f"{exp_name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(
        f"Running 8-experiment suite on split='{split}' ({len(questions)} questions)...", flush=True
    )
    emb_service = EmbeddingService(Settings(embedding_provider="sentence_transformers"))
    raw_reranker = CrossEncoderReranker(Settings(embedding_provider="sentence_transformers"))
    base_reranker = _MemoizedReranker(raw_reranker)

    results: list[dict] = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp = Path(tmpdir)

        need_base = any(
            load_cached(n) is None
            for n in [
                "Exp1_BM25_Baseline",
                "Exp2_Dense_BGE_Small",
                "Exp3_Hybrid_RRF_k60",
                "Exp4_Hybrid_RRF_CrossEncoder",
                "Exp6_TopK_3",
                "Exp6_TopK_10",
                "Exp8_RerankPool_10",
                "Exp8_RerankPool_40",
            ]
        )
        base_settings = None
        base_records: list = []
        base_bm25 = None
        if need_base:
            base_settings, base_records = await index_corpus(
                db_url=f"sqlite+aiosqlite:///{tmp / 'base.db'}",
                upload_dir=str(tmp / "uploads_base"),
                embedding_service=emb_service,
                chunk_size=400,
                chunk_overlap=60,
                embedding_model="BAAI/bge-small-en-v1.5",
            )
            base_bm25 = BM25Retriever(base_records)

        # Exp 1-4: Core Strategy Comparison
        for exp_name, strat in [
            ("Exp1_BM25_Baseline", "bm25"),
            ("Exp2_Dense_BGE_Small", "dense"),
            ("Exp3_Hybrid_RRF_k60", "hybrid"),
            ("Exp4_Hybrid_RRF_CrossEncoder", "hybrid_rerank"),
        ]:
            cached = load_cached(exp_name)
            if cached is not None:
                results.append(cached)
                continue
            print(f"  Running {exp_name}...", flush=True)
            assert base_settings is not None
            res = await run_single_experiment(
                name=exp_name,
                group="strategy_comparison",
                settings=base_settings,
                records=base_records,
                questions=questions,
                strategy=strat,
                top_k=5,
                rerank_top_n=20,
                embedding_service=emb_service,
                reranker=base_reranker,
                bm25_index=base_bm25,
            )
            save_cached(exp_name, res)
            results.append(res)

        # Exp 5: Chunk size ablation (150 and 800; 400 is Exp4)
        for c_size, c_ov in [(150, 25), (800, 120)]:
            exp_name = f"Exp5_ChunkSize_{c_size}"
            cached = load_cached(exp_name)
            if cached is not None:
                results.append(cached)
                continue
            print(f"  Running {exp_name}...", flush=True)
            c_settings, c_records = await index_corpus(
                db_url=f"sqlite+aiosqlite:///{tmp / f'chunk_{c_size}.db'}",
                upload_dir=str(tmp / f"uploads_{c_size}"),
                embedding_service=emb_service,
                chunk_size=c_size,
                chunk_overlap=c_ov,
                embedding_model="BAAI/bge-small-en-v1.5",
            )
            res = await run_single_experiment(
                name=exp_name,
                group="chunk_size_ablation",
                settings=c_settings,
                records=c_records,
                questions=questions,
                strategy="hybrid_rerank",
                top_k=5,
                rerank_top_n=20,
                embedding_service=emb_service,
                reranker=base_reranker,
            )
            save_cached(exp_name, res)
            results.append(res)

        # Exp 6: Top-K ablation (k=3 and k=10; k=5 is Exp4)
        for k_val in (3, 10):
            exp_name = f"Exp6_TopK_{k_val}"
            cached = load_cached(exp_name)
            if cached is not None:
                results.append(cached)
                continue
            print(f"  Running {exp_name}...", flush=True)
            assert base_settings is not None
            res = await run_single_experiment(
                name=exp_name,
                group="top_k_ablation",
                settings=base_settings,
                records=base_records,
                questions=questions,
                strategy="hybrid_rerank",
                top_k=k_val,
                rerank_top_n=20,
                embedding_service=emb_service,
                reranker=base_reranker,
                bm25_index=base_bm25,
            )
            save_cached(exp_name, res)
            results.append(res)

        # Exp 7: Embedding model comparison (all-MiniLM-L6-v2 vs bge-small-en-v1.5)
        exp_name = "Exp7_EmbedModel_MiniLM_L6_v2"
        cached = load_cached(exp_name)
        if cached is not None:
            results.append(cached)
        else:
            try:
                print(f"  Running {exp_name}...", flush=True)
                m_settings, m_records = await index_corpus(
                    db_url=f"sqlite+aiosqlite:///{tmp / 'minilm.db'}",
                    upload_dir=str(tmp / "uploads_minilm"),
                    embedding_service=emb_service,
                    chunk_size=400,
                    chunk_overlap=60,
                    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                )
                res = await run_single_experiment(
                    name=exp_name,
                    group="embedding_model_ablation",
                    settings=m_settings,
                    records=m_records,
                    questions=questions,
                    strategy="dense",
                    top_k=5,
                    embedding_service=emb_service,
                    reranker=raw_reranker,
                )
                save_cached(exp_name, res)
                results.append(res)
            except Exception as exc:
                print(f"  [WARN] Exp7 skipped due to model load error: {exc}", flush=True)

        # Exp 8: Reranking candidate pool ablation (pool=10 and pool=40; pool=20 is Exp4)
        for pool_n in (10, 40):
            exp_name = f"Exp8_RerankPool_{pool_n}"
            cached = load_cached(exp_name)
            if cached is not None:
                results.append(cached)
                continue
            print(f"  Running {exp_name}...", flush=True)
            assert base_settings is not None
            res = await run_single_experiment(
                name=exp_name,
                group="rerank_pool_ablation",
                settings=base_settings,
                records=base_records,
                questions=questions,
                strategy="hybrid_rerank",
                top_k=5,
                rerank_top_n=pool_n,
                embedding_service=emb_service,
                reranker=base_reranker,
                bm25_index=base_bm25,
            )
            save_cached(exp_name, res)
            results.append(res)

    await get_engine().dispose()
    reset_engine()
    _write_outputs(results, split)


def _write_outputs(results: list[dict], split: str) -> None:
    reports_dir = ROOT / "evaluation" / "reports"
    fa_dir = ROOT / "evaluation" / "failure_analysis"
    reports_dir.mkdir(parents=True, exist_ok=True)
    fa_dir.mkdir(parents=True, exist_ok=True)

    # Strip full per-case lists from summary JSON to keep API response lean
    compact_experiments = []
    for r in results:
        copy = {k: v for k, v in r.items() if k != "failures"}
        copy["failures"] = {
            "total": r["failures"]["total"],
            "by_category": r["failures"]["by_category"],
        }
        compact_experiments.append(copy)

    # Use Exp4 (Hybrid + Cross-Encoder) failure cases for detailed failure report
    exp4 = next(
        (r for r in results if r["experiment"] == "Exp4_Hybrid_RRF_CrossEncoder"), results[0]
    )
    exp1 = next((r for r in results if r["experiment"] == "Exp1_BM25_Baseline"), results[0])

    summary_payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "split": split,
        "dataset_version": "golden_120_v1",
        "experiments": compact_experiments,
        "failure_analysis": exp4["failures"]["cases"][:30],
    }
    (reports_dir / "benchmark_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    (fa_dir / "failure_cases.json").write_text(
        json.dumps(exp4["failures"]["cases"], indent=2), encoding="utf-8"
    )

    # CSV comparison table
    csv_path = reports_dir / "benchmark_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "experiment",
                "group",
                "strategy",
                "chunk_size",
                "top_k",
                "precision@5",
                "recall@5",
                "hit_rate@5",
                "mrr@10",
                "ndcg@10",
                "faithfulness",
                "citation_accuracy",
                "correct_refusal_rate",
                "false_refusal_rate",
                "p50_ms",
                "p95_ms",
                "avg_rerank_ms",
                "projected_gpt4o_mini_cost_per_1k_usd",
            ]
        )
        for r in results:
            ret = r["retrieval"]
            gen = r["generation"]
            rel = r["reliability"]
            lat = r["latency"]
            cfg = r["config"]
            writer.writerow(
                [
                    r["experiment"],
                    r["group"],
                    cfg["strategy"],
                    cfg["chunk_size"],
                    cfg["top_k"],
                    ret.get("precision@5", 0),
                    ret.get("recall@5", 0),
                    ret.get("hit_rate@5", 0),
                    ret.get("mrr@10", 0),
                    ret.get("ndcg@10", 0),
                    gen.get("faithfulness", 0),
                    gen.get("citation_accuracy", 0),
                    rel.get("correct_refusal_rate", 0),
                    rel.get("false_refusal_rate", 0),
                    lat["p50_ms"],
                    lat["p95_ms"],
                    lat["avg_rerank_ms"],
                    r["cost"]["projected_gpt4o_mini_cost_per_1k_usd"],
                ]
            )

    # Markdown report
    base_r5 = exp1["retrieval"].get("recall@5", 0.0)
    lines = [
        f"# DocuMind AI Benchmark Report ({split} split)",
        "",
        f"Generated: `{summary_payload['generated_at']}` | Dataset: `golden_120_v1`",
        "",
        "| Experiment | Strategy | Recall@5 | Delta vs BM25 | MRR@10 | nDCG@10 | Faithfulness | Refusal Acc | p50 (ms) | p95 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        ret = r["retrieval"]
        r5 = ret.get("recall@5", 0.0)
        delta = r5 - base_r5
        lines.append(
            f"| {r['experiment']} | {r['config']['strategy']} | {r5:.4f} | {delta:+.4f} | "
            f"{ret.get('mrr@10', 0.0):.4f} | {ret.get('ndcg@10', 0.0):.4f} | "
            f"{r['generation'].get('faithfulness', 0.0):.4f} | "
            f"{r['reliability'].get('correct_refusal_rate', 0.0):.4f} | "
            f"{r['latency']['p50_ms']:.1f} | {r['latency']['p95_ms']:.1f} |"
        )
    (reports_dir / "benchmark_report.md").write_text("\n".join(lines), encoding="utf-8")

    # Failure analysis markdown
    fa_lines = [
        "# Failure Analysis Report (Exp4: Hybrid RRF + Cross-Encoder)",
        "",
        f"Total flagged cases: **{exp4['failures']['total']}**",
        "",
        "## Breakdown by Category",
        "",
    ]
    for cat, cnt in sorted(exp4["failures"]["by_category"].items()):
        fa_lines.append(f"- `{cat}`: {cnt}")
    fa_lines.extend(["", "## Representative Failure Cases", ""])
    for fc in exp4["failures"]["cases"][:10]:
        fa_lines.extend(
            [
                f"### {fc['question_id']} ({fc['category']}) — `{fc['failure_category']}`",
                f"- **Question:** {fc['question']}",
                f"- **Root cause:** {fc['root_cause']}",
                f"- **Suggested improvement:** {fc['suggested_improvement']}",
                "",
            ]
        )
    (fa_dir / "failure_report.md").write_text("\n".join(fa_lines), encoding="utf-8")
    print(f"Wrote benchmark reports to {reports_dir} and failure analysis to {fa_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DocuMind AI reproducible benchmarks.")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument(
        "--no-resume", action="store_true", help="Ignore cached per-experiment checkpoints"
    )
    args = parser.parse_args()
    asyncio.run(run_all(split=args.split, resume=not args.no_resume))


if __name__ == "__main__":
    main()
