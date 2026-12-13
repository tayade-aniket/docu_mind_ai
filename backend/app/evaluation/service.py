"""Evaluation runner service connecting FastAPI endpoints to the benchmark engine."""

import json
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import DocumentValidationError, ResourceNotFoundError
from app.core.logging import get_logger
from app.database.session import get_session_factory
from app.generation.llm import get_llm_provider
from app.generation.service import estimate_cost_usd
from app.models.entities import EvaluationRun
from app.reliability.guardrails import (
    ABSTENTION_MESSAGE,
    assess_evidence,
    verify_citations_and_faithfulness,
)
from app.retrieval.bm25 import BM25Retriever, ChunkRecord
from app.retrieval.hybrid import RetrievalPipeline
from app.schemas.evaluation import EvaluationCompareResponse, EvaluationRunOut, EvaluationRunRequest

# Ensure top-level `evaluation/` package is importable regardless of launch cwd
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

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

logger = get_logger(__name__)


def _git_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(_REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def resolve_relevant_chunks(
    records: list[ChunkRecord],
    item: dict,
) -> set[str]:
    """Match ground-truth relevant chunks by filename + evidence substring anchors.

    Why match via evidence spans instead of hardcoding UUIDs?
    Document UUIDs change across database resets and chunk IDs change when we
    run chunk-size ablations (Experiment 5: 200 vs 400 vs 800 tokens). Matching
    against verified evidence substrings keeps relevance labels fair across every
    chunking configuration.
    """
    if not item.get("answerable", True):
        return set()

    expected_files = set(item.get("relevant_doc_filenames", []))
    evidence_anchors = [a.lower() for a in item.get("evidence_anchors", []) if a]
    matched: set[str] = set()

    for rec in records:
        if expected_files and rec.document_filename not in expected_files:
            continue
        content_lower = rec.content.lower()
        if any(anchor in content_lower for anchor in evidence_anchors):
            matched.add(rec.chunk_id)

    return matched


class EvaluationService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    async def create_and_start_run(
        self,
        db: AsyncSession,
        req: EvaluationRunRequest,
        run_inline: bool = False,
    ) -> EvaluationRun:
        dataset_path = Path(self.settings.eval_dataset_path)
        if not dataset_path.is_absolute():
            dataset_path = _REPO_ROOT / dataset_path
        if not dataset_path.exists():
            raise DocumentValidationError(
                f"Evaluation dataset not found at '{dataset_path}'",
                code="DATASET_NOT_FOUND",
            )

        run = EvaluationRun(
            id=str(uuid.uuid4()),
            name=req.name,
            status="running",
            dataset_version="golden_120_v1",
            git_commit=_git_commit_sha(),
            config_json=req.model_dump(),
        )
        db.add(run)
        await db.commit()
        await db.refresh(run)

        if run_inline:
            await self.execute_run(run.id, req)
            await db.refresh(run)
        return run

    async def execute_run(self, run_id: str, req: EvaluationRunRequest) -> None:
        """Execute full benchmark against the current indexed corpus and persist results."""
        factory = get_session_factory(self.settings)
        async with factory() as db:
            run = await db.get(EvaluationRun, run_id)
            if run is None:
                return
            try:
                dataset_path = Path(self.settings.eval_dataset_path)
                if not dataset_path.is_absolute():
                    dataset_path = _REPO_ROOT / dataset_path
                payload = json.loads(dataset_path.read_text(encoding="utf-8"))
                questions = payload.get("questions", [])
                if req.split != "all":
                    questions = [q for q in questions if q.get("split") == req.split]

                pipeline = RetrievalPipeline(self.settings)
                records = await pipeline.load_corpus_records(db)
                if not records:
                    raise DocumentValidationError(
                        "No indexed documents found in database. Upload or seed corpus first.",
                        code="EMPTY_CORPUS",
                    )

                bm25_index = BM25Retriever(records)
                llm = get_llm_provider(self.settings)

                per_query_retrieved_10: list[list[str]] = []
                per_query_relevant: list[set[str]] = []
                gen_scores: list[dict[str, float]] = []
                reliability_records: list[ReliabilityRecord] = []
                failures: list[dict] = []
                latencies_ms: list[float] = []
                embed_latencies: list[float] = []
                rerank_latencies: list[float] = []
                total_in_tokens = 0
                total_out_tokens = 0
                total_cost = 0.0
                category_stats: dict[str, list[float]] = {}

                for q in questions:
                    q_start = time.perf_counter()
                    answerable = bool(q.get("answerable", True))
                    rel_ids = resolve_relevant_chunks(records, q)

                    try:
                        # Retrieve up to max(10, req.top_k) so Recall@10/nDCG@10 are accurate
                        eval_k = max(10, req.top_k)
                        candidates_10, timings = await pipeline.retrieve(
                            db=db,
                            query=q["question"],
                            strategy=req.strategy,
                            top_k=eval_k,
                            rrf_k=req.rrf_k,
                            rerank_top_n=max(req.rerank_top_n, eval_k),
                            preloaded_records=records,
                            precomputed_bm25=bm25_index,
                        )
                        top_k_cands = candidates_10[: req.top_k]
                        ret_ids_10 = [c.chunk.chunk_id for c in candidates_10]
                        top_k_ids = [c.chunk.chunk_id for c in top_k_cands]

                        if answerable and rel_ids:
                            per_query_retrieved_10.append(ret_ids_10)
                            per_query_relevant.append(rel_ids)

                        embed_latencies.append(timings.embedding_ms)
                        rerank_latencies.append(timings.rerank_ms)

                        abstained = False
                        actual_answer = ""
                        faithfulness = 1.0
                        stripped = 0
                        cit_count = 0

                        if req.include_generation:
                            assessment = assess_evidence(
                                q["question"],
                                top_k_cands,
                                min_evidence_score=self.settings.min_evidence_score,
                                min_lexical_overlap=self.settings.min_lexical_overlap_for_answer,
                            )
                            if not assessment.sufficient:
                                abstained = True
                                actual_answer = ABSTENTION_MESSAGE
                            else:
                                llm_res = await llm.generate(q["question"], top_k_cands)
                                total_in_tokens += llm_res.input_tokens
                                total_out_tokens += llm_res.output_tokens
                                total_cost += estimate_cost_usd(
                                    self.settings,
                                    llm_res.input_tokens,
                                    llm_res.output_tokens,
                                    len(q["question"].split()),
                                )
                                if "[INSUFFICIENT_EVIDENCE]" in llm_res.text:
                                    abstained = True
                                    actual_answer = ABSTENTION_MESSAGE
                                else:
                                    verified = verify_citations_and_faithfulness(
                                        llm_res.text, top_k_cands
                                    )
                                    actual_answer = verified.answer
                                    faithfulness = verified.faithfulness_score
                                    stripped = verified.invalid_citations_stripped
                                    cit_count = len(verified.citations)

                            g_score = score_generation_example(
                                question=q["question"],
                                expected_answer=q["expected_answer"],
                                actual_answer=actual_answer,
                                candidates=top_k_cands,
                                relevant_chunk_ids=rel_ids,
                                answerable=answerable,
                            )
                            gen_scores.append(g_score)
                            reliability_records.append(
                                ReliabilityRecord(
                                    answerable=answerable,
                                    abstained=abstained,
                                    faithfulness_score=faithfulness,
                                    total_citations=cit_count,
                                    invalid_citations_stripped=stripped,
                                )
                            )

                            failure = classify_failure(
                                question_id=q["question_id"],
                                question=q["question"],
                                category=q["category"],
                                expected_answer=q["expected_answer"],
                                actual_answer=actual_answer,
                                answerable=answerable,
                                abstained=abstained,
                                pool_chunk_ids=ret_ids_10,
                                top_k_chunk_ids=top_k_ids,
                                retrieved_doc_ids=list(
                                    dict.fromkeys(c.chunk.document_filename for c in top_k_cands)
                                ),
                                relevant_doc_ids=q.get("relevant_doc_filenames", []),
                                relevant_chunk_ids=rel_ids,
                                faithfulness_score=faithfulness,
                                answer_correctness=g_score["answer_correctness"],
                                invalid_citations_stripped=stripped,
                            )
                            if failure is not None:
                                failures.append(failure.to_dict())

                        if answerable and rel_ids:
                            hit5 = 1.0 if (set(ret_ids_10[:5]) & rel_ids) else 0.0
                            category_stats.setdefault(q["category"], []).append(hit5)

                        latencies_ms.append((time.perf_counter() - q_start) * 1000.0)
                    except Exception as exc:
                        logger.warning("Eval failure on %s: %s", q.get("question_id"), exc)
                        reliability_records.append(
                            ReliabilityRecord(
                                answerable=answerable,
                                abstained=False,
                                faithfulness_score=0.0,
                                total_citations=0,
                                invalid_citations_stripped=0,
                                eval_failed=True,
                            )
                        )
                        failures.append(
                            {
                                "question_id": q.get("question_id"),
                                "question": q.get("question"),
                                "category": q.get("category"),
                                "failure_category": "evaluation_or_infrastructure_failure",
                                "root_cause": str(exc),
                            }
                        )

                retrieval_summary = aggregate_retrieval_metrics(
                    per_query_retrieved_10, per_query_relevant
                )
                # Bootstrap CI on Recall@5
                recall_5_samples = [
                    len(set(ret[:5]) & rel) / len(rel)
                    for ret, rel in zip(per_query_retrieved_10, per_query_relevant, strict=True)
                    if rel
                ]
                mean_r5, ci_lo, ci_hi = bootstrap_confidence_interval(recall_5_samples)

                gen_summary: dict[str, float] = {}
                if gen_scores:
                    keys = gen_scores[0].keys()
                    gen_summary = {
                        k: round(sum(row[k] for row in gen_scores) / len(gen_scores), 4)
                        for k in keys
                    }

                rel_summary = (
                    compute_reliability_metrics(reliability_records) if reliability_records else {}
                )

                lat_arr = (
                    np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
                )
                n_q = max(len(questions), 1)
                latency_stats = {
                    "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
                    "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
                    "mean_ms": round(float(np.mean(lat_arr)), 2),
                    "avg_embedding_ms": round(float(np.mean(embed_latencies or [0.0])), 2),
                    "avg_rerank_ms": round(float(np.mean(rerank_latencies or [0.0])), 2),
                }
                cost_stats = {
                    "llm_provider": self.settings.llm_provider,
                    "total_input_tokens": total_in_tokens,
                    "total_output_tokens": total_out_tokens,
                    "avg_tokens_per_query": round((total_in_tokens + total_out_tokens) / n_q, 1),
                    "total_cost_usd": round(total_cost, 6),
                    "estimated_cost_per_1000_queries_usd": round((total_cost / n_q) * 1000.0, 4),
                }

                failure_counts: dict[str, int] = {}
                for f in failures:
                    fc = f.get("failure_category", "unknown")
                    failure_counts[fc] = failure_counts.get(fc, 0) + 1

                run.metrics_json = {
                    "retrieval": retrieval_summary,
                    "recall@5_ci_95": [mean_r5, ci_lo, ci_hi],
                    "generation": gen_summary,
                    "reliability": rel_summary,
                    "category_hit_rate_at_5": {
                        cat: round(sum(vals) / len(vals), 4) for cat, vals in category_stats.items()
                    },
                }
                run.latency_stats_json = latency_stats
                run.cost_stats_json = cost_stats
                run.failure_summary_json = {
                    "total_failures": len(failures),
                    "by_category": failure_counts,
                    "examples": failures[:25],
                }
                run.status = "completed"
                run.completed_at = datetime.now(UTC)
                await db.commit()
            except Exception as exc:
                logger.exception("Evaluation run %s failed", run_id)
                run.status = "failed"
                run.error_message = str(exc)
                run.completed_at = datetime.now(UTC)
                await db.commit()

    async def list_runs(self, db: AsyncSession) -> list[EvaluationRun]:
        rows = (
            await db.scalars(select(EvaluationRun).order_by(EvaluationRun.created_at.desc()))
        ).all()
        return list(rows)

    async def get_run(self, db: AsyncSession, run_id: str) -> EvaluationRun:
        run = await db.get(EvaluationRun, run_id)
        if run is None:
            raise ResourceNotFoundError("EvaluationRun", run_id)
        return run

    async def compare_runs(self, db: AsyncSession) -> EvaluationCompareResponse:
        runs = [r for r in await self.list_runs(db) if r.status == "completed"]
        out_runs = [_to_run_out(r) for r in runs]
        if not out_runs:
            return EvaluationCompareResponse(baseline_id=None, runs=[], comparison_rows=[])

        # Treat earliest completed run (or bm25 if present) as baseline
        baseline = next(
            (r for r in reversed(out_runs) if r.config.get("strategy") == "bm25"),
            out_runs[-1],
        )
        base_r5 = baseline.metrics.get("retrieval", {}).get("recall@5", 0.0)
        base_mrr = baseline.metrics.get("retrieval", {}).get("mrr@10", 0.0)

        rows: list[dict] = []
        for r in out_runs:
            ret = r.metrics.get("retrieval", {})
            gen = r.metrics.get("generation", {})
            rel = r.metrics.get("reliability", {})
            r5 = ret.get("recall@5", 0.0)
            mrr = ret.get("mrr@10", 0.0)
            rows.append(
                {
                    "id": r.id,
                    "name": r.name,
                    "strategy": r.config.get("strategy"),
                    "recall@5": r5,
                    "recall@5_delta": round(r5 - base_r5, 4),
                    "mrr@10": mrr,
                    "mrr@10_delta": round(mrr - base_mrr, 4),
                    "ndcg@10": ret.get("ndcg@10", 0.0),
                    "faithfulness": gen.get("faithfulness"),
                    "citation_accuracy": gen.get("citation_accuracy"),
                    "correct_refusal_rate": rel.get("correct_refusal_rate"),
                    "p95_ms": r.latency_stats.get("p95_ms", 0.0),
                    "cost_per_1k_usd": r.cost_stats.get("estimated_cost_per_1000_queries_usd", 0.0),
                }
            )
        return EvaluationCompareResponse(
            baseline_id=baseline.id, runs=out_runs, comparison_rows=rows
        )


def _to_run_out(run: EvaluationRun) -> EvaluationRunOut:
    return EvaluationRunOut(
        id=run.id,
        name=run.name,
        status=run.status,
        dataset_version=run.dataset_version,
        git_commit=run.git_commit,
        config=run.config_json,
        metrics=run.metrics_json,
        latency_stats=run.latency_stats_json,
        cost_stats=run.cost_stats_json,
        failure_summary=run.failure_summary_json,
        error_message=run.error_message,
        created_at=run.created_at,
        completed_at=run.completed_at,
    )
