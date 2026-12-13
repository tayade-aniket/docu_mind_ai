"""Structured failure taxonomy and root-cause classifier for RAG benchmarks.

Every failed question is categorized into one of 8 failure modes so engineering
iterations target the actual bottleneck (retrieval vs ranking vs abstention vs
generation) instead of guessing.
"""

from dataclasses import asdict, dataclass


@dataclass
class FailureCase:
    question_id: str
    question: str
    category: str
    expected_answer: str
    actual_answer: str
    retrieved_doc_ids: list[str]
    relevant_doc_ids: list[str]
    relevant_chunks_missed: list[str]
    failure_category: str
    root_cause: str
    suggested_improvement: str

    def to_dict(self) -> dict:
        return asdict(self)


def classify_failure(
    question_id: str,
    question: str,
    category: str,
    expected_answer: str,
    actual_answer: str,
    answerable: bool,
    abstained: bool,
    pool_chunk_ids: list[str],
    top_k_chunk_ids: list[str],
    retrieved_doc_ids: list[str],
    relevant_doc_ids: list[str],
    relevant_chunk_ids: set[str],
    faithfulness_score: float,
    answer_correctness: float,
    invalid_citations_stripped: int,
    eval_error: str | None = None,
) -> FailureCase | None:
    """Return a FailureCase if the example failed quality thresholds, else None."""
    missed_chunks = sorted(relevant_chunk_ids - set(top_k_chunk_ids))

    if eval_error:
        return FailureCase(
            question_id=question_id,
            question=question,
            category=category,
            expected_answer=expected_answer,
            actual_answer=actual_answer,
            retrieved_doc_ids=retrieved_doc_ids,
            relevant_doc_ids=relevant_doc_ids,
            relevant_chunks_missed=missed_chunks,
            failure_category="evaluation_or_infrastructure_failure",
            root_cause=f"Evaluation raised an error: {eval_error}",
            suggested_improvement="Inspect stack trace and add retry/timeout safeguards.",
        )

    # Unanswerable query that was NOT refused
    if not answerable:
        if not abstained:
            return FailureCase(
                question_id=question_id,
                question=question,
                category=category,
                expected_answer=expected_answer,
                actual_answer=actual_answer,
                retrieved_doc_ids=retrieved_doc_ids,
                relevant_doc_ids=relevant_doc_ids,
                relevant_chunks_missed=[],
                failure_category="abstention_failure",
                root_cause="System answered an unanswerable question instead of abstaining.",
                suggested_improvement="Raise min_evidence_score or require higher entity overlap before generating.",
            )
        return None

    # Answerable query that was falsely refused
    if abstained:
        hit_in_pool = bool(relevant_chunk_ids & set(pool_chunk_ids))
        hit_in_top_k = bool(relevant_chunk_ids & set(top_k_chunk_ids))
        if not hit_in_pool:
            return FailureCase(
                question_id=question_id,
                question=question,
                category=category,
                expected_answer=expected_answer,
                actual_answer=actual_answer,
                retrieved_doc_ids=retrieved_doc_ids,
                relevant_doc_ids=relevant_doc_ids,
                relevant_chunks_missed=missed_chunks,
                failure_category="retrieval_failure",
                root_cause="Relevant chunk was absent from initial retrieval candidate pool, triggering abstention.",
                suggested_improvement="Increase retrieval pool size or tune chunking/BM25 query expansion.",
            )
        if not hit_in_top_k:
            return FailureCase(
                question_id=question_id,
                question=question,
                category=category,
                expected_answer=expected_answer,
                actual_answer=actual_answer,
                retrieved_doc_ids=retrieved_doc_ids,
                relevant_doc_ids=relevant_doc_ids,
                relevant_chunks_missed=missed_chunks,
                failure_category="ranking_failure",
                root_cause="Relevant chunk appeared in candidate pool but dropped outside top_k after fusion/reranking.",
                suggested_improvement="Tune RRF constant k or increase rerank_top_n / top_k.",
            )
        return FailureCase(
            question_id=question_id,
            question=question,
            category=category,
            expected_answer=expected_answer,
            actual_answer=actual_answer,
            retrieved_doc_ids=retrieved_doc_ids,
            relevant_doc_ids=relevant_doc_ids,
            relevant_chunks_missed=missed_chunks,
            failure_category="abstention_failure",
            root_cause="Relevant chunk was retrieved in top_k, but evidence threshold caused a false refusal.",
            suggested_improvement="Calibrate min_evidence_score using dev split precision-recall curve.",
        )

    # Answered query checks
    if relevant_chunk_ids and not (relevant_chunk_ids & set(top_k_chunk_ids)):
        in_pool = bool(relevant_chunk_ids & set(pool_chunk_ids))
        f_cat = "ranking_failure" if in_pool else "retrieval_failure"
        cause = (
            "Relevant chunk was in candidate pool but ranked below top_k."
            if in_pool
            else "No relevant chunk reached the initial candidate pool."
        )
        suggestion = (
            "Increase top_k or re-evaluate cross-encoder weighting."
            if in_pool
            else "Check chunk size/overlap or domain terminology coverage."
        )
        return FailureCase(
            question_id=question_id,
            question=question,
            category=category,
            expected_answer=expected_answer,
            actual_answer=actual_answer,
            retrieved_doc_ids=retrieved_doc_ids,
            relevant_doc_ids=relevant_doc_ids,
            relevant_chunks_missed=missed_chunks,
            failure_category=f_cat,
            root_cause=cause,
            suggested_improvement=suggestion,
        )

    if invalid_citations_stripped > 0:
        return FailureCase(
            question_id=question_id,
            question=question,
            category=category,
            expected_answer=expected_answer,
            actual_answer=actual_answer,
            retrieved_doc_ids=retrieved_doc_ids,
            relevant_doc_ids=relevant_doc_ids,
            relevant_chunks_missed=missed_chunks,
            failure_category="citation_failure",
            root_cause=f"Generated {invalid_citations_stripped} out-of-range/invalid citation tag(s).",
            suggested_improvement="Tighten citation formatting instructions and post-validation.",
        )

    if faithfulness_score < 0.70:
        return FailureCase(
            question_id=question_id,
            question=question,
            category=category,
            expected_answer=expected_answer,
            actual_answer=actual_answer,
            retrieved_doc_ids=retrieved_doc_ids,
            relevant_doc_ids=relevant_doc_ids,
            relevant_chunks_missed=missed_chunks,
            failure_category="generation_failure",
            root_cause=f"Low faithfulness ({faithfulness_score:.2f}); claims exceeded retrieved context.",
            suggested_improvement="Lower LLM temperature and constrain synthesis to extracted evidence sentences.",
        )

    if len(relevant_chunk_ids) > 1 and missed_chunks and answer_correctness < 0.25:
        return FailureCase(
            question_id=question_id,
            question=question,
            category=category,
            expected_answer=expected_answer,
            actual_answer=actual_answer,
            retrieved_doc_ids=retrieved_doc_ids,
            relevant_doc_ids=relevant_doc_ids,
            relevant_chunks_missed=missed_chunks,
            failure_category="context_construction_failure",
            root_cause="Multi-hop evidence was split; only partial chunks fit into top_k context.",
            suggested_improvement="Increase top_k for multi-hop queries or enable parent/neighbor chunk expansion.",
        )

    if answer_correctness < 0.22:
        return FailureCase(
            question_id=question_id,
            question=question,
            category=category,
            expected_answer=expected_answer,
            actual_answer=actual_answer,
            retrieved_doc_ids=retrieved_doc_ids,
            relevant_doc_ids=relevant_doc_ids,
            relevant_chunks_missed=missed_chunks,
            failure_category="generation_failure",
            root_cause="Relevant chunks retrieved, but generated answer missed key expected facts.",
            suggested_improvement="Refine synthesis ranking or prompt instructions for direct fact extraction.",
        )

    return None
