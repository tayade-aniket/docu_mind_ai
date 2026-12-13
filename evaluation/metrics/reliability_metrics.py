"""Reliability metrics: refusal rates, unsupported claims, citation validity, and failure rate."""

from dataclasses import dataclass


@dataclass
class ReliabilityRecord:
    answerable: bool
    abstained: bool
    faithfulness_score: float
    total_citations: int
    invalid_citations_stripped: int
    eval_failed: bool = False


def compute_reliability_metrics(records: list[ReliabilityRecord]) -> dict[str, float | int]:
    total = len(records)
    failed = sum(1 for r in records if r.eval_failed)
    evaluated = [r for r in records if not r.eval_failed]

    unanswerable = [r for r in evaluated if not r.answerable]
    answerable = [r for r in evaluated if r.answerable]

    correct_refusal_rate = (
        sum(1 for r in unanswerable if r.abstained) / len(unanswerable) if unanswerable else 0.0
    )
    false_refusal_rate = (
        sum(1 for r in answerable if r.abstained) / len(answerable) if answerable else 0.0
    )

    answered = [r for r in evaluated if not r.abstained]
    unsupported_claim_rate = (
        sum(1 for r in answered if r.faithfulness_score < 0.7) / len(answered) if answered else 0.0
    )

    total_cit_attempts = sum(r.total_citations + r.invalid_citations_stripped for r in evaluated)
    valid_cits = sum(r.total_citations for r in evaluated)
    citation_validity_rate = valid_cits / total_cit_attempts if total_cit_attempts > 0 else 1.0

    return {
        "total_examples": total,
        "evaluated_examples": len(evaluated),
        "failed_examples": failed,
        "evaluation_failure_rate": round(failed / total, 4) if total else 0.0,
        "correct_refusal_rate": round(correct_refusal_rate, 4),
        "false_refusal_rate": round(false_refusal_rate, 4),
        "unsupported_claim_rate": round(unsupported_claim_rate, 4),
        "citation_validity_rate": round(citation_validity_rate, 4),
    }
