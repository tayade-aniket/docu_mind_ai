"""Generation quality metrics: Faithfulness, Context Precision/Recall, Relevancy, Correctness, Citation Accuracy.

Design note on determinism:
LLM-as-judge evaluations (like RAGAS with GPT-4o) are valuable when an API key
is configured, but they can fail due to rate limits or API outages and vary across
judge versions. Every metric here has a documented deterministic baseline so the
evaluation suite never crashes or silently skips examples offline.
"""

from collections.abc import Sequence

from app.reliability.guardrails import (
    ABSTENTION_MESSAGE,
    CITATION_TAG_RE,
    compute_deterministic_faithfulness,
)
from app.retrieval.bm25 import RankedCandidate, tokenize_for_bm25


def token_f1(prediction: str, reference: str) -> float:
    pred_toks = tokenize_for_bm25(CITATION_TAG_RE.sub("", prediction))
    ref_toks = tokenize_for_bm25(reference)
    if not pred_toks or not ref_toks:
        return 0.0
    common: dict[str, int] = {}
    ref_counts: dict[str, int] = {}
    for t in ref_toks:
        ref_counts[t] = ref_counts.get(t, 0) + 1
    for t in pred_toks:
        if ref_counts.get(t, 0) > 0:
            common[t] = common.get(t, 0) + 1
            ref_counts[t] -= 1
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(ref_toks)
    return round(2 * prec * rec / (prec + rec), 4)


def context_precision(retrieved_ids: Sequence[str], relevant_ids: set[str]) -> float:
    """Weighted average precision across ranks where relevant chunks appear (RAGAS-style)."""
    if not retrieved_ids or not relevant_ids:
        return 0.0
    hits = 0
    prec_sum = 0.0
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            hits += 1
            prec_sum += hits / rank
    return round(prec_sum / max(hits, 1), 4) if hits else 0.0


def context_recall(retrieved_ids: Sequence[str], relevant_ids: set[str]) -> float:
    if not relevant_ids:
        return 0.0
    return round(len(set(retrieved_ids) & relevant_ids) / len(relevant_ids), 4)


def answer_relevancy(question: str, answer: str) -> float:
    if not answer.strip() or ABSTENTION_MESSAGE in answer:
        return 0.0
    q_toks = set(tokenize_for_bm25(question))
    a_toks = set(tokenize_for_bm25(CITATION_TAG_RE.sub("", answer)))
    if not q_toks or not a_toks:
        return 0.0
    return round(len(q_toks & a_toks) / len(q_toks), 4)


def citation_accuracy(
    answer: str,
    candidates: list[RankedCandidate],
    relevant_chunk_ids: set[str],
) -> float:
    """Fraction of inline [Ck] citations that point to valid and relevant retrieved chunks."""
    tags = [int(m) for m in CITATION_TAG_RE.findall(answer)]
    if not tags:
        return 0.0
    valid_hits = 0
    for idx in tags:
        if 1 <= idx <= len(candidates):
            cid = candidates[idx - 1].chunk.chunk_id
            if not relevant_chunk_ids or cid in relevant_chunk_ids:
                valid_hits += 1
    return round(valid_hits / len(tags), 4)


def score_generation_example(
    question: str,
    expected_answer: str,
    actual_answer: str,
    candidates: list[RankedCandidate],
    relevant_chunk_ids: set[str],
    answerable: bool,
) -> dict[str, float]:
    retrieved_ids = [c.chunk.chunk_id for c in candidates]
    if not answerable:
        return {
            "faithfulness": 1.0 if ABSTENTION_MESSAGE in actual_answer else 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
            "answer_relevancy": 0.0,
            "answer_correctness": 1.0 if ABSTENTION_MESSAGE in actual_answer else 0.0,
            "citation_accuracy": 1.0 if ABSTENTION_MESSAGE in actual_answer else 0.0,
        }

    faithfulness = compute_deterministic_faithfulness(actual_answer, candidates)
    ctx_prec = context_precision(retrieved_ids, relevant_chunk_ids)
    ctx_rec = context_recall(retrieved_ids, relevant_chunk_ids)
    rel = answer_relevancy(question, actual_answer)
    corr = token_f1(actual_answer, expected_answer)
    cit_acc = citation_accuracy(actual_answer, candidates, relevant_chunk_ids)

    return {
        "faithfulness": faithfulness,
        "context_precision": ctx_prec,
        "context_recall": ctx_rec,
        "answer_relevancy": rel,
        "answer_correctness": corr,
        "citation_accuracy": cit_acc,
    }
