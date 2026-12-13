"""Retrieval evaluation metrics: Precision@K, Recall@K, Hit Rate@K, MRR@K, and nDCG@K.

Handling questions with zero relevant documents (Unanswerable category):
Questions with no relevant chunks in the corpus cannot have a meaningful
Recall@K or MRR@K (0/0 is undefined). We therefore compute retrieval metrics
strictly over the answerable subset and report unanswerable behavior separately
through Correct Refusal Rate and False Refusal Rate in reliability_metrics.py.
"""

import math
import random
from collections.abc import Sequence


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = list(retrieved_ids[:k])
    if not top:
        return 0.0
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / len(top)


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    top = set(retrieved_ids[:k])
    return len(top & relevant_ids) / len(relevant_ids)


def hit_rate_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    top = set(retrieved_ids[:k])
    return 1.0 if (top & relevant_ids) else 0.0


def mrr_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Binary-relevance nDCG@K with log2(rank + 1) discounting."""
    if not relevant_ids or k <= 0:
        return 0.0
    dcg = 0.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def aggregate_retrieval_metrics(
    per_query_retrieved: list[list[str]],
    per_query_relevant: list[set[str]],
    k_values: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Compute mean Precision, Recall, Hit Rate, MRR, and nDCG across answerable queries."""
    valid_pairs = [
        (ret, rel) for ret, rel in zip(per_query_retrieved, per_query_relevant, strict=True) if rel
    ]
    if not valid_pairs:
        return {}

    n = len(valid_pairs)
    summary: dict[str, float] = {"evaluated_answerable_queries": float(n)}
    for k in k_values:
        summary[f"precision@{k}"] = round(
            sum(precision_at_k(ret, rel, k) for ret, rel in valid_pairs) / n, 4
        )
        summary[f"recall@{k}"] = round(
            sum(recall_at_k(ret, rel, k) for ret, rel in valid_pairs) / n, 4
        )
        summary[f"hit_rate@{k}"] = round(
            sum(hit_rate_at_k(ret, rel, k) for ret, rel in valid_pairs) / n, 4
        )
        summary[f"mrr@{k}"] = round(sum(mrr_at_k(ret, rel, k) for ret, rel in valid_pairs) / n, 4)
        summary[f"ndcg@{k}"] = round(sum(ndcg_at_k(ret, rel, k) for ret, rel in valid_pairs) / n, 4)
    return summary


def bootstrap_confidence_interval(
    scores: Sequence[float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean, lower_ci, upper_ci) via percentile bootstrap."""
    if not scores:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(scores)
    means = []
    for _ in range(n_resamples):
        sample = [scores[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, int(alpha * n_resamples))
    hi_idx = min(n_resamples - 1, int((1.0 - alpha) * n_resamples))
    return (
        round(sum(scores) / n, 4),
        round(means[lo_idx], 4),
        round(means[hi_idx], 4),
    )
