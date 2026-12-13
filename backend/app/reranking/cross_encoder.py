"""Cross-encoder reranking stage for refining top-N hybrid candidates.

Bi-encoders (used in dense search) encode query and passage separately, so they
cannot attend across query-document token pairs. A cross-encoder scores each
(query, passage) pair jointly, which improves fine-grained ranking at the cost
of extra CPU/GPU inference latency proportional to rerank_top_n.
"""

import math
import time

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.retrieval.bm25 import RankedCandidate, tokenize_for_bm25

logger = get_logger(__name__)


class CrossEncoderReranker:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._model = None

    def is_loaded(self) -> bool:
        return self.settings.embedding_provider == "mock" or self._model is not None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            t0 = time.perf_counter()
            logger.info("Loading cross-encoder model: %s", self.settings.reranker_model)
            self._model = CrossEncoder(self.settings.reranker_model)
            logger.info(
                "Loaded cross-encoder %s in %.2fs",
                self.settings.reranker_model,
                time.perf_counter() - t0,
            )
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RankedCandidate],
        top_k: int = 5,
    ) -> tuple[list[RankedCandidate], float]:
        """Score (query, candidate.content) pairs and return top_k reordered."""
        if not candidates:
            return [], 0.0

        t0 = time.perf_counter()

        if self.settings.embedding_provider == "mock":
            # Deterministic lexical+RRF proxy when running fast mock-embedding tests
            q_terms = set(tokenize_for_bm25(query))
            for cand in candidates:
                c_terms = set(tokenize_for_bm25(cand.chunk.content))
                overlap = len(q_terms & c_terms) / max(len(q_terms), 1)
                raw = (cand.rrf_score or 0.0) * 10.0 + overlap
                cand.rerank_score = round(raw, 4)
                cand.final_score = cand.rerank_score
            ranked = sorted(candidates, key=lambda c: c.final_score, reverse=True)[:top_k]
            return ranked, (time.perf_counter() - t0) * 1000.0

        model = self._get_model()
        pairs = [(query, cand.chunk.content) for cand in candidates]
        raw_logits = model.predict(pairs, batch_size=32, show_progress_bar=False)

        for cand, logit in zip(candidates, raw_logits, strict=True):
            # Convert raw MS-MARCO logit into (0, 1) via sigmoid so threshold checks
            # and UI score bars stay interpretable alongside cosine similarity.
            prob = 1.0 / (1.0 + math.exp(-float(logit)))
            cand.rerank_score = round(prob, 4)
            cand.final_score = cand.rerank_score

        ranked = sorted(candidates, key=lambda c: c.final_score, reverse=True)[:top_k]
        return ranked, (time.perf_counter() - t0) * 1000.0


_reranker: CrossEncoderReranker | None = None


def get_reranker(settings: Settings | None = None) -> CrossEncoderReranker:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoderReranker(settings)
    return _reranker


def reset_reranker() -> None:
    global _reranker
    _reranker = None
