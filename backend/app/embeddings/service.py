"""Embedding generation service with batching, normalization, and retry fallback.

Using L2-normalized vectors lets us compute cosine similarity via a fast dot
product (and matches pgvector's vector_cosine_ops HNSW behavior).
"""

import hashlib
import time

import numpy as np

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._models: dict[str, object] = {}

    def is_loaded(self, model_name: str | None = None) -> bool:
        target = model_name or self.settings.embedding_model
        return self.settings.embedding_provider == "mock" or target in self._models

    def _get_model(self, model_name: str):
        if model_name not in self._models:
            from sentence_transformers import SentenceTransformer

            t0 = time.perf_counter()
            logger.info("Loading embedding model: %s", model_name)
            self._models[model_name] = SentenceTransformer(model_name)
            logger.info("Loaded embedding model %s in %.2fs", model_name, time.perf_counter() - t0)
        return self._models[model_name]

    def embed_texts(
        self,
        texts: list[str],
        model_name: str | None = None,
        batch_size: int | None = None,
    ) -> tuple[list[list[float]], float]:
        """Embed a list of strings in batches, returning (vectors, elapsed_ms)."""
        if not texts:
            return [], 0.0

        target_model = model_name or self.settings.embedding_model
        bs = batch_size or self.settings.embedding_batch_size
        t0 = time.perf_counter()

        if self.settings.embedding_provider == "mock":
            vectors = [self._mock_embed(t, self.settings.embedding_dim) for t in texts]
            return vectors, (time.perf_counter() - t0) * 1000.0

        model = self._get_model(target_model)
        all_vectors: list[list[float]] = []

        for start in range(0, len(texts), bs):
            batch = texts[start : start + bs]
            try:
                arr = model.encode(
                    batch,
                    batch_size=bs,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                all_vectors.extend(arr.astype(np.float32).tolist())
            except Exception as exc:
                # If a batch fails (for example, one abnormally long/weird chunk),
                # fall back to encoding item-by-item so we isolate the bad input
                # rather than losing the whole document.
                logger.warning("Batch embedding failed (%s); retrying item-by-item", exc)
                for item in batch:
                    arr = model.encode(
                        [item],
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )
                    all_vectors.append(arr[0].astype(np.float32).tolist())

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return all_vectors, elapsed_ms

    def embed_query(self, query: str, model_name: str | None = None) -> tuple[list[float], float]:
        target_model = model_name or self.settings.embedding_model
        # BGE v1.5 models benefit from the short retrieval instruction prefix on queries
        formatted = (
            f"Represent this sentence for searching relevant passages: {query}"
            if "bge-" in target_model.lower()
            else query
        )
        vecs, elapsed_ms = self.embed_texts([formatted], model_name=target_model, batch_size=1)
        return vecs[0], elapsed_ms

    @staticmethod
    def _mock_embed(text: str, dim: int) -> list[float]:
        """Deterministic bag-of-trigrams projection for fast unit tests without HF weights."""
        vec = np.zeros(dim, dtype=np.float32)
        lower = text.lower()
        tokens = lower.split()
        features = tokens + [lower[i : i + 3] for i in range(max(0, len(lower) - 2))]
        for feat in features:
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec.tolist()


_embedding_service: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service


def reset_embedding_service() -> None:
    global _embedding_service
    _embedding_service = None
