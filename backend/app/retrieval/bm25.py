"""BM25 keyword retrieval tuned for technical documentation and exact terms."""

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-/]*")
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
        "what",
        "when",
        "where",
        "which",
        "who",
        "how",
        "why",
        "can",
        "could",
        "should",
        "would",
        "do",
        "does",
        "did",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while preserving compound technical identifiers and numbers.

    For example, 'bge-small-en-v1.5' emits both the full identifier and its
    sub-parts ('bge', 'small', 'en', 'v1.5') so exact matches and partial
    matches both contribute.
    """
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(text.lower()):
        tok = match.group(0).strip("._-/")
        if not tok or tok in STOPWORDS:
            continue
        tokens.append(tok)
        if "-" in tok or "_" in tok or "/" in tok:
            for part in re.split(r"[-_/]", tok):
                if part and part not in STOPWORDS and part != tok:
                    tokens.append(part)
    return tokens


@dataclass
class ChunkRecord:
    chunk_id: str
    document_id: str
    document_filename: str
    chunk_index: int
    content: str
    page_number: int | None
    section_heading: str | None
    embedding: list[float] | None = None
    content_hash: str = ""


@dataclass
class RankedCandidate:
    chunk: ChunkRecord
    bm25_score: float | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    final_score: float = 0.0


class BM25Retriever:
    """In-memory BM25Okapi scorer over a candidate chunk corpus."""

    def __init__(self, records: list[ChunkRecord]) -> None:
        self.records = records
        self._tokenized = [tokenize_for_bm25(r.content) for r in records]
        self._bm25 = BM25Okapi(self._tokenized) if self._tokenized else None

    def search(self, query: str, top_k: int = 20) -> list[RankedCandidate]:
        if not self.records or self._bm25 is None:
            return []

        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []

        scores = self._bm25.get_scores(q_tokens)
        scored_indices = sorted(
            (idx for idx, s in enumerate(scores) if s > 0.0),
            key=lambda i: float(scores[i]),
            reverse=True,
        )[:top_k]

        results: list[RankedCandidate] = []
        for rank, idx in enumerate(scored_indices, start=1):
            score = float(scores[idx])
            results.append(
                RankedCandidate(
                    chunk=self.records[idx],
                    bm25_score=score,
                    bm25_rank=rank,
                    final_score=score,
                )
            )
        return results
