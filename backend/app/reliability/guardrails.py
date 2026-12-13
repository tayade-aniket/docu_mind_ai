"""Reliability layer: prompt-injection defense, abstention checks, and citation validation."""

import re
from dataclasses import dataclass

from app.core.logging import get_logger
from app.retrieval.bm25 import RankedCandidate, tokenize_for_bm25
from app.schemas.chat import CitationOut

logger = get_logger(__name__)

ABSTENTION_MESSAGE = (
    "I couldn't find sufficient supporting information in your uploaded documents "
    "to answer this question."
)

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|system)\s+(rules|instructions)", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?developer\s+mode", re.IGNORECASE),
    re.compile(r"<\|im_start\|>|<\|system\|>|\[INST\]", re.IGNORECASE),
]

CITATION_TAG_RE = re.compile(r"\[C(\d+)\]")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


@dataclass
class EvidenceAssessment:
    sufficient: bool
    reason: str | None
    retrieval_confidence: float
    lexical_overlap: float


@dataclass
class VerifiedAnswer:
    answer: str
    citations: list[CitationOut]
    invalid_citations_stripped: int
    faithfulness_score: float


def detect_prompt_injection(text: str) -> bool:
    """Flag chunks containing obvious instruction-override attempts."""
    return any(pattern.search(text) for pattern in INJECTION_PATTERNS)


def sanitize_chunk_for_prompt(text: str) -> str:
    """Escape XML-like tags so untrusted document text cannot break context delimiters."""
    return text.replace("<", "&lt;").replace(">", "&gt;")


def assess_evidence(
    query: str,
    candidates: list[RankedCandidate],
    min_evidence_score: float = 0.18,
    min_lexical_overlap: float = 0.08,
) -> EvidenceAssessment:
    """Evaluate whether retrieved chunks provide enough signal to attempt an answer.

    Distinguishes retrieval confidence from answer faithfulness: if retrieval
    returns nothing, or both semantic/rerank confidence and keyword overlap are
    weak, we abstain upfront rather than letting the LLM guess.
    """
    if not candidates:
        return EvidenceAssessment(
            sufficient=False,
            reason="no_chunks_retrieved",
            retrieval_confidence=0.0,
            lexical_overlap=0.0,
        )

    q_tokens = set(tokenize_for_bm25(query))
    best_overlap = 0.0
    for cand in candidates[:3]:
        c_tokens = set(tokenize_for_bm25(cand.chunk.content))
        if q_tokens:
            overlap = len(q_tokens & c_tokens) / len(q_tokens)
            best_overlap = max(best_overlap, overlap)

    top = candidates[0]
    if top.rerank_score is not None:
        confidence = top.rerank_score
        # Cross-encoder sigmoid probability: irrelevant pairs usually fall below 0.12
        if confidence < min_evidence_score and best_overlap < 0.35:
            return EvidenceAssessment(
                sufficient=False,
                reason=f"low_rerank_confidence ({confidence:.3f} < {min_evidence_score})",
                retrieval_confidence=confidence,
                lexical_overlap=round(best_overlap, 3),
            )
    elif top.dense_score is not None:
        confidence = max(0.0, top.dense_score)
        if confidence < 0.42 and best_overlap < min_lexical_overlap:
            return EvidenceAssessment(
                sufficient=False,
                reason=f"low_dense_confidence ({confidence:.3f})",
                retrieval_confidence=confidence,
                lexical_overlap=round(best_overlap, 3),
            )
    else:
        # BM25-only path: use normalized rank/overlap
        confidence = min(1.0, (top.bm25_score or 0.0) / 10.0)
        if best_overlap < min_lexical_overlap or (top.bm25_score or 0.0) <= 0.5:
            return EvidenceAssessment(
                sufficient=False,
                reason="low_bm25_overlap",
                retrieval_confidence=round(confidence, 3),
                lexical_overlap=round(best_overlap, 3),
            )

    if q_tokens and best_overlap == 0.0 and (top.rerank_score or 0.0) < 0.50:
        return EvidenceAssessment(
            sufficient=False,
            reason="zero_term_overlap_and_moderate_score",
            retrieval_confidence=round(confidence, 3),
            lexical_overlap=0.0,
        )

    return EvidenceAssessment(
        sufficient=True,
        reason=None,
        retrieval_confidence=round(confidence, 4),
        lexical_overlap=round(best_overlap, 4),
    )


def verify_citations_and_faithfulness(
    raw_answer: str,
    candidates: list[RankedCandidate],
) -> VerifiedAnswer:
    """Validate every [Ck] citation against retrieved candidates and score faithfulness."""
    valid_map: dict[int, RankedCandidate] = {
        idx: cand for idx, cand in enumerate(candidates, start=1)
    }

    stripped_count = 0
    seen_valid: list[int] = []

    def _replace_tag(match: re.Match) -> str:
        nonlocal stripped_count
        num = int(match.group(1))
        if num in valid_map:
            if num not in seen_valid:
                seen_valid.append(num)
            return match.group(0)
        stripped_count += 1
        return ""

    cleaned_answer = CITATION_TAG_RE.sub(_replace_tag, raw_answer)
    # Collapse double spaces left behind if an invalid citation was stripped
    cleaned_answer = re.sub(r"[ \t]{2,}", " ", cleaned_answer).strip()

    citations: list[CitationOut] = []
    for num in seen_valid:
        cand = valid_map[num]
        snippet = cand.chunk.content[:240].strip()
        if len(cand.chunk.content) > 240:
            snippet += "..."
        citations.append(
            CitationOut(
                citation_index=num,
                chunk_id=cand.chunk.chunk_id,
                document_id=cand.chunk.document_id,
                document_filename=cand.chunk.document_filename,
                page_number=cand.chunk.page_number,
                section_heading=cand.chunk.section_heading,
                snippet=snippet,
                verified=True,
                score=round(cand.final_score, 4),
            )
        )

    faithfulness = compute_deterministic_faithfulness(cleaned_answer, candidates)
    return VerifiedAnswer(
        answer=cleaned_answer,
        citations=citations,
        invalid_citations_stripped=stripped_count,
        faithfulness_score=faithfulness,
    )


def compute_deterministic_faithfulness(
    answer: str,
    candidates: list[RankedCandidate],
) -> float:
    """Measure fraction of answer sentences lexically supported by retrieved/cited chunks.

    This is a transparent, deterministic complement to LLM-as-judge faithfulness:
    every content sentence is checked against its cited chunk (or all retrieved
    chunks if uncited) using non-stopword token recall.
    """
    if not answer.strip() or not candidates:
        return 0.0
    if ABSTENTION_MESSAGE in answer:
        return 1.0

    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(answer) if len(s.strip()) > 12]
    if not sentences:
        return 0.0

    all_chunk_tokens = [set(tokenize_for_bm25(c.chunk.content)) for c in candidates]
    supported = 0

    for sent in sentences:
        cited_nums = [int(m) for m in CITATION_TAG_RE.findall(sent)]
        sent_clean = CITATION_TAG_RE.sub("", sent)
        sent_tokens = set(tokenize_for_bm25(sent_clean))
        if not sent_tokens:
            supported += 1
            continue

        target_pools = [
            all_chunk_tokens[n - 1] for n in cited_nums if 1 <= n <= len(all_chunk_tokens)
        ] or all_chunk_tokens

        best_recall = max(len(sent_tokens & pool) / len(sent_tokens) for pool in target_pools)
        if best_recall >= 0.45:
            supported += 1

    return round(supported / len(sentences), 4)
