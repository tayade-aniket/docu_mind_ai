"""Text normalization and cleanup before chunking.

PDF extractors frequently leave behind broken hyphenations across line wraps,
typographic ligatures, and uneven whitespace that hurt both BM25 tokenization
and dense embeddings.
"""

import re
import unicodedata

LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u00a0": " ",
}

# Matches hyphenated word splits across line breaks like "embed-\ndings"
HYPHEN_NEWLINE_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
# Join mid-sentence PDF line wraps (preserve headings, bullet lists, and blank-line paragraphs)
SOFT_WRAP_RE = re.compile(r"(?<![.!?:;\n])\n(?!\n|#{1,6}\s|[-*]\s|\d+\.\s)")
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", text)
    for bad, good in LIGATURES.items():
        normalized = normalized.replace(bad, good)

    # Repair line-wrapped hyphenations while keeping true hyphenated terms intact
    normalized = HYPHEN_NEWLINE_RE.sub(r"\1\2", normalized)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    lines = [MULTI_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    joined = MULTI_NEWLINE_RE.sub("\n\n", joined)
    joined = SOFT_WRAP_RE.sub(" ", joined)
    joined = MULTI_SPACE_RE.sub(" ", joined)
    return joined.strip()
