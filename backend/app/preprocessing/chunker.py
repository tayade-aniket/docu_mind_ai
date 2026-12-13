"""Configurable document-aware chunking with overlap and deduplication.

Why token-based chunking?
Sentence Transformers models like BAAI/bge-small-en-v1.5 have a 512-token window.
Counting tokens with tiktoken (cl100k_base as a practical proxy) prevents chunks
from silently truncating mid-sentence during embedding while keeping chunk sizes
comparable across ablations (200 / 400 / 800 tokens).
"""

import hashlib
from dataclasses import dataclass, field
from typing import Literal

import tiktoken

from app.ingestion.extractors import ExtractedSection
from app.preprocessing.cleaner import clean_text

_ENCODER = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_ENCODER.encode(text, disallowed_special=()))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class TextChunk:
    chunk_index: int
    content: str
    content_hash: str
    page_number: int | None
    section_heading: str | None
    token_count: int
    char_count: int
    start_char: int
    end_char: int
    metadata: dict = field(default_factory=dict)


class DocumentChunker:
    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 60,
        strategy: Literal["recursive", "fixed"] = "recursive",
        min_chunk_chars: int = 25,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
        self.min_chunk_chars = min_chunk_chars

    def chunk_sections(
        self,
        sections: list[ExtractedSection],
        deduplicate: bool = True,
    ) -> list[TextChunk]:
        chunks: list[TextChunk] = []
        seen_hashes: set[str] = set()
        global_offset = 0

        for section in sections:
            cleaned = clean_text(section.text)
            if not cleaned:
                continue

            if self.strategy == "fixed":
                raw_pieces = self._fixed_split(cleaned)
            else:
                raw_pieces = self._recursive_split(cleaned)

            for piece in raw_pieces:
                piece = piece.strip()
                if len(piece) < self.min_chunk_chars:
                    continue

                content_hash = sha256_text(piece)
                if deduplicate and content_hash in seen_hashes:
                    continue
                seen_hashes.add(content_hash)

                tok_count = count_tokens(piece)
                start_char = global_offset
                end_char = start_char + len(piece)
                global_offset = end_char + 1

                chunks.append(
                    TextChunk(
                        chunk_index=len(chunks),
                        content=piece,
                        content_hash=content_hash,
                        page_number=section.page_number,
                        section_heading=section.section_heading,
                        token_count=tok_count,
                        char_count=len(piece),
                        start_char=start_char,
                        end_char=end_char,
                    )
                )

        return chunks

    def _fixed_split(self, text: str) -> list[str]:
        tokens = _ENCODER.encode(text, disallowed_special=())
        if len(tokens) <= self.chunk_size:
            return [text]

        step = max(1, self.chunk_size - self.chunk_overlap)
        pieces: list[str] = []
        for start in range(0, len(tokens), step):
            window = tokens[start : start + self.chunk_size]
            pieces.append(_ENCODER.decode(window))
            if start + self.chunk_size >= len(tokens):
                break
        return pieces

    def _recursive_split(self, text: str) -> list[str]:
        """Split along natural boundaries (\n\n -> \n -> '. ' -> words) then pack with overlap."""
        units = self._split_units(text, separators=["\n\n", "\n", ". ", " "])
        return self._pack_units_with_overlap(units)

    def _split_units(self, text: str, separators: list[str]) -> list[str]:
        if count_tokens(text) <= self.chunk_size or not separators:
            # Fallback to token slicing if a single unbroken string exceeds chunk_size
            if count_tokens(text) > self.chunk_size:
                return self._fixed_split(text)
            return [text]

        sep = separators[0]
        parts = text.split(sep)
        result: list[str] = []
        for idx, part in enumerate(parts):
            piece = part if idx == len(parts) - 1 else (part + sep if sep != "\n\n" else part)
            if not piece.strip():
                continue
            if count_tokens(piece) > self.chunk_size:
                result.extend(self._split_units(piece, separators[1:]))
            else:
                result.append(piece.strip())
        return result

    def _pack_units_with_overlap(self, units: list[str]) -> list[str]:
        if not units:
            return []

        packed: list[str] = []
        current_units: list[str] = []
        current_tokens = 0

        for unit in units:
            unit_tokens = count_tokens(unit)
            if current_units and current_tokens + unit_tokens > self.chunk_size:
                packed.append("\n".join(current_units))

                # Keep trailing units up to chunk_overlap tokens so boundary facts aren't lost
                overlap_units: list[str] = []
                overlap_tokens = 0
                for prev in reversed(current_units):
                    prev_tok = count_tokens(prev)
                    if overlap_tokens + prev_tok > self.chunk_overlap:
                        break
                    overlap_units.insert(0, prev)
                    overlap_tokens += prev_tok

                current_units = overlap_units + [unit]
                current_tokens = overlap_tokens + unit_tokens
            else:
                current_units.append(unit)
                current_tokens += unit_tokens

        if current_units:
            packed.append("\n".join(current_units))

        return packed
