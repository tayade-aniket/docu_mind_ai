"""Unit tests for document extraction, preprocessing, and chunking."""

from pathlib import Path

import pymupdf
import pytest
from app.core.exceptions import DocumentValidationError, ScannedPDFError
from app.ingestion.extractors import ExtractedSection, extract_document, validate_file_extension
from app.preprocessing.chunker import DocumentChunker
from app.preprocessing.cleaner import clean_text
from docx import Document as DocxDocument


def test_validate_file_extension():
    assert validate_file_extension("spec.PDF") == "pdf"
    assert validate_file_extension("guide.markdown") == "md"
    with pytest.raises(DocumentValidationError):
        validate_file_extension("archive.zip")


def test_clean_text_repairs_ligatures_and_hyphenation():
    raw = "Ef\ufb01cient embed-\ndings   improve\r\n\r\n\r\nretrieval."
    cleaned = clean_text(raw)
    assert "Efficient" in cleaned
    assert "embeddings" in cleaned
    assert "\n\n\n" not in cleaned


def test_scanned_pdf_raises_explicit_error(tmp_path: Path):
    pdf_path = tmp_path / "scanned_empty.pdf"
    doc = pymupdf.open()
    doc.new_page(width=400, height=400)
    doc.save(str(pdf_path))
    doc.close()

    with pytest.raises(ScannedPDFError):
        extract_document(pdf_path, "scanned_empty.pdf", enable_ocr=False)


def test_docx_extraction_preserves_headings_and_tables(tmp_path: Path):
    docx_path = tmp_path / "sample.docx"
    doc = DocxDocument()
    doc.add_heading("Architecture Overview", level=1)
    doc.add_paragraph("DocuMind uses hybrid retrieval with RRF.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Target"
    table.cell(1, 0).text = "Recall@5"
    table.cell(1, 1).text = "0.85"
    doc.save(str(docx_path))

    extracted = extract_document(docx_path, "sample.docx")
    assert extracted.file_type == "docx"
    assert any(s.section_heading == "Architecture Overview" for s in extracted.sections)
    assert "Recall@5 | 0.85" in extracted.full_text


def test_chunker_recursive_and_deduplication():
    text = (
        "First paragraph explains HNSW index parameters m=16 and ef_construction=64.\n\n"
        "Second paragraph explains BM25 keyword retrieval for exact identifiers.\n\n"
        "Third paragraph explains cross-encoder reranking latency budgets on CPU."
    )
    sections = [ExtractedSection(text=text, page_number=2, section_heading="Indexing")]
    chunker = DocumentChunker(chunk_size=30, chunk_overlap=8, strategy="recursive")
    chunks = chunker.chunk_sections(sections, deduplicate=True)

    assert len(chunks) >= 2
    assert all(c.page_number == 2 for c in chunks)
    assert all(c.section_heading == "Indexing" for c in chunks)
    assert len({c.content_hash for c in chunks}) == len(chunks)
