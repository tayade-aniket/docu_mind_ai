"""Document text and metadata extraction for PDF, DOCX, TXT, and Markdown.

Each extractor normalizes output into a list of ExtractedSection objects so the
downstream chunker does not care whether text came from a multi-page PDF or a
structured Markdown runbook.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument

from app.core.exceptions import DocumentValidationError, ScannedPDFError
from app.core.logging import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass
class ExtractedSection:
    text: str
    page_number: int | None = None
    section_heading: str | None = None


@dataclass
class ExtractedDocument:
    title: str
    file_type: str
    page_count: int
    sections: list[ExtractedSection] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n".join(s.text for s in self.sections if s.text.strip())


def validate_file_extension(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentValidationError(
            message=(
                f"Unsupported file type '{ext or 'none'}'. "
                f"Allowed types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            ),
            code="UNSUPPORTED_FILE_TYPE",
            details={"filename": filename, "extension": ext},
        )
    return ext.lstrip(".") if ext != ".markdown" else "md"


def extract_document(
    file_path: Path,
    filename: str,
    enable_ocr: bool = False,
    min_chars_per_pdf_page: int = 25,
) -> ExtractedDocument:
    """Dispatch extraction by file extension and return structured sections."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(file_path, filename, enable_ocr, min_chars_per_pdf_page)
    if ext == ".docx":
        return _extract_docx(file_path, filename)
    if ext in {".md", ".markdown"}:
        return _extract_markdown(file_path, filename)
    if ext == ".txt":
        return _extract_txt(file_path, filename)
    raise DocumentValidationError(f"Unsupported extension: {ext}", code="UNSUPPORTED_FILE_TYPE")


def _infer_pdf_heading(page_text: str) -> str | None:
    for line in page_text.splitlines():
        stripped = line.strip()
        if 4 <= len(stripped) <= 90 and (
            stripped.isupper() or re.match(r"^\d+(\.\d+)*\s+[A-Z]", stripped)
        ):
            return stripped
    return None


def _extract_pdf(
    file_path: Path,
    filename: str,
    enable_ocr: bool,
    min_chars_per_page: int,
) -> ExtractedDocument:
    try:
        doc = pymupdf.open(str(file_path))
    except Exception as exc:
        raise DocumentValidationError(
            f"Could not parse PDF '{filename}': {exc}", code="CORRUPT_PDF"
        ) from exc

    try:
        page_count = len(doc)
        if page_count == 0:
            raise DocumentValidationError(f"PDF '{filename}' has 0 pages", code="EMPTY_DOCUMENT")

        sections: list[ExtractedSection] = []
        total_chars = 0
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            total_chars += len(text.strip())
            if text.strip():
                sections.append(
                    ExtractedSection(
                        text=text,
                        page_number=idx,
                        section_heading=_infer_pdf_heading(text),
                    )
                )

        avg_chars = total_chars / max(page_count, 1)
        if avg_chars < min_chars_per_page:
            if enable_ocr:
                ocr_sections = _ocr_pdf_pages(doc, filename)
                if ocr_sections:
                    sections = ocr_sections
                else:
                    raise ScannedPDFError(filename=filename, page_count=page_count)
            else:
                raise ScannedPDFError(filename=filename, page_count=page_count)

        pdf_meta = doc.metadata or {}
        title = (pdf_meta.get("title") or "").strip() or Path(filename).stem
        return ExtractedDocument(
            title=title,
            file_type="pdf",
            page_count=page_count,
            sections=sections,
            metadata={
                "author": pdf_meta.get("author") or "",
                "creator": pdf_meta.get("creator") or "",
            },
        )
    finally:
        doc.close()


def _ocr_pdf_pages(doc: pymupdf.Document, filename: str) -> list[ExtractedSection]:
    """Optional OCR fallback using pytesseract when ENABLE_OCR=true."""
    try:
        import io

        import pytesseract
        from PIL import Image
    except ImportError:
        logger.warning("OCR requested for %s but pytesseract/Pillow not installed", filename)
        return []

    sections: list[ExtractedSection] = []
    for idx, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img)
        if text.strip():
            sections.append(ExtractedSection(text=text, page_number=idx, section_heading=None))
    return sections


def _extract_docx(file_path: Path, filename: str) -> ExtractedDocument:
    try:
        doc = DocxDocument(str(file_path))
    except Exception as exc:
        raise DocumentValidationError(
            f"Could not parse DOCX '{filename}': {exc}", code="CORRUPT_DOCX"
        ) from exc

    sections: list[ExtractedSection] = []
    current_heading: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        if buffer:
            sections.append(
                ExtractedSection(
                    text="\n".join(buffer),
                    page_number=1,
                    section_heading=current_heading,
                )
            )
            buffer = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading" in style_name or style_name == "title":
            flush()
            current_heading = text[:255]
        else:
            buffer.append(text)

    # Extract tables too — technical specs and SLAs often put key numbers in tables
    for table in doc.tables:
        rows_text: list[str] = []
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                rows_text.append(" | ".join(cells))
        if rows_text:
            buffer.append("\n".join(rows_text))

    flush()

    if not sections:
        raise DocumentValidationError(
            f"DOCX '{filename}' contains no extractable text", code="EMPTY_DOCUMENT"
        )

    core = doc.core_properties
    title = (core.title or "").strip() or Path(filename).stem
    return ExtractedDocument(
        title=title,
        file_type="docx",
        page_count=1,
        sections=sections,
        metadata={"author": core.author or ""},
    )


def _extract_markdown(file_path: Path, filename: str) -> ExtractedDocument:
    raw = _read_text_with_fallback(file_path, filename)
    if not raw.strip():
        raise DocumentValidationError(f"Markdown file '{filename}' is empty", code="EMPTY_DOCUMENT")

    sections: list[ExtractedSection] = []
    current_heading: str | None = None
    buffer: list[str] = []
    doc_title: str | None = None

    for line in raw.splitlines():
        match = HEADING_RE.match(line)
        if match:
            if buffer:
                sections.append(
                    ExtractedSection(
                        text="\n".join(buffer),
                        page_number=1,
                        section_heading=current_heading,
                    )
                )
                buffer = []
            heading_text = match.group(2).strip()[:255]
            if doc_title is None and len(match.group(1)) == 1:
                doc_title = heading_text
            current_heading = heading_text
            buffer.append(line)
        else:
            buffer.append(line)

    if buffer:
        sections.append(
            ExtractedSection(
                text="\n".join(buffer),
                page_number=1,
                section_heading=current_heading,
            )
        )

    return ExtractedDocument(
        title=doc_title or Path(filename).stem,
        file_type="md",
        page_count=1,
        sections=sections,
        metadata={},
    )


def _extract_txt(file_path: Path, filename: str) -> ExtractedDocument:
    raw = _read_text_with_fallback(file_path, filename)
    if not raw.strip():
        raise DocumentValidationError(f"Text file '{filename}' is empty", code="EMPTY_DOCUMENT")

    return ExtractedDocument(
        title=Path(filename).stem,
        file_type="txt",
        page_count=1,
        sections=[ExtractedSection(text=raw, page_number=1, section_heading=None)],
        metadata={},
    )


def _read_text_with_fallback(file_path: Path, filename: str) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return file_path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentValidationError(
        f"Unable to decode '{filename}' as UTF-8 or Latin-1 text", code="DECODE_ERROR"
    )
