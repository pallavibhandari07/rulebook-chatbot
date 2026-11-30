"""PDF loading and text extraction utilities using PyPDF."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import re
from typing import BinaryIO, Union

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFLoadError(Exception):
    """Raised when an uploaded PDF cannot be read or contains no extractable text."""


@dataclass(frozen=True)
class PageContent:
    """Represents extracted text from a single PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class DocumentData:
    """Represents all extracted text pages and metadata from a PDF file."""

    filename: str
    total_pages: int
    pages: list[PageContent]


def _clean_extracted_text(text: str) -> str:
    """Normalize line endings and excessive whitespace in extracted PDF text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse horizontal whitespace while keeping paragraph breaks intact.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _to_pdf_stream(
    file_source: Union[str, Path, bytes, BinaryIO],
    filename: str | None = None,
) -> tuple[io.BytesIO, str]:
    """Convert supported file inputs into a seekable BytesIO stream and filename."""
    resolved_name = filename

    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        resolved_name = resolved_name or path.name
        if not path.is_file():
            raise PDFLoadError(f"PDF file not found: {path}")
        raw_bytes = path.read_bytes()
    elif isinstance(file_source, bytes):
        raw_bytes = file_source
        resolved_name = resolved_name or "uploaded_document.pdf"
    elif hasattr(file_source, "read"):
        resolved_name = resolved_name or getattr(file_source, "name", "uploaded_document.pdf")
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        raw_bytes = file_source.read()
        if hasattr(file_source, "seek"):
            file_source.seek(0)
    else:
        raise PDFLoadError("Unsupported PDF input format.")

    if not raw_bytes:
        raise PDFLoadError("The uploaded PDF file is empty (0 bytes).")

    return io.BytesIO(raw_bytes), Path(resolved_name).name


def extract_text_from_pdf(
    file_source: Union[str, Path, bytes, BinaryIO],
    filename: str | None = None,
) -> DocumentData:
    """Extract clean, page-numbered text from a PDF file.

    Args:
        file_source: Path, raw bytes, or binary file-like object (e.g., Streamlit UploadedFile).
        filename: Optional display filename for source references.

    Returns:
        DocumentData containing total page count and non-empty PageContent items.

    Raises:
        PDFLoadError: If the file is not a valid PDF, is encrypted, or has no text.
    """
    pdf_stream, resolved_name = _to_pdf_stream(file_source, filename)

    try:
        reader = PdfReader(pdf_stream)
    except PdfReadError as exc:
        raise PDFLoadError(
            "Invalid or corrupted PDF file. Please upload a valid PDF document."
        ) from exc
    except Exception as exc:
        raise PDFLoadError(f"Could not open the PDF file: {exc}") from exc

    if reader.is_encrypted:
        try:
            # Attempt empty password in case the PDF only restricts editing, not viewing.
            decrypt_result = reader.decrypt("")
            if decrypt_result == 0:
                raise PDFLoadError(
                    "This PDF is password-protected. Please upload an unlocked PDF."
                )
        except PDFLoadError:
            raise
        except Exception as exc:
            raise PDFLoadError(
                "This PDF is encrypted and cannot be read. Please upload an unlocked PDF."
            ) from exc

    total_pages = len(reader.pages)
    if total_pages == 0:
        raise PDFLoadError("The uploaded PDF contains zero pages.")

    pages: list[PageContent] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception:
            raw_text = ""

        cleaned_text = _clean_extracted_text(raw_text)
        if cleaned_text:
            pages.append(PageContent(page_number=page_num, text=cleaned_text))

    if not pages:
        raise PDFLoadError(
            "No extractable text was found in this PDF. "
            "It may be empty or contain only scanned images."
        )

    return DocumentData(
        filename=resolved_name,
        total_pages=total_pages,
        pages=pages,
    )
