"""Text chunking utilities that split extracted PDF pages with overlap."""

from __future__ import annotations

from dataclasses import dataclass
import re

from pdf_loader import DocumentData


@dataclass(frozen=True)
class TextChunk:
    """Represents a single overlapping text chunk with source metadata."""

    chunk_id: str
    text: str
    page_number: int
    chunk_index: int
    source: str


def _find_split_point(text: str, start: int, max_end: int) -> int:
    """Find a natural boundary (paragraph, newline, sentence, or word) near max_end."""
    window = text[start:max_end]
    min_offset = max(1, int(len(window) * 0.5))

    for separator in ("\n\n", "\n", ". ", "? ", "! ", "; ", " "):
        idx = window.rfind(separator, min_offset)
        if idx != -1:
            # Keep punctuation attached to the current chunk, excluding trailing space.
            advance = idx + len(separator.rstrip(" "))
            return start + advance

    return max_end


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a single block of text into overlapping segments."""
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    segments: list[str] = []
    text_length = len(text)
    start = 0

    while start < text_length:
        raw_end = min(start + chunk_size, text_length)
        split_end = raw_end if raw_end == text_length else _find_split_point(text, start, raw_end)

        segment = text[start:split_end].strip()
        if segment:
            segments.append(segment)

        if split_end >= text_length:
            break

        # Step backward by chunk_overlap while guaranteeing forward progress.
        next_start = max(split_end - chunk_overlap, start + 1)
        # Avoid starting the next chunk in the middle of a word when possible.
        if next_start < text_length and text[next_start - 1] not in (" ", "\n"):
            space_after = text.find(" ", next_start, split_end)
            if space_after != -1:
                next_start = space_after + 1

        start = next_start

    return segments


def split_pages_into_chunks(
    document: DocumentData,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Split all extracted PDF pages into overlapping chunks with page metadata.

    Args:
        document: Extracted DocumentData object from pdf_loader.
        chunk_size: Maximum character length of each chunk.
        chunk_overlap: Number of overlapping characters between adjacent chunks.

    Returns:
        Ordered list of TextChunk objects.

    Raises:
        ValueError: If chunk_size or chunk_overlap parameters are invalid.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")

    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", document.filename).strip("_") or "document"
    chunks: list[TextChunk] = []
    chunk_counter = 0

    for page in document.pages:
        page_segments = _split_text(page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for segment in page_segments:
            chunk_id = f"{safe_name}_p{page.page_number}_c{chunk_counter}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=segment,
                    page_number=page.page_number,
                    chunk_index=chunk_counter,
                    source=document.filename,
                )
            )
            chunk_counter += 1

    return chunks
