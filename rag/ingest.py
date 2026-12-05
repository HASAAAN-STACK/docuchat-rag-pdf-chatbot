"""PDF ingestion: extract text page by page, split into overlapping chunks,
embed them and store them in a persistent Chroma collection."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    page: int


def read_pdf(path: str | Path) -> list[tuple[int, str]]:
    """Return (page_number, text) pairs. Page numbers start at 1."""
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, " ".join(text.split())))
    return pages


def split_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Split text into chunks of about `chunk_size` characters.

    Chunks break on sentence or word boundaries where possible and overlap by
    `overlap` characters so an answer that spans a boundary is not lost.
    """
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be larger than overlap")
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window = text[start:end]
            cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
            if cut < chunk_size * 0.5:
                cut = window.rfind(" ")
            if cut > 0:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_pdf(path: str | Path, chunk_size: int = 900, overlap: int = 150) -> list[Chunk]:
    path = Path(path)
    out: list[Chunk] = []
    for page_no, text in read_pdf(path):
        for j, piece in enumerate(split_text(text, chunk_size, overlap)):
            digest = hashlib.sha1(f"{path.name}:{page_no}:{j}:{piece}".encode()).hexdigest()[:16]
            out.append(Chunk(id=digest, text=piece, source=path.name, page=page_no))
    return out


def batched(items: list, size: int) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def index_chunks(collection, embedder, chunks: list[Chunk], batch_size: int = 64) -> int:
    """Embed chunks and upsert them into a Chroma collection. Returns count."""
    total = 0
    for batch in batched(chunks, batch_size):
        vectors = embedder.embed([c.text for c in batch])
        collection.upsert(
            ids=[c.id for c in batch],
            documents=[c.text for c in batch],
            embeddings=vectors,
            metadatas=[{"source": c.source, "page": c.page} for c in batch],
        )
        total += len(batch)
    return total
