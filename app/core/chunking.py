"""Document chunking for analysis."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from app.utils.config import ChunkingConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TextChunk:
    """A chunk of text with provenance."""

    source_path: str
    index: int
    text: str


def fixed_chunks(text: str, size: int, overlap: int) -> list[str]:
    """
    Split text into fixed-size windows with overlap.

    Args:
        text: Full document text.
        size: Window size in characters.
        overlap: Characters shared between consecutive windows.

    Returns:
        Non-empty chunk strings.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be in [0, size)")

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = end - overlap
    return chunks


def _paragraph_blocks(text: str) -> list[str]:
    """Split on blank lines into coarse semantic units."""
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def semantic_then_fixed(text: str, cfg: ChunkingConfig) -> list[str]:
    """
    Merge paragraphs until near fixed_size, then apply fixed splitting if needed.

    Args:
        text: Document text.
        cfg: Chunking configuration.

    Returns:
        List of chunk strings.
    """
    blocks = _paragraph_blocks(text)
    if not blocks:
        return fixed_chunks(text, cfg.fixed_size, cfg.fixed_overlap)

    merged: list[str] = []
    buf = ""
    for block in blocks:
        if not buf:
            buf = block
            continue
        if len(buf) + 2 + len(block) <= cfg.fixed_size:
            buf = f"{buf}\n\n{block}"
        else:
            merged.extend(fixed_chunks(buf, cfg.fixed_size, cfg.fixed_overlap))
            buf = block
    if buf:
        merged.extend(fixed_chunks(buf, cfg.fixed_size, cfg.fixed_overlap))
    return merged


def chunk_document(source_path: str, text: str, cfg: ChunkingConfig) -> list[TextChunk]:
    """
    Chunk a single document according to configuration.

    Args:
        source_path: Relative path for metadata.
        text: Normalized document body.
        cfg: Chunking configuration.

    Returns:
        Ordered TextChunk list for this document.
    """
    if cfg.use_semantic:
        pieces = semantic_then_fixed(text, cfg)
        logger.debug("Semantic+fixed chunking produced %s pieces for %s", len(pieces), source_path)
    else:
        pieces = fixed_chunks(text, cfg.fixed_size, cfg.fixed_overlap)
        logger.debug("Fixed chunking produced %s pieces for %s", len(pieces), source_path)

    return [
        TextChunk(source_path=source_path, index=i, text=piece)
        for i, piece in enumerate(pieces)
    ]


def chunk_all(
    documents: list[tuple[str, str]],
    cfg: ChunkingConfig,
) -> list[TextChunk]:
    """
    Chunk many documents.

    Args:
        documents: Pairs of (relative_path, text).
        cfg: Chunking configuration.

    Returns:
        Flat list of all chunks across documents.
    """
    out: list[TextChunk] = []
    for path, text in documents:
        out.extend(chunk_document(path, text, cfg))
    logger.info("Total chunks: %s", len(out))
    return out
