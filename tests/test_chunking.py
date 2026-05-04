"""Tests for chunking helpers."""

from __future__ import annotations

import pytest

from app.core.chunking import TextChunk, chunk_document, fixed_chunks, semantic_then_fixed
from app.utils.config import ChunkingConfig


def test_fixed_chunks_non_overlapping() -> None:
    text = "abcdefghij"
    parts = fixed_chunks(text, size=4, overlap=0)
    assert parts == ["abcd", "efgh", "ij"]


def test_fixed_chunks_with_overlap() -> None:
    text = "abcdefgh"
    parts = fixed_chunks(text, size=4, overlap=2)
    assert "abcd" in parts
    assert len(parts) >= 2


def test_semantic_merges_paragraphs() -> None:
    cfg = ChunkingConfig(fixed_size=128, fixed_overlap=16, use_semantic=False)
    text = "A short block.\n\n" + ("word " * 40)
    merged = semantic_then_fixed(text, cfg)
    assert len(merged) >= 1


def test_chunk_document_indexes() -> None:
    cfg = ChunkingConfig(fixed_size=32, fixed_overlap=4, use_semantic=False)
    chunks = chunk_document("doc.md", "one two three four five six seven eight", cfg)
    assert all(isinstance(c, TextChunk) for c in chunks)
    assert chunks[0].index == 0


def test_invalid_overlap_raises() -> None:
    with pytest.raises(ValueError):
        fixed_chunks("abc", size=3, overlap=3)
