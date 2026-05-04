"""Tests for metric calculations."""

from __future__ import annotations

import numpy as np

from app.core.chunking import TextChunk
from app.core.metrics import (
    analyze_chunks,
    chunk_quality_score,
    duplication_percentage,
    metadata_quality_score,
    structure_analysis,
    structure_score,
)
from app.core.scanner import LoadedDocument
from app.utils.config import ChunkingConfig, DuplicationConfig, RagLintSettings


def test_duplication_high_for_near_identical_rows() -> None:
    e = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pct = duplication_percentage(e, DuplicationConfig(similarity_threshold=0.99))
    assert pct > 30.0


def test_duplication_zero_single_vector() -> None:
    e = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    pct = duplication_percentage(e, DuplicationConfig(similarity_threshold=0.9))
    assert pct == 0.0


def test_chunk_quality_penalizes_large_chunks() -> None:
    cfg = RagLintSettings()
    big = "x" * (cfg.chunking.large_chunk_chars + 10)
    chunks = [
        TextChunk("a.md", 0, big),
        TextChunk("a.md", 1, "small."),
    ]
    stats = analyze_chunks(chunks, cfg.chunking)
    score = chunk_quality_score(stats, cfg)
    assert score < cfg.scoring.chunk_quality_max


def test_structure_score_with_headings() -> None:
    cfg = RagLintSettings()
    text = "# Title\n\nPara one.\n\nPara two.\n\n"
    m = structure_analysis({"x.md": text}, cfg.structure)
    s = structure_score(m, cfg)
    assert s > 3.0


def test_metadata_quality_multiple_sources() -> None:
    docs = [
        LoadedDocument("a.md", "hello", ".md"),
        LoadedDocument("b.txt", "world", ".txt"),
    ]
    chunks = [
        TextChunk("a.md", 0, "hello"),
        TextChunk("b.txt", 0, "world"),
    ]
    mq = metadata_quality_score(docs, chunks)
    assert mq >= 6.0
