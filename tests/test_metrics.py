"""Tests for metric calculations."""

from __future__ import annotations

import numpy as np

from app.core.chunking import TextChunk
from app.core.metrics import (
    analyze_chunks,
    chunk_quality_score,
    corpus_duplication_percent,
    duplication_percentage,
    lexical_line_redundancy_percent,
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


def test_lexical_line_redundancy_detects_repeated_lines() -> None:
    body = (
        "Unique introduction line for the document here.\n"
        "Duplication probe: RAGLint sample notes (plain text).\n"
        "Duplication probe: RAGLint sample notes (plain text).\n"
        "Duplication probe: RAGLint sample notes (plain text).\n"
    )
    docs = [LoadedDocument("notes.txt", body, ".txt")]
    pct = lexical_line_redundancy_percent(docs, min_line_len=24)
    assert pct > 25.0


def test_corpus_duplication_combines_signals() -> None:
    line = "This is a long repeated line used for duplication testing purposes.\n"
    docs = [LoadedDocument("a.txt", line * 4, ".txt")]
    emb = np.eye(4, dtype=np.float64)
    cfg = DuplicationConfig(similarity_threshold=0.99, include_lexical_lines=True)
    combined, emb_pct, lex_pct = corpus_duplication_percent(emb, docs, cfg)
    assert lex_pct > 50.0
    assert combined == max(emb_pct, lex_pct)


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
