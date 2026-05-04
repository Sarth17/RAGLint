"""Report assembly and formatting tests."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np

from app.core.metrics import ChunkStats
from app.core.report import ReadinessReport, RetrievalSimResult, format_cli_report, run_scan_from_loaded
from app.core.scanner import LoadedDocument
from app.utils.config import RagLintSettings


def test_format_cli_report_contains_sections() -> None:
    report = ReadinessReport(
        chunk_quality=6.8,
        duplication_percent=21.0,
        structure=5.5,
        metadata=7.0,
        retrieval=7.2,
        chunk_stats=ChunkStats(
            count=10,
            avg_chars=400.0,
            var_chars=50.0,
            large_chunk_count=0,
            boundary_break_ratio=0.1,
        ),
        retrieval_detail=RetrievalSimResult(
            retrieval_quality_score=7.2,
            mean_top_similarity=0.5,
            hit_rate=0.8,
            num_queries=5,
        ),
        issues=["Example issue"],
        recommendations=["Example rec"],
    )
    text = format_cli_report(report)
    assert "AI Data Readiness Report" in text
    assert "Metadata:" in text
    assert "Example issue" in text


@patch("app.core.report.SentenceTransformer")
def test_run_scan_from_loaded_with_stub_model(mock_st: MagicMock) -> None:
    """Avoid downloading weights in CI: stub encode with fixed small vectors."""
    model = MagicMock()
    mock_st.return_value = model
    rng = np.random.default_rng(42)

    def _encode(texts: list, **kwargs: object) -> np.ndarray:
        n = len(texts)
        v = rng.standard_normal((n, 32)).astype(np.float32)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (v / norms).astype(np.float32)

    model.encode.side_effect = _encode

    docs = [
        LoadedDocument(
            "a.md",
            "# Hello\n\nThis is a test document with enough text to chunk.\n\n" * 4,
            ".md",
        ),
        LoadedDocument("b.txt", "Another file for metadata diversity.\n\n" * 3, ".txt"),
    ]
    settings = RagLintSettings()
    settings.chunking.fixed_size = 120
    settings.chunking.fixed_overlap = 20
    settings.retrieval.num_synthetic_queries = 3

    report = run_scan_from_loaded(docs, settings)
    assert 0.0 <= report.chunk_quality <= 10.0
    assert 0.0 <= report.duplication_percent <= 100.0
    assert 0.0 <= report.structure <= 10.0
    assert 0.0 <= report.metadata <= 10.0
    assert 0.0 <= report.retrieval <= 10.0
