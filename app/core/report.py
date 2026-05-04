"""Assemble and format the AI Data Readiness Report."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.chunking import TextChunk, chunk_all
from app.core.metrics import (
    ChunkStats,
    analyze_chunks,
    chunk_quality_score,
    corpus_duplication_percent,
    metadata_quality_score,
    structure_analysis,
    structure_score,
)
from app.core.retrieval import RetrievalSimResult, simulate_retrieval
from app.core.scanner import LoadedDocument, scan_directory
from app.utils.config import RagLintSettings

logger = logging.getLogger(__name__)


@dataclass
class ReadinessReport:
    """Structured output of a full scan."""

    chunk_quality: float
    duplication_percent: float
    structure: float
    metadata: float
    retrieval: float
    chunk_stats: ChunkStats
    retrieval_detail: RetrievalSimResult
    duplication_embedding_percent: float = 0.0
    duplication_lexical_percent: float = 0.0
    issues: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize for JSON output."""
        return {
            "chunk_quality": self.chunk_quality,
            "duplication_percent": self.duplication_percent,
            "duplication_embedding_percent": self.duplication_embedding_percent,
            "duplication_lexical_percent": self.duplication_lexical_percent,
            "structure": self.structure,
            "metadata": self.metadata,
            "retrieval": self.retrieval,
            "chunk_stats": asdict(self.chunk_stats),
            "retrieval_detail": asdict(self.retrieval_detail),
            "issues": self.issues,
            "recommendations": self.recommendations,
        }


def _derive_issues_and_recs(
    report: ReadinessReport,
    settings: RagLintSettings,
    structure_metrics: dict[str, float] | None = None,
) -> None:
    """Populate issues and recommendations from thresholds and scores."""
    cfg = settings
    issues: list[str] = []
    recs: list[str] = []

    if report.chunk_stats.large_chunk_count > 0:
        est_tok = cfg.chunking.large_chunk_chars // 4
        issues.append(
            f"Large chunks detected (>={cfg.chunking.large_chunk_chars} chars, ~{est_tok}+ tokens)"
        )
        recs.append("Reduce target chunk size or enable semantic paragraph-aware chunking")

    if report.chunk_stats.boundary_break_ratio > 0.35:
        issues.append("Many chunks end mid-sentence (weak semantic boundaries)")
        recs.append("Prefer sentence-aware or paragraph-aware splitting")

    if report.duplication_percent > 12.0:
        if report.duplication_lexical_percent >= report.duplication_embedding_percent:
            issues.append("High repeated-line redundancy across the corpus")
            recs.append(
                "Remove duplicated boilerplate lines or deduplicate templates before chunking"
            )
        else:
            issues.append("High near-duplicate chunk pairs (embedding similarity)")
            recs.append("Deduplicate overlapping sources or tighten chunk boundaries")

    if report.structure < cfg.scoring.structure_max * 0.55:
        sm = structure_metrics or {}
        heading_ratio = float(sm.get("heading_ratio", 0.0))
        long_pen = float(sm.get("long_run_penalty", 0.0))
        strong_headings = heading_ratio >= max(
            0.08,
            cfg.structure.min_heading_ratio_for_bonus * 3.0,
        )
        if strong_headings:
            issues.append(
                "Headings look reasonable on average, but long plain-text runs and/or "
                "uneven paragraph sizes still reduce the structure score"
            )
            if long_pen >= 0.25:
                recs.append(
                    "Split very long paragraphs with blank lines (and optional subheadings) in dense text files"
                )
            recs.append(
                "Keep section sizes more uniform so chunking does not mix tiny headers with huge bodies in one window"
            )
        else:
            issues.append("Weak document structure (headings / paragraphs)")
            recs.append("Add markdown headings and break up long unbroken text blocks")

    if report.retrieval < cfg.scoring.retrieval_max * 0.55:
        issues.append("Synthetic retrieval checks show weak grounding")
        recs.append("Improve chunk specificity and ensure content aligns with likely queries")

    if report.metadata < 5.0:
        issues.append("Limited metadata / source diversity for operational RAG")
        recs.append("Split monolithic dumps into files and enrich chunk metadata (title, section)")

    if report.chunk_quality < cfg.scoring.chunk_quality_max * 0.6:
        recs.append("Revisit chunk size, overlap, and boundary heuristics")

    seen: set[str] = set()
    uniq_recs: list[str] = []
    for r in recs:
        if r not in seen:
            seen.add(r)
            uniq_recs.append(r)

    report.issues = issues
    report.recommendations = uniq_recs


def format_cli_report(report: ReadinessReport) -> str:
    """
    Render a human-readable report for terminal output.

    Args:
        report: Completed ReadinessReport.

    Returns:
        Multi-line string with separators.
    """
    lines = [
        "----------------------------------",
        "AI Data Readiness Report",
        "",
        f"Chunk Quality: {report.chunk_quality:.1f} / 10",
        f"Duplication:   {report.duplication_percent:.0f}%"
        + (
            f"  (chunks {report.duplication_embedding_percent:.0f}%, lines {report.duplication_lexical_percent:.0f}%)"
            if (
                report.duplication_embedding_percent > 1.0
                or report.duplication_lexical_percent > 1.0
            )
            else ""
        ),
        f"Structure:     {report.structure:.1f} / 10",
        f"Metadata:      {report.metadata:.1f} / 10",
        f"Retrieval:     {report.retrieval:.1f} / 10",
        "",
        "Issues:",
    ]
    if report.issues:
        for i in report.issues:
            lines.append(f"- {i}")
    else:
        lines.append("- None flagged beyond minor tuning")

    lines.extend(["", "Recommendations:"])
    if report.recommendations:
        for r in report.recommendations:
            lines.append(f"- {r}")
    else:
        lines.append("- Dataset looks reasonably well prepared for baseline RAG")

    lines.append("----------------------------------")
    return "\n".join(lines)


def format_json_report(report: ReadinessReport) -> str:
    """JSON string with indentation for CLI/API consumers."""
    return json.dumps(report.to_dict(), indent=2)


def _analyze_loaded(
    docs: list[LoadedDocument],
    settings: RagLintSettings,
) -> ReadinessReport:
    """Core pipeline given in-memory documents."""
    doc_tuples = [(d.path, d.text) for d in docs]
    full_text_map = {d.path: d.text for d in docs}

    chunks = chunk_all(doc_tuples, settings.chunking)
    if not chunks:
        raise ValueError("Chunking produced no segments")

    cstats = analyze_chunks(chunks, settings.chunking)
    cq = chunk_quality_score(cstats, settings)

    struct_m = structure_analysis(full_text_map, settings.structure)
    sq = structure_score(struct_m, settings)

    texts = [c.text for c in chunks]
    logger.info("Embedding %s chunks for duplication and retrieval", len(texts))
    model = SentenceTransformer(settings.retrieval.embedding_model)
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    dup_pct, dup_emb, dup_lex = corpus_duplication_percent(
        embeddings,
        docs,
        settings.duplication,
    )
    meta_q = metadata_quality_score(docs, chunks)
    rsim = simulate_retrieval(
        chunks,
        embeddings,
        settings.retrieval,
        settings.scoring.retrieval_max,
        model=model,
    )

    report = ReadinessReport(
        chunk_quality=cq,
        duplication_percent=dup_pct,
        structure=sq,
        metadata=meta_q,
        retrieval=rsim.retrieval_quality_score,
        chunk_stats=cstats,
        retrieval_detail=rsim,
        duplication_embedding_percent=dup_emb,
        duplication_lexical_percent=dup_lex,
    )
    _derive_issues_and_recs(report, settings, struct_m)
    logger.info("Scan complete")
    return report


def run_scan(path: Path, settings: RagLintSettings) -> ReadinessReport:
    """
    Execute full pipeline: ingest, chunk, score, retrieve, summarize.

    Args:
        path: Directory to scan.
        settings: Validated configuration.

    Returns:
        ReadinessReport suitable for CLI or API responses.

    Raises:
        ValueError: If no documents or chunks could be produced.
    """
    path = path.resolve()
    logger.info("Starting scan of %s", path)

    docs = scan_directory(path)
    if not docs:
        raise ValueError(f"No supported documents found under {path}")

    return _analyze_loaded(docs, settings)


def run_scan_from_loaded(
    docs: list[LoadedDocument],
    settings: RagLintSettings,
) -> ReadinessReport:
    """
    Run analysis on already-loaded documents (for tests).

    Args:
        docs: Loaded documents with paths and text.
        settings: Configuration.

    Returns:
        ReadinessReport.
    """
    if not docs:
        raise ValueError("No documents")
    return _analyze_loaded(docs, settings)
