"""Scores and statistics for chunk, duplication, and structure quality."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass

import numpy as np

from app.core.chunking import TextChunk
from app.core.scanner import LoadedDocument
from app.utils.config import ChunkingConfig, DuplicationConfig, RagLintSettings, StructureConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChunkStats:
    """Numeric summary of chunking."""

    count: int
    avg_chars: float
    var_chars: float
    large_chunk_count: int
    boundary_break_ratio: float


def _sentence_boundary_ok(text: str) -> bool:
    """
    Heuristic: chunk ends at a sentence/clause boundary or is very short.

    Fixed-size windows often end on commas, colons, or list markers; treating
    those as acceptable avoids false positives versus hard sentence endings.
    """
    t = text.rstrip()
    if len(t) < 40:
        return True
    if re.search(r"[.!?…:;，．｡][\"')\]]*\s*$", t):
        return True
    if re.search(r"[-–—]\s*$", t):
        return True
    return False


def _terminal_chunk_flat_indices(chunks: list[TextChunk]) -> set[int]:
    """Flat indices of the last chunk per source file (natural document end)."""
    max_doc_idx: dict[str, int] = {}
    for c in chunks:
        max_doc_idx[c.source_path] = max(max_doc_idx.get(c.source_path, -1), c.index)
    return {
        i
        for i, c in enumerate(chunks)
        if c.index == max_doc_idx[c.source_path]
    }


def analyze_chunks(chunks: list[TextChunk], cfg: ChunkingConfig) -> ChunkStats:
    """
    Compute chunk-level statistics.

    Args:
        chunks: Chunks to analyze.
        cfg: Chunking config (for large-chunk threshold).

    Returns:
        ChunkStats aggregate.
    """
    if not chunks:
        return ChunkStats(0, 0.0, 0.0, 0, 0.0)

    lengths = [len(c.text) for c in chunks]
    n = len(lengths)
    mean = sum(lengths) / n
    var = sum((x - mean) ** 2 for x in lengths) / n if n else 0.0
    large = sum(1 for L in lengths if L >= cfg.large_chunk_chars)
    terminal = _terminal_chunk_flat_indices(chunks)
    bad_boundary = sum(
        1
        for i, c in enumerate(chunks)
        if i not in terminal and not _sentence_boundary_ok(c.text)
    )
    ratio = bad_boundary / n
    return ChunkStats(
        count=n,
        avg_chars=mean,
        var_chars=var,
        large_chunk_count=large,
        boundary_break_ratio=ratio,
    )


def chunk_quality_score(stats: ChunkStats, cfg: RagLintSettings) -> float:
    """
    Map chunk statistics to a 0–10 score.

    Penalizes high variance, many large chunks, and broken boundaries.

    Args:
        stats: ChunkStats from analyze_chunks.
        cfg: Full settings for caps and thresholds.

    Returns:
        Score in [0, scoring.chunk_quality_max].
    """
    cap = cfg.scoring.chunk_quality_max
    if stats.count == 0:
        return 0.0

    # Baseline
    score = cap
    # Large chunks
    large_ratio = stats.large_chunk_count / stats.count
    if large_ratio > cfg.chunking.max_large_chunk_ratio:
        over = large_ratio - cfg.chunking.max_large_chunk_ratio
        score -= min(4.0, over * 20.0)
    # Variance relative to mean (coefficient of variation)
    cv = (math.sqrt(stats.var_chars) / stats.avg_chars) if stats.avg_chars > 0 else 0.0
    score -= min(2.5, cv * 5.0)
    # Boundary breaks
    score -= min(3.0, stats.boundary_break_ratio * 10.0)

    return max(0.0, min(cap, score))


def duplication_percentage(embeddings: np.ndarray, dup_cfg: DuplicationConfig) -> float:
    """
    Estimate duplication mass from pairwise cosine similarity.

    Uses normalized embeddings so inner product equals cosine similarity.

    Args:
        embeddings: 2D array shape (n, dim), will be row-normalized.
        dup_cfg: Threshold for considering a pair duplicate-like.

    Returns:
        Percentage in [0, 100] of ordered pairs (i<j) at or above threshold,
        scaled to reflect fraction of chunks involved in high-similarity pairs.
    """
    if embeddings.size == 0:
        return 0.0
    n = embeddings.shape[0]
    if n < 2:
        return 0.0

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    e = embeddings.astype(np.float64) / norms
    sim = e @ e.T
    triu = np.triu_indices(n, k=1)
    pairs = sim[triu]
    high = pairs >= dup_cfg.similarity_threshold
    dup_pairs = int(np.sum(high))
    total_pairs = n * (n - 1) // 2
    # Report as % of pairs that are near-duplicates (interpretable for users)
    pct = 100.0 * dup_pairs / max(1, total_pairs)
    logger.info(
        "Duplication: %s / %s pairs >= %s",
        dup_pairs,
        total_pairs,
        dup_cfg.similarity_threshold,
    )
    return float(min(100.0, pct))


def lexical_line_redundancy_percent(
    docs: list[LoadedDocument],
    min_line_len: int,
) -> float:
    """
    Measure repeated non-trivial lines across the whole corpus.

    Catches boilerplate and copy-pasted lines that chunk-level embedding
    similarity can miss when duplicates share a window with unique text.

    Args:
        docs: Loaded documents.
        min_line_len: Minimum normalized line length to count.

    Returns:
        Percentage in ``[0, 100]``: redundant line occurrences divided by
        counted lines (each occurrence beyond the first of a line counts).
    """
    from collections import Counter

    counted: list[str] = []
    for d in docs:
        for raw in d.text.splitlines():
            norm = re.sub(r"\s+", " ", raw.strip()).lower()
            if len(norm) < min_line_len:
                continue
            counted.append(norm)
    if len(counted) < 2:
        return 0.0
    freq = Counter(counted)
    redundant = sum(c - 1 for c in freq.values() if c > 1)
    pct = 100.0 * redundant / len(counted)
    logger.info(
        "Lexical line redundancy: %.1f%% (%s redundant / %s counted lines)",
        pct,
        redundant,
        len(counted),
    )
    return float(min(100.0, pct))


def corpus_duplication_percent(
    embeddings: np.ndarray,
    docs: list[LoadedDocument],
    dup_cfg: DuplicationConfig,
) -> tuple[float, float, float]:
    """
    Combine embedding pair duplication with lexical line redundancy.

    The reported value is the maximum of the two signals so either near-duplicate
    chunks *or* repeated lines surface clearly.

    Args:
        embeddings: Chunk embedding matrix (rows align with chunk order).
        docs: Source documents for lexical pass.
        dup_cfg: Duplication configuration.

    Returns:
        Tuple of ``(combined_percent, embedding_pair_percent, lexical_percent)``.
    """
    emb_pct = duplication_percentage(embeddings, dup_cfg)
    if dup_cfg.include_lexical_lines:
        lex_pct = lexical_line_redundancy_percent(docs, dup_cfg.lexical_min_line_length)
    else:
        lex_pct = 0.0
    combined = max(emb_pct, lex_pct)
    logger.info(
        "Corpus duplication (reported): %.1f%% — embedding pairs %.1f%%, lexical lines %.1f%%",
        combined,
        emb_pct,
        lex_pct,
    )
    return float(combined), float(emb_pct), float(lex_pct)


def _heading_lines(text: str) -> int:
    """Count markdown-style headings."""
    return sum(1 for line in text.splitlines() if re.match(r"^\s{0,3}#{1,6}\s+\S", line))


def structure_analysis(full_text_by_path: dict[str, str], cfg: StructureConfig) -> dict[str, float]:
    """
    Heuristic structure signals aggregated across documents.

    Args:
        full_text_by_path: Map of relative path to full normalized text.
        cfg: Structure thresholds.

    Returns:
        Dictionary of raw metrics (ratios, counts).
    """
    if not full_text_by_path:
        return {
            "heading_ratio": 0.0,
            "paragraph_balance": 0.0,
            "long_run_penalty": 1.0,
        }

    heading_density_sum = 0.0
    para_cv_sum = 0.0
    long_run_max = 0

    for text in full_text_by_path.values():
        raw_lines = text.splitlines()
        non_empty_line_count = sum(1 for ln in raw_lines if ln.strip())
        line_count = max(1, non_empty_line_count)
        heads = _heading_lines(text)
        # Per-file density so one huge low-structure file cannot erase headings elsewhere.
        heading_density_sum += min(1.0, heads / line_count)

        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if paras:
            lens = [len(p) for p in paras]
            m = sum(lens) / len(lens)
            v = sum((x - m) ** 2 for x in lens) / len(lens)
            cv = math.sqrt(v) / m if m > 0 else 0.0
            para_cv_sum += cv
        else:
            para_cv_sum += 1.0

        longest = max((len(p) for p in paras), default=len(text))
        long_run_max = max(long_run_max, longest)

    n_docs = max(1, len(full_text_by_path))
    heading_ratio = heading_density_sum / n_docs
    paragraph_balance = para_cv_sum / n_docs
    long_norm = min(1.0, long_run_max / max(1, cfg.long_paragraph_chars))

    return {
        "heading_ratio": float(heading_ratio),
        "paragraph_balance": float(paragraph_balance),
        "long_run_penalty": float(long_norm),
    }


def metadata_quality_score(docs: list[LoadedDocument], chunks: list[TextChunk]) -> float:
    """
    Lightweight metadata readiness heuristic for corpora and chunk provenance.

    Rewards multiple sources, format diversity, nested paths, and stable chunk sourcing.

    Args:
        docs: Loaded documents with paths and suffixes.
        chunks: Chunks with ``source_path`` attribution.

    Returns:
        Score in the range [0, 10].
    """
    if not docs or not chunks:
        return 0.0
    score = 6.5
    if len({d.suffix for d in docs}) > 1:
        score += 1.0
    if len(docs) > 1:
        score += 1.0
    if any("/" in d.path for d in docs):
        score += 0.8
    unique_sources = len({c.source_path for c in chunks})
    if unique_sources <= 1 and len(chunks) > 8:
        score -= 1.2
    if any(not c.source_path for c in chunks):
        score -= 2.0
    return float(max(0.0, min(10.0, score)))


def structure_score(metrics: dict[str, float], cfg: RagLintSettings) -> float:
    """
    Map structure metrics to 0–10.

    Args:
        metrics: Output of structure_analysis.
        cfg: Settings.

    Returns:
        Score capped by scoring.structure_max.
    """
    cap = cfg.scoring.structure_max
    score = 0.6 * cap
    if metrics["heading_ratio"] >= cfg.structure.min_heading_ratio_for_bonus:
        score += 0.25 * cap
    else:
        score -= min(2.0, (cfg.structure.min_heading_ratio_for_bonus - metrics["heading_ratio"]) * 200.0)

    score -= min(2.5, metrics["paragraph_balance"] * 2.0)
    score -= min(3.0, metrics["long_run_penalty"] * 3.0)

    return max(0.0, min(cap, score))
