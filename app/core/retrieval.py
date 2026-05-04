"""Embedding, FAISS index, and lightweight retrieval simulation."""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.chunking import TextChunk
from app.utils.config import RetrievalConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievalSimResult:
    """Outcome of synthetic-query retrieval checks."""

    retrieval_quality_score: float
    mean_top_similarity: float
    hit_rate: float
    num_queries: int


def build_embeddings(
    texts: list[str],
    model_name: str,
) -> np.ndarray:
    """
    Encode texts with sentence-transformers (L2-normalized rows).

    Args:
        texts: Chunk texts.
        model_name: HuggingFace model id.

    Returns:
        float32 array (n, dim).
    """
    logger.info("Loading embedding model: %s", model_name)
    model = SentenceTransformer(model_name)
    emb = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(emb, dtype=np.float32)


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Build a flat inner-product index (cosine when vectors are normalized).

    Args:
        embeddings: Row-normalized embedding matrix.

    Returns:
        FAISS index with vectors added.
    """
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    logger.info("FAISS index built with %s vectors, dim=%s", index.ntotal, dim)
    return index


def _first_sentence(text: str, max_words: int = 14) -> str:
    """Take a short prefix as pseudo-query text."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return "document"
    words = text.split()[:max_words]
    return " ".join(words)


def generate_synthetic_queries(
    chunks: list[TextChunk],
    n: int,
    seed: int = 42,
) -> list[tuple[str, int]]:
    """
    Build simple synthetic queries from chunk content.

    Each query is tied to the chunk index it was derived from (ground truth).

    Args:
        chunks: All chunks.
        n: Number of queries (capped by chunk count).
        seed: RNG seed for reproducibility.

    Returns:
        List of (query_string, target_chunk_index).
    """
    if not chunks:
        return []
    rng = random.Random(seed)
    idxs = list(range(len(chunks)))
    rng.shuffle(idxs)
    take = min(n, len(idxs))
    out: list[tuple[str, int]] = []
    for i in range(take):
        ci = idxs[i]
        q = _first_sentence(chunks[ci].text)
        out.append((q, ci))
    logger.info("Generated %s synthetic queries", len(out))
    return out


def simulate_retrieval(
    chunks: list[TextChunk],
    embeddings: np.ndarray,
    cfg: RetrievalConfig,
    scoring_max: float,
    seed: int = 42,
    model: SentenceTransformer | None = None,
) -> RetrievalSimResult:
    """
    Run synthetic queries against a FAISS index and score hits.

    A hit means the originating chunk index appears in top_k with similarity
    at least min_hit_similarity.

    Args:
        chunks: Chunk metadata (aligned row-wise with embeddings).
        embeddings: Normalized embedding matrix.
        cfg: Retrieval configuration.
        scoring_max: Max score for output scale.
        model: Optional shared SentenceTransformer (avoids reloading weights).

    Returns:
        RetrievalSimResult with aggregate metrics.
    """
    if not chunks or embeddings.shape[0] != len(chunks):
        return RetrievalSimResult(0.0, 0.0, 0.0, 0)

    index = build_faiss_index(embeddings)
    queries = generate_synthetic_queries(chunks, cfg.num_synthetic_queries, seed=seed)
    if not queries:
        return RetrievalSimResult(0.0, 0.0, 0.0, 0)

    st_model = model or SentenceTransformer(cfg.embedding_model)
    q_texts = [q for q, _ in queries]
    q_emb = st_model.encode(
        q_texts,
        batch_size=16,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    hits = 0
    sims: list[float] = []
    k = min(cfg.top_k, len(chunks))

    for row, (_, target_idx) in enumerate(queries):
        qv = q_emb[row : row + 1]
        scores, ids = index.search(qv, k)
        row_scores = scores[0].tolist()
        row_ids = ids[0].tolist()
        best_for_target = 0.0
        for s, cid in zip(row_scores, row_ids):
            if int(cid) == target_idx:
                best_for_target = max(best_for_target, float(s))
        sims.append(max(row_scores) if row_scores else 0.0)
        if best_for_target >= cfg.min_hit_similarity:
            hits += 1

    hit_rate = hits / len(queries)
    mean_top = float(np.mean(sims)) if sims else 0.0
    # Map hit rate + similarity strength to 0–scoring_max
    raw = 0.65 * hit_rate + 0.35 * max(0.0, min(1.0, mean_top))
    score = scoring_max * raw

    logger.info(
        "Retrieval sim: hit_rate=%.2f mean_top_sim=%.3f score=%.2f",
        hit_rate,
        mean_top,
        score,
    )
    return RetrievalSimResult(
        retrieval_quality_score=float(score),
        mean_top_similarity=mean_top,
        hit_rate=hit_rate,
        num_queries=len(queries),
    )
