"""Load YAML configuration into typed settings."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ChunkingConfig(BaseModel):
    """Chunking parameters."""

    fixed_size: int = Field(default=512, ge=32, description="Target chunk size in characters")
    fixed_overlap: int = Field(default=64, ge=0, description="Overlap between fixed windows")
    use_semantic: bool = False
    large_chunk_chars: int = Field(default=1200, ge=100)
    max_large_chunk_ratio: float = Field(default=0.15, ge=0.0, le=1.0)


class DuplicationConfig(BaseModel):
    """Duplicate detection settings."""

    similarity_threshold: float = Field(default=0.92, ge=0.5, le=1.0)
    # Line-level redundancy catches repeated boilerplate buried inside large chunks.
    include_lexical_lines: bool = True
    lexical_min_line_length: int = Field(default=24, ge=8, le=512)


class StructureConfig(BaseModel):
    """Document structure heuristics."""

    long_paragraph_chars: int = Field(default=2000, ge=200)
    min_heading_ratio_for_bonus: float = Field(default=0.02, ge=0.0, le=1.0)


class RetrievalConfig(BaseModel):
    """Retrieval simulation settings."""

    top_k: int = Field(default=5, ge=1, le=50)
    num_synthetic_queries: int = Field(default=5, ge=1, le=20)
    min_hit_similarity: float = Field(default=0.25, ge=0.0, le=1.0)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"


class ScoringConfig(BaseModel):
    """Display caps for scores."""

    chunk_quality_max: float = 10.0
    structure_max: float = 10.0
    retrieval_max: float = 10.0


class RagLintSettings(BaseModel):
    """Root configuration for RAGLint."""

    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    duplication: DuplicationConfig = Field(default_factory=DuplicationConfig)
    structure: StructureConfig = Field(default_factory=StructureConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)


def load_settings(path: Path | str | None = None) -> RagLintSettings:
    """
    Load settings from a YAML file, falling back to defaults.

    Args:
        path: Optional path to YAML config. If None, uses package default path.

    Returns:
        Validated RagLintSettings instance.
    """
    if path is None:
        root = Path(__file__).resolve().parents[2]
        path = root / "configs" / "default.yaml"
    p = Path(path)
    if not p.is_file():
        logger.warning("Config file missing at %s; using built-in defaults", p)
        return RagLintSettings()
    with p.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return RagLintSettings.model_validate(raw)
