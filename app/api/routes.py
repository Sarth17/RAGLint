"""FastAPI routes for programmatic scans."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.report import ReadinessReport, run_scan
from app.utils.config import RagLintSettings, load_settings

logger = logging.getLogger(__name__)

router = APIRouter()


class ScanRequest(BaseModel):
    """Body for POST /scan."""

    path: str = Field(..., description="Absolute or relative directory to scan")
    config_path: str | None = Field(None, description="Optional YAML config path")


class ScanResponse(BaseModel):
    """JSON mirror of ReadinessReport."""

    chunk_quality: float
    duplication_percent: float
    duplication_embedding_percent: float = 0.0
    duplication_lexical_percent: float = 0.0
    structure: float
    metadata: float
    retrieval: float
    chunk_stats: dict
    retrieval_detail: dict
    issues: list[str]
    recommendations: list[str]


def _to_response(report: ReadinessReport) -> ScanResponse:
    d = report.to_dict()
    return ScanResponse(
        chunk_quality=d["chunk_quality"],
        duplication_percent=d["duplication_percent"],
        duplication_embedding_percent=d["duplication_embedding_percent"],
        duplication_lexical_percent=d["duplication_lexical_percent"],
        structure=d["structure"],
        metadata=d["metadata"],
        retrieval=d["retrieval"],
        chunk_stats=d["chunk_stats"],
        retrieval_detail=d["retrieval_detail"],
        issues=d["issues"],
        recommendations=d["recommendations"],
    )


@router.post("/scan", response_model=ScanResponse)
def scan_body(req: ScanRequest) -> ScanResponse:
    """
    Run a readiness scan on the given directory.

    Args:
        req: ScanRequest with path and optional config.

    Returns:
        ScanResponse with scores and narrative fields.
    """
    root = Path(req.path).expanduser()
    if not root.is_dir():
        raise HTTPException(status_code=400, detail=f"Not a directory: {root}")
    try:
        settings = load_settings(req.config_path) if req.config_path else load_settings()
        report = run_scan(root, settings)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        logger.exception("Scan failed")
        raise HTTPException(status_code=500, detail=str(e)) from e
    return _to_response(report)
