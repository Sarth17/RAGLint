"""FastAPI application entrypoint (optional API mode)."""

from __future__ import annotations

import logging

from fastapi import FastAPI

from app import __version__
from app.api.routes import router as scan_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

app = FastAPI(
    title="RAGLint API",
    version=__version__,
    description="AI Data Readiness diagnostics for RAG corpora",
)
app.include_router(scan_router, prefix="/v1", tags=["scan"])


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok", "service": "raglint"}
