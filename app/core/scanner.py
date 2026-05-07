"""Scan directories and load supported document types."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from app.utils.text import normalize_text

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf", ".docx"}


@dataclass(frozen=True)
class LoadedDocument:
    """A single loaded file with normalized text."""

    path: str
    text: str
    suffix: str


def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - guarded by requirements
        raise RuntimeError("pypdf is required for PDF support") from exc
    reader = PdfReader(str(path))
    parts: list[str] = []
    for page in reader.pages:
        try:
            t = page.extract_text() or ""
        except Exception as e:  # noqa: BLE001 - best effort per page
            logger.debug("PDF page extract failed for %s: %s", path, e)
            t = ""
        parts.append(t)
    return "\n".join(parts)


def _read_docx(path: Path) -> str:
    try:
        from docx import Document
    except ImportError as exc:  # pragma: no cover - guarded by requirements
        raise RuntimeError("python-docx is required for DOCX support") from exc
    doc = Document(str(path))
    parts: list[str] = []
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)
    return "\n".join(parts)


def load_file(path: Path) -> str:
    """
    Load raw text from a supported file.

    Args:
        path: File path with a supported suffix.

    Returns:
        Raw (not yet normalized) text content.

    Raises:
        ValueError: If suffix is not supported.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix == ".docx":
        return _read_docx(path)
    if suffix in {".txt", ".md"}:
        return _read_txt(path)
    raise ValueError(f"Unsupported file type: {suffix}")


def scan_directory(root: Path) -> list[LoadedDocument]:
    """
    Recursively load all supported documents under root.

    Args:
        root: Directory to scan.

    Returns:
        List of LoadedDocument entries (empty if none found).
    """
    root = root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")

    docs: list[LoadedDocument] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        try:
            raw = load_file(path)
        except Exception as e:  # noqa: BLE001
            logger.warning("Skipping %s: %s", path, e)
            continue
        normalized = normalize_text(raw)
        if not normalized:
            logger.info("Empty after normalization: %s", path)
            continue
        docs.append(
            LoadedDocument(
                path=str(path.relative_to(root)),
                text=normalized,
                suffix=path.suffix.lower(),
            )
        )
    logger.info("Loaded %s documents from %s", len(docs), root)
    return docs