"""Tests for directory scanner and file loaders."""

from __future__ import annotations

import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.core.scanner import LoadedDocument, load_file, scan_directory


# ---------------------------------------------------------------------------
# _read_txt / _read_md (via load_file)
# ---------------------------------------------------------------------------

def test_load_txt_file(tmp_path: Path) -> None:
    f = tmp_path / "sample.txt"
    f.write_text("Hello from txt", encoding="utf-8")
    result = load_file(f)
    assert "Hello from txt" in result


def test_load_md_file(tmp_path: Path) -> None:
    f = tmp_path / "sample.md"
    f.write_text("# Heading\n\nSome content.", encoding="utf-8")
    result = load_file(f)
    assert "Heading" in result


# ---------------------------------------------------------------------------
# _read_docx (via load_file) — mocked so python-docx is not required at test time
# ---------------------------------------------------------------------------

def test_load_docx_returns_paragraph_text(tmp_path: Path) -> None:
    f = tmp_path / "sample.docx"
    f.write_bytes(b"")

    mock_para = MagicMock()
    mock_para.text = "Hello from docx"
    mock_doc = MagicMock()
    mock_doc.paragraphs = [mock_para]

    with patch("docx.Document", return_value=mock_doc):
        result = load_file(f)

    assert "Hello from docx" in result


def test_load_docx_skips_empty_paragraphs(tmp_path: Path) -> None:
    f = tmp_path / "sample.docx"
    f.write_bytes(b"")

    paras = [MagicMock(text="Real content"), MagicMock(text=""), MagicMock(text="   ")]
    mock_doc = MagicMock()
    mock_doc.paragraphs = paras

    with patch("docx.Document", return_value=mock_doc):
        result = load_file(f)

    assert "Real content" in result
    assert result.count("\n") == 0


def test_load_docx_missing_library(tmp_path: Path) -> None:
    f = tmp_path / "sample.docx"
    f.write_bytes(b"")

    with patch.dict("sys.modules", {"docx": None}):
        with pytest.raises(RuntimeError, match="python-docx is required"):
            load_file(f)


# ---------------------------------------------------------------------------
# load_file — unsupported type
# ---------------------------------------------------------------------------

def test_load_file_unsupported_suffix(tmp_path: Path) -> None:
    f = tmp_path / "data.csv"
    f.write_text("a,b,c")
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_file(f)


# ---------------------------------------------------------------------------
# scan_directory
# ---------------------------------------------------------------------------

def test_scan_directory_finds_docx(tmp_path: Path) -> None:
    f = tmp_path / "report.docx"
    f.write_bytes(b"")

    mock_para = MagicMock()
    mock_para.text = "Enough words to survive normalization " * 5
    mock_doc = MagicMock()
    mock_doc.paragraphs = [mock_para]

    with patch("docx.Document", return_value=mock_doc):
        docs = scan_directory(tmp_path)

    assert any(d.suffix == ".docx" for d in docs)


def test_scan_directory_ignores_unsupported(tmp_path: Path) -> None:
    (tmp_path / "data.csv").write_text("a,b,c")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    docs = scan_directory(tmp_path)
    assert docs == []


def test_scan_directory_not_a_directory(tmp_path: Path) -> None:
    fake = tmp_path / "nonexistent"
    with pytest.raises(NotADirectoryError):
        scan_directory(fake)


def test_scan_directory_returns_loaded_documents(tmp_path: Path) -> None:
    f = tmp_path / "notes.txt"
    f.write_text("Some meaningful content that survives normalization " * 5)
    docs = scan_directory(tmp_path)
    assert len(docs) == 1
    assert isinstance(docs[0], LoadedDocument)
    assert docs[0].suffix == ".txt"