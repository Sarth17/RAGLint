#!/usr/bin/env python3
"""RAGLint CLI — scan folders and emit readiness reports."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import typer

# Allow `python cli/cli.py` from repo root without installing the package
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.core.report import (  # noqa: E402
    format_cli_report,
    format_json_report,
    run_scan,
)
from app import __version__  # noqa: E402
from app.utils.config import load_settings  # noqa: E402

app = typer.Typer(add_completion=False, help="RAGLint — AI data readiness for RAG")


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )


@app.command("scan")
def scan_command(
    path: Path = typer.Argument(..., help="Directory containing .txt, .md, or .pdf files"),
    config: Path | None = typer.Option(None, "--config", help="Path to YAML config"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON instead of text"),
) -> None:
    """
    Scan a data folder and print an AI Data Readiness Report.

    Scores chunk quality, duplication, document structure, and a lightweight
    retrieval simulation using sentence-transformers + FAISS.
    """
    _setup_logging(verbose)
    log = logging.getLogger(__name__)
    root = path.expanduser().resolve()
    if not root.is_dir():
        typer.echo(typer.style(f"Not a directory: {root}", fg=typer.colors.RED), err=True)
        raise typer.Exit(code=1)

    try:
        settings = load_settings(config) if config else load_settings()
        report = run_scan(root, settings)
    except ValueError as e:
        log.warning("%s", e)
        typer.echo(typer.style(str(e), fg=typer.colors.RED), err=True)
        raise typer.Exit(code=1) from e
    except Exception as e:  # noqa: BLE001
        log.exception("Scan failed")
        typer.echo(typer.style(str(e), fg=typer.colors.RED), err=True)
        raise typer.Exit(code=2) from e

    if json_out:
        typer.echo(format_json_report(report))
    else:
        typer.echo(format_cli_report(report))


@app.command("version")
def version_command() -> None:
    """Print RAGLint version."""
    typer.echo(__version__)


def main() -> None:
    """Entrypoint for console_scripts."""
    app()


if __name__ == "__main__":
    main()
