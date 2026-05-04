"""Text normalization helpers."""

from __future__ import annotations

import re
import unicodedata


def normalize_text(text: str) -> str:
    """
    Normalize whitespace and unicode for consistent downstream processing.

    Args:
        text: Raw document text.

    Returns:
        Normalized single-string text suitable for chunking.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def estimate_tokens(chars: int, chars_per_token: int = 4) -> int:
    """Rough token estimate from character count."""
    if chars <= 0:
        return 0
    return max(1, chars // chars_per_token)
