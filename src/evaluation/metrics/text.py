"""Text similarity metrics for content obfuscation evaluation."""

from __future__ import annotations

import difflib
import re
import string


def _normalize_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def transcript_similarity(
    reference: str,
    hypothesis: str,
    *,
    normalize: bool = True,
) -> float:
    """Ratcliff-Obershelp similarity via difflib.SequenceMatcher (paper §3.3)."""
    ref = _normalize_text(reference) if normalize else reference
    hyp = _normalize_text(hypothesis) if normalize else hypothesis
    if not ref and not hyp:
        return 1.0
    if not ref or not hyp:
        return 0.0
    return float(difflib.SequenceMatcher(None, ref, hyp).ratio())
