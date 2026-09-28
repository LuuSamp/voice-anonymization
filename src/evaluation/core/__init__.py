"""Shared signal utilities and aggregation (no project imports)."""

from src.evaluation.core.signals import TwoSourceSignals, align, background_from_mix
from src.evaluation.core.stats import summarize
from src.evaluation.core.stft import StftParams

__all__ = [
    "StftParams",
    "TwoSourceSignals",
    "align",
    "background_from_mix",
    "summarize",
]
