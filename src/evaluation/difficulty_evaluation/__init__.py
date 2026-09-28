"""Thin recipe: score one (mix, voice_ref, voice_est) → SampleFeatures."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from src.evaluation.features.base import SampleFeatures
from src.evaluation.features.registry import get


def extract_sample_features(
    mix: np.ndarray,
    voice_ref: np.ndarray,
    voice_est: np.ndarray,
    *,
    sr: int = 16000,
    extractor_id: str = "separation",
    metadata: Mapping[str, object] | None = None,
) -> SampleFeatures:
    """Run a registered extractor on one mix triple."""
    extractor = get(extractor_id)
    return extractor.extract(
        mix=mix,
        voice_ref=voice_ref,
        voice_est=voice_est,
        sr=sr,
        metadata=metadata,
    )
