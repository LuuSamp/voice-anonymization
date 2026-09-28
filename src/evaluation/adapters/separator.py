"""U-Net checkpoint adapter for separation evaluation."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.source_separation.infer import load_unet_checkpoint, separate_voice


def make_separator(
    checkpoint: str | Path,
    device: str = "auto",
) -> Callable[[np.ndarray, int], np.ndarray]:
    """Return a callable that estimates voice from a mixture."""
    model, config, dev = load_unet_checkpoint(checkpoint, device=device)

    def separate(mix: np.ndarray, sr: int) -> np.ndarray:
        voice_est, _, _ = separate_voice(mix, sr, model, config, dev)
        return voice_est

    return separate
