"""Speech presence / VAD coverage metrics (pure numpy)."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def mask_from_intervals(
    intervals: Sequence[tuple[float, float]],
    n_frames: int,
    frame_hop_s: float,
) -> np.ndarray:
    """Build a boolean frame mask from ``(start_sec, end_sec)`` intervals."""
    if n_frames < 0:
        raise ValueError("n_frames must be non-negative")
    if frame_hop_s <= 0:
        raise ValueError("frame_hop_s must be positive")

    mask = np.zeros(n_frames, dtype=bool)
    for start, end in intervals:
        s = float(start)
        e = float(end)
        if e <= s:
            continue
        i0 = max(0, int(np.floor(s / frame_hop_s)))
        i1 = min(n_frames, int(np.ceil(e / frame_hop_s)))
        if i1 > i0:
            mask[i0:i1] = True
    return mask


def speech_coverage(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of reference speech frames also marked speech in ``y_pred``.

    Returns NaN when ``y_true`` has no positive frames.
    """
    yt = np.asarray(y_true, dtype=bool).reshape(-1)
    yp = np.asarray(y_pred, dtype=bool).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true shape {yt.shape} != y_pred shape {yp.shape}")
    n_ref = int(np.sum(yt))
    if n_ref == 0:
        return float("nan")
    return float(np.sum(yt & yp) / n_ref)
