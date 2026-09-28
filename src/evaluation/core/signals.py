"""Signal alignment and two-source helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TwoSourceSignals:
    """Mixture with reference and estimated target source (e.g. voice)."""

    mix: np.ndarray
    source_ref: np.ndarray
    source_est: np.ndarray
    sr: int


def align(*signals: np.ndarray) -> tuple[np.ndarray, ...]:
    """Trim or zero-pad 1-D signals to a common length."""
    if not signals:
        return ()
    arrays = [np.asarray(s, dtype=np.float64).reshape(-1) for s in signals]
    n = max(arr.shape[0] for arr in arrays)
    out: list[np.ndarray] = []
    for arr in arrays:
        if arr.shape[0] == n:
            out.append(arr.astype(np.float32))
            continue
        padded = np.zeros(n, dtype=np.float32)
        padded[: arr.shape[0]] = arr.astype(np.float32)
        out.append(padded)
    return tuple(out)


def background_from_mix(mix: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Residual background: mix minus aligned source."""
    mix_a, src_a = align(mix, source)
    return (mix_a - src_a).astype(np.float32)
