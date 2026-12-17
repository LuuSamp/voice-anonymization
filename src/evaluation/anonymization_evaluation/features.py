"""Tradeoff feature helpers (privacy drop / scene retention)."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def speaker_drop(acc_mix: float, acc_anon: float) -> float:
    return float(acc_mix) - float(acc_anon)


def scene_retention(
    auprc_mix: float,
    auprc_anon: float,
    *,
    eps: float = 1e-8,
) -> float:
    mix = float(auprc_mix)
    anon = float(auprc_anon)
    if not np.isfinite(mix) or abs(mix) < eps:
        return float("nan")
    return anon / mix


def labels_to_multihot(
    labels: Sequence[str],
    class_names: Sequence[str],
) -> np.ndarray:
    index = {name: i for i, name in enumerate(class_names)}
    out = np.zeros(len(class_names), dtype=np.float64)
    for label in labels:
        i = index.get(label)
        if i is not None:
            out[i] = 1.0
    return out
