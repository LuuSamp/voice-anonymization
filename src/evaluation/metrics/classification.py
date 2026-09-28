"""Multi-label classification metrics for scene preservation (paper §3.5)."""

from __future__ import annotations

import numpy as np


def _validate_shapes(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_score, dtype=np.float64)
    if yt.shape != ys.shape:
        raise ValueError(f"y_true shape {yt.shape} != y_score shape {ys.shape}")
    if yt.ndim != 2:
        raise ValueError("y_true and y_score must be 2-D (n_samples, n_classes)")
    return yt, ys


def micro_f1(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> float:
    """Micro-averaged F1 over all labels and samples."""
    yt, ys = _validate_shapes(y_true, y_score)
    pred = ys >= threshold
    tp = np.sum(pred & (yt >= 0.5))
    fp = np.sum(pred & (yt < 0.5))
    fn = np.sum((~pred) & (yt >= 0.5))
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def _average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    y = y_true[order]
    if np.sum(y) == 0:
        return 0.0
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / np.maximum(tp + fp, 1)
    return float(np.sum(precision * y) / np.sum(y))


def macro_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Mean of per-class average precision."""
    yt, ys = _validate_shapes(y_true, y_score)
    scores = [_average_precision(yt[:, c], ys[:, c]) for c in range(yt.shape[1])]
    return float(np.mean(scores))


def micro_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average precision treating all labels as one pool."""
    yt, ys = _validate_shapes(y_true, y_score)
    return _average_precision(yt.ravel(), ys.ravel())
