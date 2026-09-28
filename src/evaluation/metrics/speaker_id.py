"""Speaker identification accuracy from embeddings (paper §3.4)."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-12:
        return 1.0
    return 1.0 - float(np.dot(a, b) / denom)


def nearest_neighbor_labels(
    query_embeddings: np.ndarray,
    pool_embeddings: np.ndarray,
    pool_labels: Sequence[str],
) -> list[str]:
    """Predict speaker label for each query embedding."""
    queries = np.asarray(query_embeddings, dtype=np.float64)
    pool = np.asarray(pool_embeddings, dtype=np.float64)
    if queries.ndim == 1:
        queries = queries.reshape(1, -1)
    if pool.ndim == 1:
        pool = pool.reshape(1, -1)
    if len(pool_labels) != pool.shape[0]:
        raise ValueError("pool_labels length must match pool_embeddings rows")

    preds: list[str] = []
    for q in queries:
        dists = [_cosine_distance(q, p) for p in pool]
        preds.append(pool_labels[int(np.argmin(dists))])
    return preds


def speaker_identification_accuracy(
    query_embeddings: np.ndarray,
    pool_embeddings: np.ndarray,
    pool_labels: Sequence[str],
    true_labels: Sequence[str],
) -> float:
    """Fraction of correct nearest-neighbor speaker IDs."""
    preds = nearest_neighbor_labels(query_embeddings, pool_embeddings, pool_labels)
    if len(preds) != len(true_labels):
        raise ValueError("true_labels length must match number of queries")
    if not preds:
        return float("nan")
    correct = sum(p == t for p, t in zip(preds, true_labels, strict=True))
    return correct / len(preds)
