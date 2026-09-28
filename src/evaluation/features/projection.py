"""Offline projection helpers for difficulty catalog embeddings (PCA + UMAP)."""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, MutableMapping, Sequence

import numpy as np

from src.evaluation.features.base import FeatureSpec

EMB_AXIS_SPECS: Sequence[FeatureSpec] = (
    FeatureSpec("emb_x", "Error PC1", unit="", better="near_zero"),
    FeatureSpec("emb_y", "Error PC2", unit="", better="near_zero"),
)

# UMAP coords encode neighborhoods, not error magnitude — omit ``better``.
UMAP8_AXIS_SPECS: Sequence[FeatureSpec] = (
    FeatureSpec("umap8_x", "Error UMAP-8 1", unit="", better=""),
    FeatureSpec("umap8_y", "Error UMAP-8 2", unit="", better=""),
)

UMAP15_AXIS_SPECS: Sequence[FeatureSpec] = (
    FeatureSpec("umap15_x", "Error UMAP-15 1", unit="", better=""),
    FeatureSpec("umap15_y", "Error UMAP-15 2", unit="", better=""),
)

# Fixed presets for Error-map A/B (local clumps vs broader view).
UMAP8_PARAMS: dict[str, object] = {
    "n_neighbors": 8,
    "min_dist": 0.05,
    "metric": "cosine",
    "seed": 42,
}
UMAP15_PARAMS: dict[str, object] = {
    "n_neighbors": 15,
    "min_dist": 0.1,
    "metric": "cosine",
    "seed": 42,
}


def emb_axes_dict() -> dict[str, dict[str, str]]:
    """JSON-ready axis metadata for residual-error PCA coordinates."""
    return {
        spec.id: {"label": spec.label, "unit": spec.unit, "better": spec.better}
        for spec in EMB_AXIS_SPECS
    }


def umap_axes_dict() -> dict[str, dict[str, str]]:
    """JSON-ready axis metadata for UMAP-8 / UMAP-15 (no ``better``)."""
    out: dict[str, dict[str, str]] = {}
    for spec in (*UMAP8_AXIS_SPECS, *UMAP15_AXIS_SPECS):
        entry: dict[str, str] = {"label": spec.label, "unit": spec.unit}
        out[spec.id] = entry
    return out


def pca_project_2d(matrix: np.ndarray) -> np.ndarray:
    """Project rows of ``matrix`` onto the first two principal components.

    Fits PCA on the given matrix (caller should pass one model's embeddings).
    Returns shape ``(n, 2)`` with columns PC1 / PC2. Degenerate inputs
    (``n < 2`` or zero variance) yield zeros.
    """
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected 2-D embedding matrix, got shape {x.shape}")
    n, d = x.shape
    if n == 0 or d == 0:
        return np.zeros((n, 2), dtype=np.float64)
    if n == 1:
        return np.zeros((1, 2), dtype=np.float64)

    centered = x - x.mean(axis=0, keepdims=True)
    # Economy SVD; right singular vectors are principal axes.
    _u, s, vt = np.linalg.svd(centered, full_matrices=False)
    rank = int(np.sum(s > 1e-12))
    if rank == 0:
        return np.zeros((n, 2), dtype=np.float64)
    k = min(2, rank, vt.shape[0])
    coords = centered @ vt[:k].T
    if k < 2:
        pad = np.zeros((n, 2 - k), dtype=np.float64)
        coords = np.concatenate([coords, pad], axis=1)
    return coords.astype(np.float64)


def umap_project_2d(
    matrix: np.ndarray,
    *,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "cosine",
    seed: int = 42,
) -> np.ndarray:
    """Project rows onto 2-d UMAP layout.

    Degenerate inputs (``n < 3`` or zero variance) yield zeros. ``n_neighbors``
    is clamped to ``n - 1``. Requires ``umap-learn``.
    """
    try:
        from umap import UMAP
    except ImportError as exc:  # pragma: no cover - optional dep
        raise ImportError(
            "umap-learn is required for UMAP projections. "
            "Install with: pip install 'umap-learn>=0.5.6,<0.6'"
        ) from exc

    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected 2-D embedding matrix, got shape {x.shape}")
    n, d = x.shape
    if n == 0 or d == 0:
        return np.zeros((n, 2), dtype=np.float64)
    if n < 3:
        return np.zeros((n, 2), dtype=np.float64)

    # Zero-variance / constant rows → no useful neighborhoods.
    if float(np.max(np.std(x, axis=0))) < 1e-12:
        return np.zeros((n, 2), dtype=np.float64)

    k = max(2, min(int(n_neighbors), n - 1))
    reducer = UMAP(
        n_components=2,
        n_neighbors=k,
        min_dist=float(min_dist),
        metric=metric,
        random_state=int(seed),
        init="spectral",
    )
    coords = reducer.fit_transform(x)
    return np.asarray(coords, dtype=np.float64)


def _group_indices_with_embeddings(
    samples: Sequence[MutableMapping[str, object]],
    *,
    model_key: str,
    embedding_key: str,
) -> dict[str, list[int]]:
    by_model: dict[str, list[int]] = defaultdict(list)
    for i, sample in enumerate(samples):
        emb = sample.get(embedding_key)
        if not isinstance(emb, (list, tuple, np.ndarray)):
            continue
        if len(emb) == 0:
            continue
        model = str(sample.get(model_key) or "unknown")
        by_model[model].append(i)
    return by_model


def _write_xy(
    samples: Sequence[MutableMapping[str, object]],
    indices: Sequence[int],
    coords: np.ndarray,
    *,
    x_key: str,
    y_key: str,
    features_key: str,
) -> int:
    written = 0
    for row, idx in enumerate(indices):
        feats = samples[idx].get(features_key)
        if not isinstance(feats, MutableMapping):
            feats = {}
            samples[idx][features_key] = feats
        feats[x_key] = float(coords[row, 0])
        feats[y_key] = float(coords[row, 1])
        written += 1
    return written


def apply_per_model_pca(
    samples: Sequence[MutableMapping[str, object]],
    *,
    model_key: str = "model",
    embedding_key: str = "embedding",
    features_key: str = "features",
) -> int:
    """Write ``emb_x`` / ``emb_y`` into each sample's features (fit PCA per model).

    Returns the number of samples that received coordinates.
    """
    by_model = _group_indices_with_embeddings(
        samples, model_key=model_key, embedding_key=embedding_key
    )
    written = 0
    for indices in by_model.values():
        mat = np.asarray(
            [samples[i][embedding_key] for i in indices],
            dtype=np.float64,
        )
        coords = pca_project_2d(mat)
        written += _write_xy(
            samples,
            indices,
            coords,
            x_key="emb_x",
            y_key="emb_y",
            features_key=features_key,
        )
    return written


def apply_per_model_umap(
    samples: Sequence[MutableMapping[str, object]],
    *,
    x_key: str,
    y_key: str,
    n_neighbors: int,
    min_dist: float,
    metric: str = "cosine",
    seed: int = 42,
    model_key: str = "model",
    embedding_key: str = "embedding",
    features_key: str = "features",
) -> int:
    """Write UMAP ``x_key`` / ``y_key`` into each sample's features (fit per model).

    Returns the number of samples that received coordinates.
    """
    by_model = _group_indices_with_embeddings(
        samples, model_key=model_key, embedding_key=embedding_key
    )
    written = 0
    for indices in by_model.values():
        mat = np.asarray(
            [samples[i][embedding_key] for i in indices],
            dtype=np.float64,
        )
        coords = umap_project_2d(
            mat,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric=metric,
            seed=seed,
        )
        written += _write_xy(
            samples,
            indices,
            coords,
            x_key=x_key,
            y_key=y_key,
            features_key=features_key,
        )
    return written


def apply_umap_presets(
    samples: Sequence[MutableMapping[str, object]],
    *,
    model_key: str = "model",
    embedding_key: str = "embedding",
    features_key: str = "features",
) -> dict[str, int]:
    """Fit both UMAP-8 and UMAP-15 presets. Returns counts per preset id."""
    counts: dict[str, int] = {}
    counts["umap8"] = apply_per_model_umap(
        samples,
        x_key="umap8_x",
        y_key="umap8_y",
        n_neighbors=int(UMAP8_PARAMS["n_neighbors"]),
        min_dist=float(UMAP8_PARAMS["min_dist"]),
        metric=str(UMAP8_PARAMS["metric"]),
        seed=int(UMAP8_PARAMS["seed"]),
        model_key=model_key,
        embedding_key=embedding_key,
        features_key=features_key,
    )
    counts["umap15"] = apply_per_model_umap(
        samples,
        x_key="umap15_x",
        y_key="umap15_y",
        n_neighbors=int(UMAP15_PARAMS["n_neighbors"]),
        min_dist=float(UMAP15_PARAMS["min_dist"]),
        metric=str(UMAP15_PARAMS["metric"]),
        seed=int(UMAP15_PARAMS["seed"]),
        model_key=model_key,
        embedding_key=embedding_key,
        features_key=features_key,
    )
    return counts


def projections_metadata(*, include_umap: bool) -> dict[str, object]:
    """``embedding.projections`` block for difficulty.json."""
    projections: dict[str, object] = {
        "pca": {"x": "emb_x", "y": "emb_y", "fit": "per_model"},
    }
    if include_umap:
        projections["umap8"] = {
            "x": "umap8_x",
            "y": "umap8_y",
            "fit": "per_model",
            **UMAP8_PARAMS,
        }
        projections["umap15"] = {
            "x": "umap15_x",
            "y": "umap15_y",
            "fit": "per_model",
            **UMAP15_PARAMS,
        }
    return projections


def embedding_metadata(
    *,
    available: bool,
    dim: int | None = None,
    model_id: str | None = None,
    projection: str | None = None,
    fit: str | None = None,
    projections: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Top-level ``embedding`` block for difficulty.json."""
    meta: dict[str, object] = {
        "available": available,
        "dim": dim,
        "model_id": model_id,
    }
    if available:
        meta["projection"] = projection or "pca"
        meta["fit"] = fit or "per_model"
        if projections is not None:
            meta["projections"] = dict(projections)
    return meta


def merge_axes_with_embedding(
    axes: Mapping[str, Mapping[str, str]],
    *,
    include_embedding_axes: bool,
    include_umap_axes: bool = False,
) -> dict[str, dict[str, str]]:
    """Copy metric axes and optionally append PCA / UMAP axis specs."""
    out = {k: dict(v) for k, v in axes.items()}
    if include_embedding_axes:
        out.update(emb_axes_dict())
        if include_umap_axes:
            out.update(umap_axes_dict())
    return out
