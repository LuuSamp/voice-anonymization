"""Unit tests for residual-error projection helpers (PCA + UMAP)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from src.evaluation.features.projection import (
    apply_per_model_pca,
    apply_per_model_umap,
    apply_umap_presets,
    emb_axes_dict,
    embedding_metadata,
    merge_axes_with_embedding,
    pca_project_2d,
    projections_metadata,
    umap_axes_dict,
    umap_project_2d,
)

HAS_UMAP = importlib.util.find_spec("umap") is not None
requires_umap = pytest.mark.skipif(not HAS_UMAP, reason="umap-learn not installed")


def _unit_rows(n: int, d: int = 64, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d))
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return x / norms


def test_pca_project_2d_shape_and_finite():
    mat = _unit_rows(20, 64, seed=1)
    coords = pca_project_2d(mat)
    assert coords.shape == (20, 2)
    assert np.isfinite(coords).all()


def test_pca_degenerate_small_and_zero_variance():
    assert pca_project_2d(np.zeros((0, 64))).shape == (0, 2)
    assert np.allclose(pca_project_2d(np.ones((1, 64))), 0.0)
    assert np.allclose(pca_project_2d(np.ones((5, 64))), 0.0)


def test_apply_per_model_pca_writes_coords_per_model():
    samples = []
    for model, seed in (("a", 0), ("b", 1)):
        mat = _unit_rows(8, 16, seed=seed)
        for i, row in enumerate(mat):
            samples.append(
                {
                    "model": model,
                    "id": f"{model}_{i}",
                    "embedding": row.tolist(),
                    "features": {"voice_sdr": float(i)},
                }
            )
    n = apply_per_model_pca(samples)
    assert n == 16
    for s in samples:
        assert "emb_x" in s["features"] and "emb_y" in s["features"]
        assert isinstance(s["features"]["emb_x"], float)


@requires_umap
def test_umap_project_2d_shape_and_seed_stability():
    mat = _unit_rows(30, 32, seed=3)
    a = umap_project_2d(mat, n_neighbors=8, min_dist=0.05, seed=42)
    b = umap_project_2d(mat, n_neighbors=8, min_dist=0.05, seed=42)
    assert a.shape == (30, 2)
    assert np.allclose(a, b, atol=1e-5)


@requires_umap
def test_umap_degenerate_returns_zeros():
    assert np.allclose(umap_project_2d(np.ones((2, 16))), 0.0)
    assert np.allclose(umap_project_2d(np.ones((5, 16))), 0.0)


@requires_umap
def test_apply_per_model_umap_and_presets():
    samples = []
    mat = _unit_rows(12, 24, seed=4)
    for i, row in enumerate(mat):
        samples.append(
            {
                "model": "m",
                "embedding": row.tolist(),
                "features": {},
            }
        )
    n = apply_per_model_umap(
        samples,
        x_key="umap8_x",
        y_key="umap8_y",
        n_neighbors=8,
        min_dist=0.05,
    )
    assert n == 12
    assert all("umap8_x" in s["features"] for s in samples)

    counts = apply_umap_presets(samples)
    assert counts["umap8"] == 12
    assert counts["umap15"] == 12
    assert all("umap15_x" in s["features"] for s in samples)


def test_merge_axes_and_embedding_metadata():
    base = {"voice_sdr": {"label": "Voice SDR", "unit": "dB", "better": "higher"}}
    merged = merge_axes_with_embedding(
        base, include_embedding_axes=True, include_umap_axes=True
    )
    assert "emb_x" in merged and "umap8_x" in merged and "umap15_y" in merged
    assert "better" not in umap_axes_dict()["umap8_x"]
    assert emb_axes_dict()["emb_x"]["better"] == "near_zero"

    meta = embedding_metadata(
        available=True,
        dim=64,
        model_id="residual_logmel_v1",
        projections=projections_metadata(include_umap=True),
    )
    assert meta["projection"] == "pca"
    assert meta["projections"]["umap8"]["n_neighbors"] == 8
    assert meta["projections"]["umap15"]["n_neighbors"] == 15


def test_reproject_fixture_dict_preserves_metrics():
    """Tiny in-memory reproject: rewrite coords without touching metric keys."""
    samples = []
    mat = _unit_rows(10, 16, seed=7)
    for i, row in enumerate(mat):
        samples.append(
            {
                "model": "unet_snr",
                "tier": "sparse",
                "embedding": row.tolist(),
                "features": {"voice_sdr": 5.0 + i, "band_sdr_gap": 1.0},
            }
        )
    apply_per_model_pca(samples)
    if HAS_UMAP:
        apply_umap_presets(samples)

    before_sdr = [s["features"]["voice_sdr"] for s in samples]
    # Wipe projection coords then re-run (simulates --reproject).
    for s in samples:
        for k in list(s["features"]):
            if k.startswith(("emb_", "umap")):
                del s["features"][k]

    apply_per_model_pca(samples)
    if HAS_UMAP:
        apply_umap_presets(samples)

    assert [s["features"]["voice_sdr"] for s in samples] == before_sdr
    assert all("emb_x" in s["features"] for s in samples)
    if HAS_UMAP:
        assert all("umap8_x" in s["features"] and "umap15_y" in s["features"] for s in samples)
