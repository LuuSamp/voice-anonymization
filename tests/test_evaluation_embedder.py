"""Tests for residual log-mel embedder pools and variants."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.core.stft import StftParams
from src.evaluation.features.embedder import (
    ResidualLogMelBandsEmbedder,
    ResidualLogMelEmbedder,
    ResidualLogMelEnergyEmbedder,
    ResidualLogMelStatsEmbedder,
    get_residual_embedder,
    list_residual_embedder_ids,
    log_mel_band_mean_std_pool,
    log_mel_mean_pool,
    log_mel_mean_std_pool,
    log_mel_spectrogram,
    residual_log_energy,
)


def _tone(sr: int = 16000, freq: float = 440.0, seconds: float = 0.5) -> np.ndarray:
    t = np.arange(int(sr * seconds), dtype=np.float64) / sr
    return (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_log_mel_spectrogram_shape():
    y = _tone()
    params = StftParams(sr=16000)
    mel = log_mel_spectrogram(y, params=params, n_mels=64)
    assert mel.ndim == 2
    assert mel.shape[0] == 64
    assert mel.shape[1] >= 1


def test_mean_and_mean_std_pool_dims():
    y = _tone()
    params = StftParams(sr=16000)
    mean = log_mel_mean_pool(y, params=params, n_mels=32)
    stats = log_mel_mean_std_pool(y, params=params, n_mels=32)
    assert mean.shape == (32,)
    assert stats.shape == (64,)
    np.testing.assert_allclose(stats[:32], mean, rtol=1e-6, atol=1e-6)
    assert np.all(stats[32:] >= 0.0)


def test_band_mean_std_pool_layout():
    y = _tone()
    params = StftParams(sr=16000)
    bands = log_mel_band_mean_std_pool(y, params=params, n_mels=64)
    assert bands.shape == (128,)
    with pytest.raises(ValueError):
        log_mel_band_mean_std_pool(y, params=params, n_mels=63)


def test_residual_log_energy_silence_and_signal():
    silent = np.zeros(1600, dtype=np.float32)
    loud = np.ones(1600, dtype=np.float32)
    assert residual_log_energy(silent) < residual_log_energy(loud)


def test_embedder_dims_and_factory():
    ref = _tone(freq=220.0)
    est = _tone(freq=440.0) + 0.05 * np.random.default_rng(0).standard_normal(ref.shape).astype(
        np.float32
    )
    mix = ref + est

    cases = [
        (ResidualLogMelEmbedder(), 64, "residual_logmel_v1"),
        (ResidualLogMelStatsEmbedder(), 128, "residual_logmel_stats_v2"),
        (ResidualLogMelEnergyEmbedder(), 65, "residual_logmel_energy_v2"),
        (ResidualLogMelBandsEmbedder(), 129, "residual_logmel_bands_v2"),
    ]
    for emb, dim, model_id in cases:
        vec = emb.embed(mix=mix, voice_ref=ref, voice_est=est, sr=16000)
        assert vec is not None
        assert len(vec) == dim == emb.dim
        assert emb.model_id == model_id
        # v1 is L2-normalized; v2 variants preserve magnitude.
        norm = float(np.linalg.norm(np.asarray(vec)))
        if model_id == "residual_logmel_v1":
            assert abs(norm - 1.0) < 1e-5
        else:
            assert norm > 1.0

    assert set(list_residual_embedder_ids()) >= {c[2] for c in cases}
    built = get_residual_embedder("residual_logmel_stats_v2")
    assert built.model_id == "residual_logmel_stats_v2"
    with pytest.raises(ValueError):
        get_residual_embedder("not_a_real_embedder")


def test_stats_embedder_differs_from_v1_on_bursty_residual():
    """Std channel should react when residual energy is concentrated in time."""
    sr = 16000
    ref = np.zeros(sr, dtype=np.float32)
    steady = 0.05 * np.ones(sr, dtype=np.float32)
    bursty = np.zeros(sr, dtype=np.float32)
    bursty[sr // 2 : sr // 2 + sr // 20] = 0.5

    v1 = ResidualLogMelEmbedder()
    stats = ResidualLogMelStatsEmbedder()
    mix = np.zeros_like(ref)

    e_steady = np.asarray(stats.embed(mix=mix, voice_ref=ref, voice_est=steady, sr=sr))
    e_bursty = np.asarray(stats.embed(mix=mix, voice_ref=ref, voice_est=bursty, sr=sr))
    # Second half of stats vector is per-mel std over time.
    assert float(np.mean(e_bursty[64:])) > float(np.mean(e_steady[64:]))

    # Sanity: both still produce finite v1 vectors.
    assert all(np.isfinite(v1.embed(mix=mix, voice_ref=ref, voice_est=steady, sr=sr)))
