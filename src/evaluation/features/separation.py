"""Separation feature extractor: BSS + band SDR (+ optional IBM gap / centroid)."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from src.evaluation.core.signals import background_from_mix
from src.evaluation.core.stft import StftParams, stft_complex
from src.evaluation.features.base import FeatureSpec, SampleFeatures
from src.evaluation.features.embedder import Embedder
from src.evaluation.metrics.band_sdr import voice_band_sdr_metrics
from src.evaluation.metrics.bss import bss_two_source_voice_background
from src.evaluation.metrics.ibm import ibm_bss_metrics


def _spectral_centroid_hz(y: np.ndarray, params: StftParams) -> float:
    """Energy-weighted mean frequency (Hz) over the STFT magnitude."""
    spec = stft_complex(y, params)
    mag = np.abs(spec).astype(np.float64)
    freqs = np.fft.rfftfreq(params.n_fft, d=1.0 / params.sr)[: params.n_freq_bins]
    weights = mag.sum(axis=1)
    total = float(weights.sum())
    if total <= 1e-12:
        return 0.0
    return float(np.dot(freqs, weights) / total)


class SeparationFeatureExtractor:
    """Wraps BSS + band_sdr into a flat ``features`` dict for Difficulty export."""

    id = "separation"
    specs: Sequence[FeatureSpec] = (
        FeatureSpec("voice_sdr", "Voice SDR", unit="dB", better="higher"),
        FeatureSpec("voice_sir", "Voice SIR", unit="dB", better="higher"),
        FeatureSpec("voice_sar", "Voice SAR", unit="dB", better="higher"),
        FeatureSpec("voice_sdr_low", "Voice SDR (low band)", unit="dB", better="higher"),
        FeatureSpec("voice_sdr_high", "Voice SDR (high band)", unit="dB", better="higher"),
        FeatureSpec("band_sdr_gap", "Band SDR gap (H−L)", unit="dB", better="near_zero"),
        FeatureSpec("ibm_gap_voice_sdr", "IBM − voice SDR", unit="dB", better="lower"),
        FeatureSpec("centroid_shift_hz", "Centroid shift (est−ref)", unit="Hz", better="near_zero"),
    )

    def __init__(
        self,
        *,
        cutoff_hz: float = 2000.0,
        include_ibm_gap: bool = True,
        include_centroid: bool = True,
        stft_params: StftParams | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.cutoff_hz = cutoff_hz
        self.include_ibm_gap = include_ibm_gap
        self.include_centroid = include_centroid
        self.stft_params = stft_params or StftParams()
        self.embedder = embedder

    def extract(
        self,
        *,
        mix: object,
        voice_ref: object,
        voice_est: object,
        sr: int = 16000,
        metadata: Mapping[str, object] | None = None,
    ) -> SampleFeatures:
        mix_a = np.asarray(mix, dtype=np.float32).reshape(-1)
        ref_a = np.asarray(voice_ref, dtype=np.float32).reshape(-1)
        est_a = np.asarray(voice_est, dtype=np.float32).reshape(-1)
        params = StftParams(
            sr=sr,
            n_fft=self.stft_params.n_fft,
            hop_length=self.stft_params.hop_length,
            n_freq_bins=self.stft_params.n_freq_bins,
            center=self.stft_params.center,
        )

        bg_ref = background_from_mix(mix_a, ref_a)
        bg_est = background_from_mix(mix_a, est_a)
        bss = bss_two_source_voice_background(ref_a, bg_ref, est_a, bg_est)
        band = voice_band_sdr_metrics(
            mix_a, ref_a, est_a, cutoff_hz=self.cutoff_hz, params=params
        )

        features: dict[str, float] = {
            "voice_sdr": float(bss["voice_sdr"]),
            "voice_sir": float(bss["voice_sir"]),
            "voice_sar": float(bss["voice_sar"]),
            "voice_sdr_low": float(band["voice_sdr_low"]),
            "voice_sdr_high": float(band["voice_sdr_high"]),
            "band_sdr_gap": float(band["band_sdr_gap"]),
        }

        if self.include_ibm_gap:
            ibm = ibm_bss_metrics(mix_a, ref_a, bg_ref, params)
            features["ibm_gap_voice_sdr"] = float(ibm["ibm_voice_sdr"] - features["voice_sdr"])

        if self.include_centroid:
            c_ref = _spectral_centroid_hz(ref_a, params)
            c_est = _spectral_centroid_hz(est_a, params)
            features["centroid_shift_hz"] = float(c_est - c_ref)

        embedding: list[float] | None = None
        if self.embedder is not None:
            embedding = self.embedder.embed(
                mix=mix_a,
                voice_ref=ref_a,
                voice_est=est_a,
                sr=sr,
                metadata=metadata,
            )

        return SampleFeatures(
            features=features,
            embedding=embedding,
            metadata=dict(metadata or {}),
        )
