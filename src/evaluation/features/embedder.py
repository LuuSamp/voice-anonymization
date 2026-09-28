"""Audio embedding extractors for difficulty / comparison catalogs."""

from __future__ import annotations

from typing import Mapping, Protocol, Sequence

import numpy as np

from src.evaluation.core.signals import align
from src.evaluation.core.stft import StftParams, stft_complex
from src.evaluation.features.base import FeatureSpec, SampleFeatures


class Embedder(Protocol):
    """Maps audio (or features) → fixed-dim embedding vector."""

    model_id: str
    dim: int

    def embed(
        self,
        *,
        mix: np.ndarray,
        voice_ref: np.ndarray,
        voice_est: np.ndarray,
        sr: int = 16000,
        metadata: Mapping[str, object] | None = None,
    ) -> list[float] | None: ...


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    *,
    sr: int,
    n_fft: int,
    n_mels: int,
    n_freq_bins: int,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Triangular HTK-style mel filterbank with shape ``(n_mels, n_freq_bins)``."""
    fmax = float(sr / 2.0 if fmax is None else fmax)
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), num=n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    bins = np.clip(bins, 0, n_freq_bins - 1)

    weights = np.zeros((n_mels, n_freq_bins), dtype=np.float64)
    for i in range(n_mels):
        left, center, right = int(bins[i]), int(bins[i + 1]), int(bins[i + 2])
        if center <= left:
            center = min(left + 1, n_freq_bins - 1)
        if right <= center:
            right = min(center + 1, n_freq_bins - 1)
        for j in range(left, center):
            weights[i, j] = (j - left) / float(center - left)
        for j in range(center, right):
            weights[i, j] = (right - j) / float(right - center)
    return weights


def log_mel_spectrogram(
    y: np.ndarray,
    *,
    params: StftParams,
    n_mels: int = 64,
    eps: float = 1e-10,
) -> np.ndarray:
    """Log-mel spectrogram with shape ``(n_mels, n_frames)``."""
    spec = stft_complex(y, params)
    mag = np.abs(spec).astype(np.float64)
    fb = mel_filterbank(
        sr=params.sr,
        n_fft=params.n_fft,
        n_mels=n_mels,
        n_freq_bins=params.n_freq_bins,
    )
    mel = fb @ mag
    return np.log(mel + eps).astype(np.float64)


def log_mel_mean_pool(
    y: np.ndarray,
    *,
    params: StftParams,
    n_mels: int = 64,
    eps: float = 1e-10,
) -> np.ndarray:
    """Log-mel spectrogram mean-pooled over time → length-``n_mels`` vector."""
    log_mel = log_mel_spectrogram(y, params=params, n_mels=n_mels, eps=eps)
    return log_mel.mean(axis=1).astype(np.float64)


def log_mel_mean_std_pool(
    y: np.ndarray,
    *,
    params: StftParams,
    n_mels: int = 64,
    eps: float = 1e-10,
) -> np.ndarray:
    """Concat mean and std over time → length-``2 * n_mels`` vector."""
    log_mel = log_mel_spectrogram(y, params=params, n_mels=n_mels, eps=eps)
    mean = log_mel.mean(axis=1)
    std = log_mel.std(axis=1)
    return np.concatenate([mean, std], axis=0).astype(np.float64)


def log_mel_band_mean_std_pool(
    y: np.ndarray,
    *,
    params: StftParams,
    n_mels: int = 64,
    eps: float = 1e-10,
) -> np.ndarray:
    """Mean+std over time for low/high mel halves → length-``2 * n_mels`` vector.

    Layout: ``[low_mean, low_std, high_mean, high_std]`` each of length ``n_mels // 2``.
    """
    if n_mels < 2 or n_mels % 2 != 0:
        raise ValueError(f"n_mels must be even and >= 2 for band pools; got {n_mels}")
    log_mel = log_mel_spectrogram(y, params=params, n_mels=n_mels, eps=eps)
    half = n_mels // 2
    low = log_mel[:half, :]
    high = log_mel[half:, :]
    parts = [
        low.mean(axis=1),
        low.std(axis=1),
        high.mean(axis=1),
        high.std(axis=1),
    ]
    return np.concatenate(parts, axis=0).astype(np.float64)


def residual_log_energy(y: np.ndarray, *, eps: float = 1e-12) -> float:
    """Scalar ``log(mean(y^2) + eps)`` for residual magnitude."""
    y64 = np.asarray(y, dtype=np.float64).reshape(-1)
    if y64.size == 0:
        return float(np.log(eps))
    return float(np.log(float(np.mean(y64 * y64)) + eps))


def l2_normalize(vec: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        return np.zeros_like(vec, dtype=np.float64)
    return (vec / norm).astype(np.float64)


def _aligned_residual(
    voice_ref: np.ndarray,
    voice_est: np.ndarray,
) -> np.ndarray:
    ref_a, est_a = align(voice_ref, voice_est)
    return (est_a.astype(np.float64) - ref_a.astype(np.float64)).astype(np.float32)


def _stft_params_for_sr(base: StftParams, sr: int) -> StftParams:
    return StftParams(
        sr=sr,
        n_fft=base.n_fft,
        hop_length=base.hop_length,
        n_freq_bins=base.n_freq_bins,
        center=base.center,
    )


class _ResidualEmbedderBase:
    """Shared residual → vector plumbing for log-mel embedders."""

    id: str
    model_id: str
    dim: int
    specs: Sequence[FeatureSpec] = ()

    def __init__(
        self,
        *,
        n_mels: int = 64,
        stft_params: StftParams | None = None,
    ) -> None:
        self.n_mels = int(n_mels)
        self.stft_params = stft_params or StftParams()

    def _vector(self, residual: np.ndarray, *, params: StftParams) -> np.ndarray:
        raise NotImplementedError

    def embed(
        self,
        *,
        mix: np.ndarray,
        voice_ref: np.ndarray,
        voice_est: np.ndarray,
        sr: int = 16000,
        metadata: Mapping[str, object] | None = None,
    ) -> list[float]:
        del mix, metadata
        residual = _aligned_residual(voice_ref, voice_est)
        params = _stft_params_for_sr(self.stft_params, sr)
        vec = self._vector(residual, params=params)
        return np.asarray(vec, dtype=np.float64).tolist()

    def extract(
        self,
        *,
        mix: object,
        voice_ref: object,
        voice_est: object,
        sr: int = 16000,
        metadata: Mapping[str, object] | None = None,
    ) -> SampleFeatures:
        emb = self.embed(
            mix=np.asarray(mix),
            voice_ref=np.asarray(voice_ref),
            voice_est=np.asarray(voice_est),
            sr=sr,
            metadata=metadata,
        )
        return SampleFeatures(features={}, embedding=emb, metadata=dict(metadata or {}))


class ResidualLogMelEmbedder(_ResidualEmbedderBase):
    """Embed separation residual as L2-normalized log-mel mean pool (``residual_logmel_v1``)."""

    id = "embedder_residual_logmel"
    model_id = "residual_logmel_v1"

    def __init__(
        self,
        *,
        n_mels: int = 64,
        stft_params: StftParams | None = None,
    ) -> None:
        super().__init__(n_mels=n_mels, stft_params=stft_params)
        self.dim = int(self.n_mels)

    def _vector(self, residual: np.ndarray, *, params: StftParams) -> np.ndarray:
        vec = log_mel_mean_pool(residual, params=params, n_mels=self.n_mels)
        return l2_normalize(vec)


class ResidualLogMelStatsEmbedder(_ResidualEmbedderBase):
    """Mean + std over time, magnitude preserved (``residual_logmel_stats_v2``).

    Unlike v1, vectors are **not** L2-normalized so PCA can use residual energy
    in the layout. UMAP still uses ``metric=cosine`` (shape-only neighborhoods).
    """

    id = "embedder_residual_logmel_stats"
    model_id = "residual_logmel_stats_v2"

    def __init__(
        self,
        *,
        n_mels: int = 64,
        stft_params: StftParams | None = None,
    ) -> None:
        super().__init__(n_mels=n_mels, stft_params=stft_params)
        self.dim = int(2 * self.n_mels)

    def _vector(self, residual: np.ndarray, *, params: StftParams) -> np.ndarray:
        return log_mel_mean_std_pool(residual, params=params, n_mels=self.n_mels)


class ResidualLogMelEnergyEmbedder(_ResidualEmbedderBase):
    """Mean pool ⊕ log residual energy, magnitude preserved (``residual_logmel_energy_v2``).

    Skips L2 so the energy channel and mel magnitudes stay on a coherent scale
    for PCA (L2(mean)⊕raw energy collapses cosine when energy is near-constant).
    """

    id = "embedder_residual_logmel_energy"
    model_id = "residual_logmel_energy_v2"

    def __init__(
        self,
        *,
        n_mels: int = 64,
        stft_params: StftParams | None = None,
    ) -> None:
        super().__init__(n_mels=n_mels, stft_params=stft_params)
        self.dim = int(self.n_mels + 1)

    def _vector(self, residual: np.ndarray, *, params: StftParams) -> np.ndarray:
        mean = log_mel_mean_pool(residual, params=params, n_mels=self.n_mels)
        energy = residual_log_energy(residual)
        return np.concatenate([mean, np.asarray([energy], dtype=np.float64)], axis=0)


class ResidualLogMelBandsEmbedder(_ResidualEmbedderBase):
    """Low/high mel mean+std (+ log energy), magnitude preserved (``residual_logmel_bands_v2``).

    Spectral layout: ``[low_mean, low_std, high_mean, high_std]`` then one energy scalar.
    """

    id = "embedder_residual_logmel_bands"
    model_id = "residual_logmel_bands_v2"

    def __init__(
        self,
        *,
        n_mels: int = 64,
        stft_params: StftParams | None = None,
        include_energy: bool = True,
    ) -> None:
        super().__init__(n_mels=n_mels, stft_params=stft_params)
        self.include_energy = bool(include_energy)
        self.dim = int(2 * self.n_mels + (1 if self.include_energy else 0))

    def _vector(self, residual: np.ndarray, *, params: StftParams) -> np.ndarray:
        bands = log_mel_band_mean_std_pool(residual, params=params, n_mels=self.n_mels)
        if not self.include_energy:
            return bands
        energy = residual_log_energy(residual)
        return np.concatenate([bands, np.asarray([energy], dtype=np.float64)], axis=0)


# Keep a stable alias: default "v1" class name is the historical API.
DEFAULT_RESIDUAL_EMBEDDER_ID = ResidualLogMelStatsEmbedder.model_id

_RESIDUAL_EMBEDDER_TYPES: dict[str, type] = {
    ResidualLogMelEmbedder.model_id: ResidualLogMelEmbedder,
    ResidualLogMelStatsEmbedder.model_id: ResidualLogMelStatsEmbedder,
    ResidualLogMelEnergyEmbedder.model_id: ResidualLogMelEnergyEmbedder,
    ResidualLogMelBandsEmbedder.model_id: ResidualLogMelBandsEmbedder,
}


def list_residual_embedder_ids() -> list[str]:
    return list(_RESIDUAL_EMBEDDER_TYPES.keys())


def get_residual_embedder(model_id: str, **kwargs: object) -> Embedder:
    """Construct a residual embedder by auditable ``model_id``."""
    try:
        cls = _RESIDUAL_EMBEDDER_TYPES[model_id]
    except KeyError as exc:
        known = ", ".join(list_residual_embedder_ids())
        raise ValueError(f"Unknown residual embedder model_id={model_id!r}; known: {known}") from exc
    return cls(**kwargs)  # type: ignore[misc]


class NoOpEmbedder:
    """Placeholder: always returns ``None`` embedding."""

    id = "embedder_noop"
    model_id = "noop"
    dim = 0
    specs: Sequence[FeatureSpec] = ()

    def embed(
        self,
        *,
        mix: np.ndarray,
        voice_ref: np.ndarray,
        voice_est: np.ndarray,
        sr: int = 16000,
        metadata: Mapping[str, object] | None = None,
    ) -> list[float] | None:
        del mix, voice_ref, voice_est, sr, metadata
        return None

    def extract(
        self,
        *,
        mix: object,
        voice_ref: object,
        voice_est: object,
        sr: int = 16000,
        metadata: Mapping[str, object] | None = None,
    ) -> SampleFeatures:
        del mix, voice_ref, voice_est, sr
        return SampleFeatures(features={}, embedding=None, metadata=dict(metadata or {}))
