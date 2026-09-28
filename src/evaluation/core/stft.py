"""Self-contained STFT helpers for evaluation (no src.source_separation)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StftParams:
    sr: int = 16000
    n_fft: int = 1024
    hop_length: int = 256
    n_freq_bins: int = 512
    center: bool = True


def _pad_center(y: np.ndarray, n_fft: int, center: bool) -> np.ndarray:
    if not center:
        return y
    pad = n_fft // 2
    return np.pad(y, (pad, pad), mode="reflect")


def stft_complex(y: np.ndarray, params: StftParams) -> np.ndarray:
    """Return complex STFT with shape (n_freq_bins, n_frames)."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if params.center:
        y = _pad_center(y, params.n_fft, params.center)
    window = np.hanning(params.n_fft)
    n_frames = 1 + (len(y) - params.n_fft) // params.hop_length
    if n_frames <= 0:
        n_frames = 1
        y = np.pad(y, (0, params.n_fft - len(y)))
    frames = np.lib.stride_tricks.sliding_window_view(y, params.n_fft)[:: params.hop_length]
    if frames.shape[0] < n_frames:
        pad_frames = n_frames - frames.shape[0]
        frames = np.pad(frames, ((0, pad_frames), (0, 0)), mode="constant")
    spec = np.fft.rfft(frames * window, n=params.n_fft).T
    return spec[: params.n_freq_bins, :].astype(np.complex64)


def istft_complex(spec: np.ndarray, params: StftParams, length: int) -> np.ndarray:
    """Inverse STFT from (n_freq_bins, n_frames) complex spectrogram."""
    n_fft = params.n_fft
    window = np.hanning(n_fft)
    full_bins = n_fft // 2 + 1
    spec_full = np.zeros((full_bins, spec.shape[1]), dtype=np.complex64)
    spec_full[: spec.shape[0], :] = spec
    frames = np.fft.irfft(spec_full, n=n_fft, axis=0).astype(np.float64)
    frames = frames * window[:, np.newaxis]
    hop = params.hop_length
    out_len = hop * (frames.shape[1] - 1) + n_fft
    y = np.zeros(out_len, dtype=np.float64)
    win_sq = np.zeros(out_len, dtype=np.float64)
    for i in range(frames.shape[1]):
        start = i * hop
        y[start : start + n_fft] += frames[:, i]
        win_sq[start : start + n_fft] += window**2
    nz = win_sq > 1e-8
    y[nz] /= win_sq[nz]
    if params.center:
        pad = n_fft // 2
        y = y[pad : pad + length]
    else:
        y = y[:length]
    if len(y) < length:
        y = np.pad(y, (0, length - len(y)))
    return y[:length].astype(np.float32)
