"""Band-limited voice SDR (low / high / gap) via STFT frequency masking."""

from __future__ import annotations

import numpy as np

from src.evaluation.core.signals import align, background_from_mix
from src.evaluation.core.stft import StftParams, istft_complex, stft_complex
from src.evaluation.metrics.bss import bss_two_source_voice_background


def _bin_cutoff(cutoff_hz: float, params: StftParams) -> int:
    """First frequency bin index at or above ``cutoff_hz``."""
    freqs = np.fft.rfftfreq(params.n_fft, d=1.0 / params.sr)[: params.n_freq_bins]
    return int(np.searchsorted(freqs, cutoff_hz, side="left"))


def band_limit(
    signal: np.ndarray,
    *,
    cutoff_hz: float,
    band: str,
    params: StftParams | None = None,
) -> np.ndarray:
    """Keep only low or high STFT bins relative to ``cutoff_hz``."""
    if band not in {"low", "high"}:
        raise ValueError("band must be 'low' or 'high'")
    params = params or StftParams()
    y = np.asarray(signal, dtype=np.float32).reshape(-1)
    length = len(y)
    spec = stft_complex(y, params)
    cut = _bin_cutoff(cutoff_hz, params)
    cut = max(0, min(cut, spec.shape[0]))
    masked = np.zeros_like(spec)
    if band == "low":
        masked[:cut, :] = spec[:cut, :]
    else:
        masked[cut:, :] = spec[cut:, :]
    return istft_complex(masked, params, length)


def voice_band_sdr_metrics(
    mix: np.ndarray,
    voice_ref: np.ndarray,
    voice_est: np.ndarray,
    *,
    cutoff_hz: float = 2000.0,
    params: StftParams | None = None,
) -> dict[str, float]:
    """Voice SDR below/above ``cutoff_hz`` and the high−low gap.

    Backgrounds are mix−voice residuals, band-limited the same way as the voice
    stems before BSS.
    """
    params = params or StftParams()
    mix_a, ref_a, est_a = align(mix, voice_ref, voice_est)
    bg_ref = background_from_mix(mix_a, ref_a)
    bg_est = background_from_mix(mix_a, est_a)

    out: dict[str, float] = {}
    for band in ("low", "high"):
        v_ref = band_limit(ref_a, cutoff_hz=cutoff_hz, band=band, params=params)
        v_est = band_limit(est_a, cutoff_hz=cutoff_hz, band=band, params=params)
        b_ref = band_limit(bg_ref, cutoff_hz=cutoff_hz, band=band, params=params)
        b_est = band_limit(bg_est, cutoff_hz=cutoff_hz, band=band, params=params)
        raw = bss_two_source_voice_background(v_ref, b_ref, v_est, b_est)
        out[f"voice_sdr_{band}"] = float(raw["voice_sdr"])
        out[f"voice_sir_{band}"] = float(raw["voice_sir"])

    out["band_sdr_gap"] = float(out["voice_sdr_high"] - out["voice_sdr_low"])
    return out
