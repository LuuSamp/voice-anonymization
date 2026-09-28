"""Ideal binary mask oracle (Cohen-Hadria et al., 2019, §3.2)."""

from __future__ import annotations

import numpy as np

from src.evaluation.core.signals import align
from src.evaluation.core.stft import StftParams, istft_complex, stft_complex
from src.evaluation.metrics.bss import bss_two_source_voice_background


def ideal_binary_mask_estimates(
    mix: np.ndarray,
    source_ref: np.ndarray,
    interference_ref: np.ndarray,
    params: StftParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Oracle voice + background estimates via ideal binary mask."""
    mix_a, src_a, int_a = align(mix, source_ref, interference_ref)
    length = len(mix_a)

    mix_spec = stft_complex(mix_a, params)
    src_spec = stft_complex(src_a, params)
    int_spec = stft_complex(int_a, params)

    src_mag = np.abs(src_spec)
    int_mag = np.abs(int_spec)
    mask = (src_mag >= int_mag).astype(np.float32)

    mix_phase = np.angle(mix_spec)
    voice_spec = mask * np.abs(mix_spec) * np.exp(1j * mix_phase)
    bg_spec = (1.0 - mask) * np.abs(mix_spec) * np.exp(1j * mix_phase)

    voice_est = istft_complex(voice_spec.astype(np.complex64), params, length)
    bg_est = istft_complex(bg_spec.astype(np.complex64), params, length)
    return voice_est, bg_est


def ibm_bss_metrics(
    mix: np.ndarray,
    voice_ref: np.ndarray,
    background_ref: np.ndarray,
    params: StftParams | None = None,
) -> dict[str, float]:
    """IBM estimates followed by BSS metrics (oracle upper bound)."""
    params = params or StftParams()
    voice_ibm, bg_ibm = ideal_binary_mask_estimates(mix, voice_ref, background_ref, params)
    metrics = bss_two_source_voice_background(voice_ref, background_ref, voice_ibm, bg_ibm)
    return {f"ibm_{k}": v for k, v in metrics.items()}
