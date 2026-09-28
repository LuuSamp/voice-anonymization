"""Source separation metrics via mir_eval."""

from __future__ import annotations

import warnings
from typing import Sequence

import mir_eval.separation
import numpy as np

from src.evaluation.core.signals import align


def _bss_eval_sources(
    references: np.ndarray,
    estimates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Call mir_eval BSS; bss_eval_sources is deprecated in 0.8 but still the paper's API."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*bss_eval_sources.*",
            category=FutureWarning,
        )
        sdr, sir, sar, _ = mir_eval.separation.bss_eval_sources(
            references,
            estimates,
            compute_permutation=False,
        )
    return sdr, sir, sar


def bss_metrics(
    references: Sequence[np.ndarray],
    estimates: Sequence[np.ndarray],
) -> dict[str, float]:
    """Compute SDR, SIR, SAR per source and macro-averaged means."""
    if len(references) != len(estimates):
        raise ValueError("references and estimates must have the same length")
    if not references:
        raise ValueError("at least one source is required")

    refs = [np.asarray(r, dtype=np.float64).reshape(-1) for r in references]
    ests = [np.asarray(e, dtype=np.float64).reshape(-1) for e in estimates]
    n_ref = len(refs)
    aligned = align(*refs, *ests)
    refs = list(aligned[:n_ref])
    ests = list(aligned[n_ref:])

    ref_array = np.stack(refs, axis=0)
    est_array = np.stack(ests, axis=0)

    sdr, sir, sar = _bss_eval_sources(ref_array, est_array)

    out: dict[str, float] = {}
    for i, (sdr_i, sir_i, sar_i) in enumerate(zip(sdr, sir, sar, strict=True)):
        out[f"source_{i}_sdr"] = float(sdr_i)
        out[f"source_{i}_sir"] = float(sir_i)
        out[f"source_{i}_sar"] = float(sar_i)
    out["mean_sdr"] = float(np.mean(sdr))
    out["mean_sir"] = float(np.mean(sir))
    out["mean_sar"] = float(np.mean(sar))
    return out


def bss_two_source_voice_background(
    voice_ref: np.ndarray,
    background_ref: np.ndarray,
    voice_est: np.ndarray,
    background_est: np.ndarray,
) -> dict[str, float]:
    """BSS metrics with named voice/background keys."""
    raw = bss_metrics(
        [voice_ref, background_ref],
        [voice_est, background_est],
    )
    return {
        "voice_sdr": raw["source_0_sdr"],
        "voice_sir": raw["source_0_sir"],
        "voice_sar": raw["source_0_sar"],
        "background_sdr": raw["source_1_sdr"],
        "background_sir": raw["source_1_sir"],
        "background_sar": raw["source_1_sar"],
        "mean_sdr": raw["mean_sdr"],
        "mean_sir": raw["mean_sir"],
        "mean_sar": raw["mean_sar"],
    }
