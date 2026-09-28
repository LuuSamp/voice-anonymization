"""Source separation evaluation recipe."""

from __future__ import annotations

from typing import Sequence

from src.evaluation.core.signals import background_from_mix
from src.evaluation.core.stats import summarize
from src.evaluation.core.stft import StftParams
from src.evaluation.metrics.bss import bss_two_source_voice_background
from src.evaluation.metrics.ibm import ibm_bss_metrics
from src.evaluation.unet_evaluation.types import (
    SeparationInputs,
    SeparationReport,
    SeparationScores,
)


def _split_metrics(raw: dict[str, float]) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    voice = {k.replace("voice_", ""): v for k, v in raw.items() if k.startswith("voice_")}
    background = {k.replace("background_", ""): v for k, v in raw.items() if k.startswith("background_")}
    mean = {k.replace("mean_", ""): v for k, v in raw.items() if k.startswith("mean_")}
    return voice, background, mean


def evaluate_separation(
    inputs: SeparationInputs,
    *,
    include_ibm: bool = True,
    stft_params: StftParams | None = None,
) -> SeparationScores:
    """Evaluate two-source separation (voice + background)."""
    bg_ref = background_from_mix(inputs.mix, inputs.voice_ref)
    bg_est = background_from_mix(inputs.mix, inputs.voice_est)

    raw = bss_two_source_voice_background(
        inputs.voice_ref,
        bg_ref,
        inputs.voice_est,
        bg_est,
    )
    voice, background, mean = _split_metrics(raw)

    ibm: dict[str, float] | None = None
    if include_ibm:
        ibm = ibm_bss_metrics(inputs.mix, inputs.voice_ref, bg_ref, stft_params)

    return SeparationScores(
        voice=voice,
        background=background,
        mean=mean,
        ibm=ibm,
        metadata=dict(inputs.metadata),
    )


def evaluate_many(
    items: Sequence[SeparationInputs],
    *,
    include_ibm: bool = True,
    stft_params: StftParams | None = None,
    group_by: str | None = "snr_tier",
) -> SeparationReport:
    """Evaluate a batch and summarize metrics."""
    scores = [
        evaluate_separation(item, include_ibm=include_ibm, stft_params=stft_params)
        for item in items
    ]
    rows = [s.flat_dict() | s.metadata for s in scores]
    metric_keys = [
        "voice_sdr",
        "voice_sir",
        "voice_sar",
        "background_sdr",
        "background_sir",
        "background_sar",
        "mean_sdr",
        "mean_sir",
        "mean_sar",
    ]
    if include_ibm:
        metric_keys.extend(["ibm_voice_sdr", "ibm_mean_sdr"])

    summary = summarize(rows, metric_keys)
    group_summaries = None
    if group_by:
        group_summaries = summarize(rows, metric_keys, group_by=group_by)

    return SeparationReport(items=scores, summary=summary, group_summaries=group_summaries)
