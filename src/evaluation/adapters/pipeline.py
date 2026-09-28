"""Full anonymization pipeline adapter."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.adapters.separator import make_separator
from src.evaluation.blur_evaluation.types import AnonymizationStages
from src.pipeline.orchestrator import anonymize_audio
from src.source_separation.infer import load_unet_checkpoint


def make_anonymizer(
    checkpoint: str | Path,
    *,
    device: str = "auto",
    blur_mode: str = "cascade",
    low_pass_kwargs: dict[str, Any] | None = None,
    mfcc_kwargs: dict[str, Any] | None = None,
) -> Callable[[np.ndarray, int, dict[str, Any]], AnonymizationStages]:
    """Return a callable that runs separation → blur → remix."""
    model, config, dev = load_unet_checkpoint(checkpoint, device=device)

    def anonymize(
        mix: np.ndarray,
        sr: int,
        metadata: dict[str, Any] | None = None,
    ) -> AnonymizationStages:
        result = anonymize_audio(
            mix,
            sr,
            model=model,
            config=config,
            device=dev,
            blur_mode=blur_mode,
            low_pass_kwargs=low_pass_kwargs,
            mfcc_kwargs=mfcc_kwargs,
        )
        meta = dict(metadata or {})
        if "transcript" in meta:
            ref_transcript = meta.get("transcript")
        else:
            ref_transcript = None
        speech_intervals = meta.get("speech_intervals")
        if speech_intervals is not None and not isinstance(speech_intervals, list):
            speech_intervals = None
        return AnonymizationStages(
            mix=np.asarray(mix, dtype=np.float32),
            isolated_voice=result.voice_est,
            blurred_voice=result.blurred_voice,
            background=result.background_est,
            resynthesis=result.anonymized_mix,
            sr=result.sr,
            reference_transcript=ref_transcript,
            reference_speaker_id=meta.get("speaker_id"),
            reference_scene_labels=meta.get("scene_labels"),
            speech_intervals=speech_intervals,
            metadata=meta,
        )

    return anonymize


def make_separator_only(
    checkpoint: str | Path,
    device: str = "auto",
) -> Callable[[np.ndarray, int], np.ndarray]:
    """Convenience re-export for scripts that only need separation."""
    return make_separator(checkpoint, device=device)
