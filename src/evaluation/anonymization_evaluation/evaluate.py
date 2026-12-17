"""Score mix vs anonymized for the Anonymization tradeoff catalog."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from src.evaluation.anonymization_evaluation.features import (
    labels_to_multihot,
    scene_retention,
    speaker_drop,
)
from src.evaluation.anonymization_evaluation.scene_classes import SONYC_SCENE_CLASS_NAMES
from src.evaluation.blur_evaluation.types import SpeakerPool
from src.evaluation.metrics.classification import macro_auprc
from src.evaluation.metrics.speaker_id import speaker_identification_accuracy
from src.evaluation.metrics.speech_detection import mask_from_intervals, speech_coverage
from src.evaluation.protocols.backends import SceneTagger, SpeakerEmbedder, SpeechDetector


def evaluate_mix_vs_anonymized(
    *,
    mix: np.ndarray,
    anonymized: np.ndarray,
    sr: int,
    reference_speaker_id: str,
    scene_labels: Sequence[str],
    embedder: SpeakerEmbedder,
    pool: SpeakerPool,
    tagger: SceneTagger,
    class_names: Sequence[str] = SONYC_SCENE_CLASS_NAMES,
    detector: SpeechDetector | None = None,
    speech_intervals: list[tuple[float, float]] | None = None,
    frame_hop_s: float = 0.01,
) -> dict[str, float]:
    emb_mix = embedder.embed(mix, sr)
    emb_anon = embedder.embed(anonymized, sr)
    acc_mix = speaker_identification_accuracy(
        emb_mix, pool.embeddings, pool.labels, [reference_speaker_id]
    )
    acc_anon = speaker_identification_accuracy(
        emb_anon, pool.embeddings, pool.labels, [reference_speaker_id]
    )

    ref = labels_to_multihot(scene_labels, class_names).reshape(1, -1)
    scores_mix = np.asarray(tagger.predict_scores(mix, sr), dtype=np.float64).reshape(1, -1)
    scores_anon = np.asarray(tagger.predict_scores(anonymized, sr), dtype=np.float64).reshape(1, -1)
    auprc_mix = float(macro_auprc(ref, scores_mix))
    auprc_anon = float(macro_auprc(ref, scores_anon))

    out: dict[str, float] = {
        "speaker_acc_mix": float(acc_mix),
        "speaker_acc_anon": float(acc_anon),
        "speaker_drop": speaker_drop(acc_mix, acc_anon),
        "scene_macro_auprc_mix": auprc_mix,
        "scene_macro_auprc_anon": auprc_anon,
        "scene_retention": scene_retention(auprc_mix, auprc_anon),
    }

    if detector is not None and speech_intervals:
        n_frames = max(1, int(np.ceil(len(anonymized) / max(sr * frame_hop_s, 1e-12))))
        ref_mask = mask_from_intervals(speech_intervals, n_frames, frame_hop_s)
        pred = mask_from_intervals(detector.detect(anonymized, sr), n_frames, frame_hop_s)
        out["speech_coverage_anon"] = float(speech_coverage(ref_mask, pred))
    else:
        out["speech_coverage_anon"] = float("nan")

    return out
