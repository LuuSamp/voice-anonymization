"""Blur / anonymization evaluation recipe."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from src.evaluation.blur_evaluation.types import (
    AnonymizationStages,
    ContentScores,
    SceneScores,
    SpeakerPool,
    SpeakerScores,
    SpeechPresenceScores,
)
from src.evaluation.metrics.classification import macro_auprc, micro_auprc, micro_f1
from src.evaluation.metrics.speaker_id import nearest_neighbor_labels, speaker_identification_accuracy
from src.evaluation.metrics.speech_detection import mask_from_intervals, speech_coverage
from src.evaluation.metrics.text import transcript_similarity
from src.evaluation.protocols.backends import ASRBackend, SceneTagger, SpeakerEmbedder, SpeechDetector

STAGE_NAMES = ("mix", "isolated_voice", "blurred_voice", "background", "resynthesis")


def _stage_audio(stages: AnonymizationStages, stage: str) -> np.ndarray:
    mapping = {
        "mix": stages.mix,
        "isolated_voice": stages.isolated_voice,
        "blurred_voice": stages.blurred_voice,
        "background": stages.background,
        "resynthesis": stages.resynthesis,
    }
    if stage not in mapping:
        raise ValueError(f"unknown stage {stage!r}")
    return mapping[stage]


class _StageASRWrapper:
    """Calls a backend after tagging the current pipeline stage."""

    def __init__(self, backend: ASRBackend, stage: str) -> None:
        self._backend = backend
        self._stage = stage
        if hasattr(backend, "set_stage"):
            backend.set_stage(stage)

    def transcribe(self, audio: np.ndarray, sr: int) -> str:
        return self._backend.transcribe(audio, sr)


def evaluate_content(
    stages: AnonymizationStages,
    asr: ASRBackend,
    *,
    stage_names: Sequence[str] = ("mix", "isolated_voice", "blurred_voice", "resynthesis"),
) -> ContentScores:
    """Transcribe pipeline stages and compare to reference text."""
    if not stages.reference_transcript:
        raise ValueError("reference_transcript is required for content evaluation")

    similarities: dict[str, float] = {}
    transcripts: dict[str, str] = {}
    ref = stages.reference_transcript

    for stage in stage_names:
        wrapper = _StageASRWrapper(asr, stage)
        audio = _stage_audio(stages, stage)
        hyp = wrapper.transcribe(audio, stages.sr)
        transcripts[stage] = hyp
        similarities[stage] = transcript_similarity(ref, hyp)

    return ContentScores(
        stage_similarities=similarities,
        stage_transcripts=transcripts,
        reference_transcript=ref,
    )


def evaluate_speaker(
    stages: AnonymizationStages,
    embedder: SpeakerEmbedder,
    pool: SpeakerPool,
    *,
    stage_names: Sequence[str] = ("mix", "isolated_voice", "blurred_voice", "resynthesis"),
) -> SpeakerScores:
    """Speaker identification accuracy per pipeline stage."""
    if not stages.reference_speaker_id:
        raise ValueError("reference_speaker_id is required for speaker evaluation")

    stage_accuracy: dict[str, float] = {}
    predicted: dict[str, str] = {}

    for stage in stage_names:
        audio = _stage_audio(stages, stage)
        emb = embedder.embed(audio, stages.sr)
        pred = nearest_neighbor_labels(emb, pool.embeddings, pool.labels)[0]
        predicted[stage] = pred
        acc = speaker_identification_accuracy(
            emb,
            pool.embeddings,
            pool.labels,
            [stages.reference_speaker_id],
        )
        stage_accuracy[stage] = acc

    return SpeakerScores(stage_accuracy=stage_accuracy, predicted_labels=predicted)


def evaluate_scene(
    stages: AnonymizationStages,
    tagger: SceneTagger,
    class_names: Sequence[str],
    *,
    stage: str = "resynthesis",
) -> SceneScores:
    """Urban sound tagging metrics on a pipeline stage."""
    if stages.reference_scene_labels is None:
        raise ValueError("reference_scene_labels is required for scene evaluation")

    audio = _stage_audio(stages, stage)
    scores = tagger.predict_scores(audio, stages.sr)
    scores = np.asarray(scores, dtype=np.float64).reshape(1, -1)
    labels = np.asarray(stages.reference_scene_labels, dtype=np.float64).reshape(1, -1)

    if scores.shape[1] != len(class_names):
        raise ValueError("predicted score length must match class_names")
    if labels.shape[1] != len(class_names):
        raise ValueError("reference_scene_labels length must match class_names")

    return SceneScores(
        micro_f1=micro_f1(labels, scores),
        macro_auprc=macro_auprc(labels, scores),
        micro_auprc=micro_auprc(labels, scores),
        predicted_scores=scores.reshape(-1),
    )


def evaluate_speech_presence(
    stages: AnonymizationStages,
    detector: SpeechDetector,
    *,
    stage_names: Sequence[str] = ("blurred_voice", "resynthesis"),
    frame_hop_s: float = 0.01,
) -> SpeechPresenceScores:
    """Voice coverage: fraction of reference speech time detected by ``detector``."""
    if not stages.speech_intervals:
        raise ValueError("speech_intervals is required for speech-presence evaluation")

    stage_coverage: dict[str, float] = {}
    for stage in stage_names:
        audio = _stage_audio(stages, stage)
        n_frames = max(1, int(np.ceil(len(audio) / max(stages.sr * frame_hop_s, 1e-12))))
        ref_mask = mask_from_intervals(stages.speech_intervals, n_frames, frame_hop_s)
        pred_intervals = detector.detect(audio, stages.sr)
        pred_mask = mask_from_intervals(pred_intervals, n_frames, frame_hop_s)
        stage_coverage[stage] = speech_coverage(ref_mask, pred_mask)

    return SpeechPresenceScores(stage_coverage=stage_coverage)
