"""Types for blur / anonymization evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class AnonymizationStages:
    mix: np.ndarray
    isolated_voice: np.ndarray
    blurred_voice: np.ndarray
    background: np.ndarray
    resynthesis: np.ndarray
    sr: int = 16000
    reference_transcript: str | None = None
    reference_speaker_id: str | None = None
    reference_scene_labels: np.ndarray | None = None
    speech_intervals: list[tuple[float, float]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SpeakerPool:
    embeddings: np.ndarray
    labels: list[str]


@dataclass
class ContentScores:
    stage_similarities: dict[str, float]
    stage_transcripts: dict[str, str]
    reference_transcript: str

    def mean_similarity(self) -> float:
        if not self.stage_similarities:
            return float("nan")
        return float(np.mean(list(self.stage_similarities.values())))


@dataclass
class SpeakerScores:
    stage_accuracy: dict[str, float]
    predicted_labels: dict[str, str]

    def mean_accuracy(self) -> float:
        if not self.stage_accuracy:
            return float("nan")
        return float(np.mean(list(self.stage_accuracy.values())))


@dataclass
class SceneScores:
    micro_f1: float
    macro_auprc: float
    micro_auprc: float
    predicted_scores: np.ndarray


@dataclass
class SpeechPresenceScores:
    """Per-stage voice coverage (fraction of true speech time detected)."""

    stage_coverage: dict[str, float]

    def mean_coverage(self) -> float:
        if not self.stage_coverage:
            return float("nan")
        return float(np.mean(list(self.stage_coverage.values())))
