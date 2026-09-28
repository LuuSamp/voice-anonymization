"""Stub backends for blur evaluation (raise until real models are wired)."""

from __future__ import annotations

import numpy as np

from src.evaluation.protocols.backends import ASRBackend, SceneTagger, SpeakerEmbedder, SpeechDetector


class StubASRBackend:
    def transcribe(self, audio: np.ndarray, sr: int) -> str:
        raise NotImplementedError(
            "ASR backend not configured. Plug in Whisper, Google ASR, or another ASRBackend."
        )


class StubSpeakerEmbedder:
    def embed(self, audio: np.ndarray, sr: int) -> np.ndarray:
        raise NotImplementedError(
            "Speaker embedder not configured. Plug in VggVox, SpeechBrain, or another SpeakerEmbedder."
        )


class StubSceneTagger:
    def predict_scores(self, audio: np.ndarray, sr: int) -> np.ndarray:
        raise NotImplementedError(
            "Scene tagger not configured. Plug in the SONYC baseline or another SceneTagger."
        )


class StubSpeechDetector:
    def detect(self, audio: np.ndarray, sr: int) -> list[tuple[float, float]]:
        raise NotImplementedError(
            "Speech detector not configured. Plug in SileroSpeechDetector or another SpeechDetector."
        )


class FixedSpeechDetector(SpeechDetector):
    """Return fixed intervals (useful for demos and tests)."""

    def __init__(self, intervals: list[tuple[float, float]]) -> None:
        self._intervals = list(intervals)

    def detect(self, audio: np.ndarray, sr: int) -> list[tuple[float, float]]:
        return list(self._intervals)


class FixedASRBackend(ASRBackend):
    """Return a fixed transcript (useful for demos and tests)."""

    def __init__(self, transcript: str) -> None:
        self._transcript = transcript

    def transcribe(self, audio: np.ndarray, sr: int) -> str:
        return self._transcript


class StageFixedASRBackend(ASRBackend):
    """Return stage-specific transcripts for pipeline demos."""

    def __init__(self, transcripts: dict[str, str]) -> None:
        self._transcripts = transcripts
        self._last_stage: str | None = None

    def set_stage(self, stage: str) -> None:
        self._last_stage = stage

    def transcribe(self, audio: np.ndarray, sr: int) -> str:
        if self._last_stage is None:
            return ""
        return self._transcripts.get(self._last_stage, "")
