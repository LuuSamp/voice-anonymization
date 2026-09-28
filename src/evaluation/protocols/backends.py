"""Backend protocols for blur evaluation."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class ASRBackend(Protocol):
    def transcribe(self, audio: np.ndarray, sr: int) -> str: ...


class SpeakerEmbedder(Protocol):
    def embed(self, audio: np.ndarray, sr: int) -> np.ndarray: ...


class SceneTagger(Protocol):
    def predict_scores(self, audio: np.ndarray, sr: int) -> np.ndarray: ...


class SpeechDetector(Protocol):
    """Voice activity detector returning ``(start_sec, end_sec)`` intervals."""

    def detect(self, audio: np.ndarray, sr: int) -> list[tuple[float, float]]: ...
