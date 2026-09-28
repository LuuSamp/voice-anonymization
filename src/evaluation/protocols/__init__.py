"""Evaluation backend protocols."""

from src.evaluation.protocols.backends import ASRBackend, SceneTagger, SpeakerEmbedder, SpeechDetector
from src.evaluation.protocols.stubs import (
    FixedASRBackend,
    FixedSpeechDetector,
    StageFixedASRBackend,
    StubASRBackend,
    StubSceneTagger,
    StubSpeakerEmbedder,
    StubSpeechDetector,
)

__all__ = [
    "ASRBackend",
    "FixedASRBackend",
    "FixedSpeechDetector",
    "SceneTagger",
    "SpeakerEmbedder",
    "SpeechDetector",
    "StageFixedASRBackend",
    "StubASRBackend",
    "StubSceneTagger",
    "StubSpeakerEmbedder",
    "StubSpeechDetector",
]
