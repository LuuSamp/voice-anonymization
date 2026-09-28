"""Silero VAD adapter implementing SpeechDetector."""

from __future__ import annotations

from typing import Any

import numpy as np


class SileroSpeechDetector:
    """Voice activity detector backed by Silero VAD.

    Returns ``(start_sec, end_sec)`` intervals. Requires the ``silero-vad`` package.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 100,
        window_size_samples: int = 512,
        speech_pad_ms: int = 30,
        device: str = "cpu",
    ) -> None:
        try:
            from silero_vad import load_silero_vad
        except ImportError as e:
            raise ImportError(
                "SileroSpeechDetector requires the 'silero-vad' package. "
                "Install with: pip install silero-vad"
            ) from e

        self._model = load_silero_vad()
        if device != "cpu":
            self._model = self._model.to(device)
        self._device = device
        self._kwargs: dict[str, Any] = {
            "threshold": threshold,
            "min_speech_duration_ms": min_speech_duration_ms,
            "min_silence_duration_ms": min_silence_duration_ms,
            "window_size_samples": window_size_samples,
            "speech_pad_ms": speech_pad_ms,
        }

    def detect(self, audio: np.ndarray, sr: int) -> list[tuple[float, float]]:
        import torch
        from silero_vad import get_speech_timestamps

        y = np.asarray(audio, dtype=np.float32).reshape(-1)
        if y.size == 0:
            return []

        # Silero expects 8 kHz or 16 kHz.
        target_sr = 16000 if sr >= 16000 else 8000
        if sr != target_sr:
            import librosa

            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr).astype(np.float32)

        wav = torch.from_numpy(y)
        if self._device != "cpu":
            wav = wav.to(self._device)

        timestamps = get_speech_timestamps(
            wav,
            self._model,
            sampling_rate=target_sr,
            return_seconds=False,
            **self._kwargs,
        )
        return [
            (float(ts["start"]) / target_sr, float(ts["end"]) / target_sr)
            for ts in timestamps
        ]
