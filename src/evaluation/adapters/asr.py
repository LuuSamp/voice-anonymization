"""Google ASR adapter implementing ASRBackend (Cohen–Hadria cite [16])."""

from __future__ import annotations

import io
import os
from typing import Any

import numpy as np


class GoogleASRBackend:
    """SpeechRecognition ``recognize_google`` wrapper.

    Optional API key via constructor or ``GOOGLE_SPEECH_API_KEY`` env var.
    Returns an empty string when recognition fails / no speech is detected.
    """

    def __init__(
        self,
        *,
        language: str = "en-US",
        api_key: str | None = None,
        target_sr: int = 16000,
    ) -> None:
        try:
            import speech_recognition  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "GoogleASRBackend requires the 'SpeechRecognition' package. "
                "Install with: pip install SpeechRecognition"
            ) from e

        self.language = language
        self.api_key = api_key if api_key is not None else os.environ.get("GOOGLE_SPEECH_API_KEY")
        self.target_sr = int(target_sr)

    def transcribe(self, audio: np.ndarray, sr: int) -> str:
        import speech_recognition as sr_mod

        y = np.asarray(audio, dtype=np.float32).reshape(-1)
        if y.size == 0:
            return ""

        if sr != self.target_sr:
            import librosa

            y = librosa.resample(y, orig_sr=sr, target_sr=self.target_sr).astype(np.float32)
            sr = self.target_sr

        pcm = np.clip(y, -1.0, 1.0)
        pcm16 = (pcm * 32767.0).astype(np.int16)
        wav_bytes = _pcm16_to_wav_bytes(pcm16, sr)

        recognizer = sr_mod.Recognizer()
        with sr_mod.AudioFile(io.BytesIO(wav_bytes)) as source:
            audio_data = recognizer.record(source)

        kwargs: dict[str, Any] = {"language": self.language}
        if self.api_key:
            kwargs["key"] = self.api_key

        try:
            return str(recognizer.recognize_google(audio_data, **kwargs))
        except sr_mod.UnknownValueError:
            return ""
        except sr_mod.RequestError:
            return ""


def _pcm16_to_wav_bytes(pcm16: np.ndarray, sr: int) -> bytes:
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()
