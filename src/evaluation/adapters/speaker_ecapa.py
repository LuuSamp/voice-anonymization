"""SpeechBrain ECAPA speaker embedder + fixed test double."""

from __future__ import annotations

import numpy as np


class FixedSpeakerEmbedder:
    def __init__(self, vector: np.ndarray) -> None:
        self._vector = np.asarray(vector, dtype=np.float64).reshape(-1)

    def embed(self, audio: np.ndarray, sr: int) -> np.ndarray:
        del audio, sr
        return self._vector.copy()


class EcapaSpeakerEmbedder:
    """SpeechBrain ``spkrec-ecapa-voxceleb`` wrapper implementing SpeakerEmbedder."""

    def __init__(self, *, savedir: str | None = None, device: str = "cpu") -> None:
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError as e:
            raise ImportError(
                "EcapaSpeakerEmbedder requires speechbrain. "
                "Install with: pip install speechbrain"
            ) from e

        kwargs = {
            "source": "speechbrain/spkrec-ecapa-voxceleb",
            "run_opts": {"device": device},
        }
        if savedir is not None:
            kwargs["savedir"] = savedir
        self._classifier = EncoderClassifier.from_hparams(**kwargs)
        self.device = device

    def embed(self, audio: np.ndarray, sr: int) -> np.ndarray:
        import torch

        y = np.asarray(audio, dtype=np.float32).reshape(-1)
        target_sr = 16000
        if int(sr) != target_sr:
            import librosa

            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        wav = torch.from_numpy(y).unsqueeze(0)
        with torch.no_grad():
            emb = self._classifier.encode_batch(wav)
        return np.asarray(emb.squeeze().detach().cpu().numpy(), dtype=np.float64)
