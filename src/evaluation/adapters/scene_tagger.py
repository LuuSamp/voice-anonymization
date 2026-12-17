"""SONYC-aligned scene taggers implementing SceneTagger."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from src.evaluation.anonymization_evaluation.scene_classes import SONYC_SCENE_CLASS_NAMES


class FixedSceneTagger:
    """Return a constant score vector (tests / dry-run export)."""

    def __init__(self, scores: np.ndarray, *, class_names: Sequence[str] | None = None) -> None:
        self.class_names = tuple(class_names) if class_names is not None else SONYC_SCENE_CLASS_NAMES
        self._scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        if self._scores.shape[0] != len(self.class_names):
            raise ValueError("scores length must match class_names")

    def predict_scores(self, audio: np.ndarray, sr: int) -> np.ndarray:
        del audio, sr
        return self._scores.copy()


class SonycAlignedSceneTagger:
    """Multi-label scene tagger with score dim == len(SONYC_SCENE_CLASS_NAMES).

    Loads a torch checkpoint when available. Until a project checkpoint is
    checked in, construction may raise ``FileNotFoundError``; exporters that
    need real scores must pass ``--scene-checkpoint``. Tests use FixedSceneTagger.
    """

    def __init__(
        self,
        *,
        checkpoint: str | None = None,
        class_names: Sequence[str] | None = None,
        device: str = "cpu",
    ) -> None:
        self.class_names = tuple(class_names) if class_names is not None else SONYC_SCENE_CLASS_NAMES
        self.device = device
        self._checkpoint = checkpoint
        self._model = None
        if checkpoint:
            self._load(checkpoint)

    def _load(self, checkpoint: str) -> None:
        try:
            import torch
        except ImportError as e:
            raise ImportError(
                "SonycAlignedSceneTagger requires torch. Install the project ML deps."
            ) from e
        path = checkpoint
        obj = torch.load(path, map_location=self.device, weights_only=False)
        # Expect either a full nn.Module or a state dict under key ``model``.
        if hasattr(obj, "eval"):
            self._model = obj.eval()
        elif isinstance(obj, dict) and "model" in obj:
            self._model = obj["model"].eval()
        else:
            raise ValueError(f"Unrecognized scene checkpoint format: {path}")

    def predict_scores(self, audio: np.ndarray, sr: int) -> np.ndarray:
        if self._model is None:
            raise RuntimeError(
                "SonycAlignedSceneTagger has no loaded model. "
                "Pass checkpoint=... or use FixedSceneTagger in tests."
            )
        import torch

        y = np.asarray(audio, dtype=np.float32).reshape(-1)
        # Model contract: forward(waveform[batch, samples], sr) -> [batch, n_classes] logits/probs.
        wav = torch.from_numpy(y).unsqueeze(0)
        with torch.no_grad():
            out = self._model(wav, sr)
        scores = np.asarray(out.detach().cpu().numpy(), dtype=np.float64).reshape(-1)
        if scores.shape[0] != len(self.class_names):
            raise ValueError("model output length must match class_names")
        return scores
