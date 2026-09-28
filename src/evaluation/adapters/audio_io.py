"""Load mono audio for evaluation adapters."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from src.evaluation.adapters.paths import resolve_manifest_path


def load_mono(path: str | Path, sr: int = 16000, repo_root: Path | None = None) -> tuple[np.ndarray, int]:
    resolved = resolve_manifest_path(path, repo_root=repo_root)
    if not resolved.is_file():
        raise FileNotFoundError(f"Audio file not found: {path} (resolved: {resolved})")

    try:
        y, file_sr = sf.read(str(resolved), dtype="float32", always_2d=False)
    except Exception:
        y, file_sr = librosa.load(str(resolved), sr=None, mono=True)

    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1).astype(np.float32)
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr).astype(np.float32)
    return y, sr
