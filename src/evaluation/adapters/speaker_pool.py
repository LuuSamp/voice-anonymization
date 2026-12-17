"""Enroll and cache VoxCeleb speaker embedding pools."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from src.evaluation.blur_evaluation.types import SpeakerPool

LoadFn = Callable[..., tuple[np.ndarray, int]]


def save_speaker_pool(path: Path | str, embeddings: np.ndarray, labels: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        embeddings=np.asarray(embeddings, dtype=np.float64),
        labels=np.asarray(list(labels), dtype=object),
    )


def load_speaker_pool(path: Path | str) -> SpeakerPool:
    data = np.load(Path(path), allow_pickle=True)
    labels = [str(x) for x in data["labels"].tolist()]
    return SpeakerPool(embeddings=np.asarray(data["embeddings"], dtype=np.float64), labels=labels)


def enroll_speakers(
    embedder,
    wav_paths_by_label: Mapping[str, Sequence[Path | str]],
    *,
    load_fn: LoadFn | None = None,
    max_utts_per_spk: int = 5,
    sr: int = 16000,
) -> SpeakerPool:
    if load_fn is None:
        from src.evaluation.adapters.audio_io import load_mono

        load_fn = load_mono

    labels: list[str] = []
    rows: list[np.ndarray] = []
    for label in sorted(wav_paths_by_label):
        paths = list(wav_paths_by_label[label])[: max(1, int(max_utts_per_spk))]
        if not paths:
            continue
        embs = []
        for p in paths:
            audio, file_sr = load_fn(p, sr=sr)
            embs.append(np.asarray(embedder.embed(audio, file_sr), dtype=np.float64).reshape(-1))
        mean = np.mean(np.stack(embs, axis=0), axis=0)
        labels.append(label)
        rows.append(mean)
    if not rows:
        return SpeakerPool(embeddings=np.zeros((0, 0), dtype=np.float64), labels=[])
    return SpeakerPool(embeddings=np.stack(rows, axis=0), labels=labels)
