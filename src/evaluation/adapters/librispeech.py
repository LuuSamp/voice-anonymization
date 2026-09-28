"""Load raw LibriSpeech utterances with ground-truth transcripts for content eval."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from src.evaluation.blur_evaluation.types import AnonymizationStages
from src.voice_blurring import low_pass_blur, mfcc_inversion_blur


def parse_trans_txt(path: str | Path) -> dict[str, str]:
    """Parse a LibriSpeech ``*.trans.txt`` file into ``utt_id -> transcript``."""
    out: dict[str, str] = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                continue
            utt_id, text = parts
            out[utt_id] = text
    return out


def iter_librispeech_utterances(
    root: str | Path,
    subset: str = "test-clean",
) -> Iterator[dict[str, Any]]:
    """Yield ``{utt_id, path, transcript}`` for each audio file under ``root/subset``."""
    subset_dir = Path(root) / subset
    if not subset_dir.is_dir():
        raise FileNotFoundError(f"LibriSpeech subset not found: {subset_dir}")

    for trans_path in sorted(subset_dir.rglob("*.trans.txt")):
        transcripts = parse_trans_txt(trans_path)
        chapter_dir = trans_path.parent
        for utt_id, text in sorted(transcripts.items()):
            audio_path = None
            for ext in (".flac", ".wav"):
                candidate = chapter_dir / f"{utt_id}{ext}"
                if candidate.is_file():
                    audio_path = candidate
                    break
            if audio_path is None:
                continue
            yield {
                "utt_id": utt_id,
                "path": audio_path.resolve(),
                "transcript": text,
            }


def load_utterance(path: str | Path, sr: int = 16000) -> tuple[np.ndarray, int]:
    """Load a LibriSpeech utterance as mono float32 at ``sr``."""
    y, file_sr = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32), int(sr if sr is not None else file_sr)


def _blur_voice(
    voice: np.ndarray,
    sr: int,
    blur_mode: str,
    *,
    low_pass_kwargs: dict[str, Any] | None = None,
    mfcc_kwargs: dict[str, Any] | None = None,
) -> tuple[np.ndarray, int]:
    low_pass_kwargs = low_pass_kwargs or {}
    mfcc_kwargs = mfcc_kwargs or {}
    mode = blur_mode.lower()
    if mode == "low_pass":
        return low_pass_blur(voice, sr, **low_pass_kwargs)
    if mode == "mfcc":
        return mfcc_inversion_blur(voice, sr, **mfcc_kwargs), sr
    if mode == "cascade":
        y_lp, sr_lp = low_pass_blur(voice, sr, **low_pass_kwargs)
        return mfcc_inversion_blur(y_lp, sr_lp, **mfcc_kwargs), sr_lp
    raise ValueError("blur_mode must be one of: cascade, low_pass, mfcc")


def stages_from_raw_utterance(
    audio: np.ndarray,
    sr: int,
    transcript: str,
    *,
    blur_mode: str = "cascade",
    low_pass_kwargs: dict[str, Any] | None = None,
    mfcc_kwargs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> AnonymizationStages:
    """Build anonymization stages from clean speech (no separation / remix)."""
    raw = np.asarray(audio, dtype=np.float32).reshape(-1)
    blurred, sr_blur = _blur_voice(
        raw,
        sr,
        blur_mode,
        low_pass_kwargs=low_pass_kwargs,
        mfcc_kwargs=mfcc_kwargs,
    )
    if sr_blur != sr:
        blurred = librosa.resample(
            np.asarray(blurred, dtype=np.float32),
            orig_sr=sr_blur,
            target_sr=sr,
        ).astype(np.float32)
        sr_blur = sr

    n = max(len(raw), len(blurred))
    if len(raw) < n:
        pad = np.zeros(n, dtype=np.float32)
        pad[: len(raw)] = raw
        raw = pad
    if len(blurred) < n:
        pad = np.zeros(n, dtype=np.float32)
        pad[: len(blurred)] = blurred
        blurred = pad

    background = np.zeros(n, dtype=np.float32)
    meta = dict(metadata or {})
    meta.setdefault("blur_mode", blur_mode)

    return AnonymizationStages(
        mix=raw,
        isolated_voice=raw.copy(),
        blurred_voice=blurred,
        background=background,
        resynthesis=blurred.copy(),
        sr=sr_blur,
        reference_transcript=transcript,
        metadata=meta,
    )
