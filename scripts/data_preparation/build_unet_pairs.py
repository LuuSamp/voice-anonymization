#!/usr/bin/env python3
"""Build `mix_wav,voice_wav` pairs for `scripts/source_separation/train_unet.py`.

Supports manifests from:
  - `scripts/data_preparation/generate_soundscapes.py` (preferred: ``jams_path`` column)
  - `scripts/data_preparation/generate_source_count_soundscapes.py`
  - any mix CSV with ``jams_path`` and/or ``segments_json``

Difficulty metadata columns (SNR / source-count) are copied through when present.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _common import ensure_repo_on_path

ensure_repo_on_path()

from src.data_preparation.scaper_mixes import generate_voice_stem_from_jams
from src.data_preparation.scaper_source_count import SPEECH_LABEL
from src.evaluation.adapters.jams_speech import (
    load_speech_intervals,
    speech_intervals_to_json,
)

# Copied into the pairs CSV when present so eval can group without a manual merge.
PASS_THROUGH_FIELDS = [
    "snr_tier",
    "source_count_tier",
    "n_interferers",
    "n_events",
    "snr_min_db",
    "snr_max_db",
    "snr_db_mean",
    "preset",
    "foreground_source",
    "speech_source",
]


def rms_normalize(y: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    rms = np.sqrt(np.mean(y**2) + eps)
    return (y / rms).astype(np.float32)


def load_mono_resampled(path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    y, sr = librosa.load(str(path), sr=None, mono=True)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    return y.astype(np.float32), target_sr


def parse_segments(segments_json: str) -> list[dict]:
    try:
        data = json.loads(segments_json)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid segments_json: {e}") from e
    if not isinstance(data, list):
        raise ValueError("segments_json must decode to a list")
    return data


def build_voice_stem_from_segments(
    *,
    mix_len: int,
    segments: list[dict],
    target_sr: int,
) -> np.ndarray:
    seg_len = target_sr
    stem = np.zeros(mix_len, dtype=np.float32)

    for seg in segments:
        vox_wav = Path(seg["vox_wav"])
        src_start = int(seg["source_start_sample"])
        insert = int(seg["insert_sample"])

        voice, _ = load_mono_resampled(vox_wav, target_sr)
        voice = rms_normalize(voice)

        if len(voice) >= seg_len:
            chunk = voice[src_start : src_start + seg_len]
            if len(chunk) < seg_len:
                pad = np.zeros(seg_len, dtype=np.float32)
                pad[: len(chunk)] = chunk
                chunk = pad
        else:
            chunk = np.zeros(seg_len, dtype=np.float32)
            chunk[: len(voice)] = voice

        chunk = rms_normalize(chunk)

        end = min(mix_len, insert + seg_len)
        if end > insert:
            stem[insert:end] += chunk[: end - insert]

    return stem


def _resolve_voice_labels(
    fieldnames: list[str] | None,
    voice_labels_arg: str | None,
) -> set[str] | None:
    if voice_labels_arg is not None:
        labels = {s.strip() for s in voice_labels_arg.split(",") if s.strip()}
        return labels or None
    if not fieldnames:
        return None
    if "source_count_tier" in fieldnames or "n_interferers" in fieldnames:
        return {SPEECH_LABEL}
    return None


def _passthrough_row(row: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for key in PASS_THROUGH_FIELDS:
        if row.get(key) not in (None, ""):
            out[key] = row[key]
    return out


def _stem_wav_name(mix_path: Path, row_index: int) -> str:
    """Stable unique stem filename (avoids clobbering when tiers share --stems-dir).

    Uses parent dir + mix stem when available (e.g. ``sources_sparse/mix_000000`` →
    ``voice_sources_sparse_mix_000000.wav``). Falls back to row index.
    """
    parent = mix_path.parent.name.strip() or "mix"
    stem = mix_path.stem.strip() or f"row_{row_index:06d}"
    safe_parent = "".join(c if c.isalnum() or c in "-_" else "_" for c in parent)
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)
    return f"voice_{safe_parent}_{safe_stem}.wav"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Convert mixing manifest to unet pair manifest (mix_wav,voice_wav)."
    )
    p.add_argument(
        "--train-manifest",
        type=Path,
        required=True,
        help="manifest CSV from generate_soundscapes.py or generate_source_count_soundscapes.py",
    )
    p.add_argument(
        "--pairs-manifest-out",
        type=Path,
        required=True,
        help="output CSV for train_unet.py / evaluation",
    )
    p.add_argument(
        "--stems-dir",
        type=Path,
        required=True,
        help="where generated voice stems are written",
    )
    p.add_argument("--target-sr", type=int, default=16000)
    p.add_argument("--limit", type=int, default=None, help="optional max rows")
    p.add_argument(
        "--voice-labels",
        type=str,
        default=None,
        help=(
            "Comma-separated Scaper foreground labels to include in the voice stem "
            f"(default: all FG, or '{SPEECH_LABEL}' when source-count columns are present)"
        ),
    )
    args = p.parse_args(argv)

    args.stems_dir.mkdir(parents=True, exist_ok=True)
    args.pairs_manifest_out.parent.mkdir(parents=True, exist_ok=True)

    rows_out: list[dict[str, str]] = []
    n_done = 0
    passthrough_keys: list[str] = []
    voice_labels: set[str] | None = None

    with args.train_manifest.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise SystemExit("Empty manifest")
        has_jams = "jams_path" in reader.fieldnames
        has_segments = "segments_json" in reader.fieldnames
        if not has_jams and not has_segments:
            raise SystemExit("Expected manifest with jams_path and/or segments_json")
        if "mix_wav" not in reader.fieldnames:
            raise SystemExit("Expected manifest with mix_wav column")

        voice_labels = _resolve_voice_labels(list(reader.fieldnames), args.voice_labels)
        passthrough_keys = [k for k in PASS_THROUGH_FIELDS if k in reader.fieldnames]

        for i, row in enumerate(reader):
            if args.limit is not None and n_done >= args.limit:
                break

            mix_path = Path(row["mix_wav"]).expanduser()
            if not mix_path.is_file():
                raise FileNotFoundError(f"Missing mix_wav file: {mix_path}")

            stem_path = args.stems_dir / _stem_wav_name(mix_path, i)
            if has_jams and row.get("jams_path"):
                jams_path = Path(row["jams_path"]).expanduser()
                generate_voice_stem_from_jams(
                    jams_path,
                    stem_path,
                    target_sr=args.target_sr,
                    foreground_labels=voice_labels,
                )
            elif has_segments and row.get("segments_json"):
                mix, _ = load_mono_resampled(mix_path, args.target_sr)
                segments = parse_segments(row["segments_json"])
                stem = build_voice_stem_from_segments(
                    mix_len=len(mix), segments=segments, target_sr=args.target_sr
                )
                sf.write(stem_path, stem, args.target_sr)
            else:
                raise SystemExit(f"Row {i}: missing jams_path and segments_json")

            out_row = {
                "mix_wav": str(mix_path.resolve()),
                "voice_wav": str(stem_path.resolve()),
            }
            out_row.update(_passthrough_row(row))
            if has_jams and row.get("jams_path"):
                jams_resolved = Path(row["jams_path"]).expanduser().resolve()
                out_row["jams_path"] = str(jams_resolved)
                try:
                    intervals = load_speech_intervals(jams_resolved)
                    out_row["speech_intervals"] = speech_intervals_to_json(intervals)
                except (OSError, json.JSONDecodeError, ValueError, KeyError) as e:
                    print(f"Warning: could not load speech intervals from {jams_resolved}: {e}")
            rows_out.append(out_row)
            n_done += 1

    fieldnames = ["mix_wav", "voice_wav"] + [
        k for k in PASS_THROUGH_FIELDS if k in passthrough_keys
    ]
    for extra in ("jams_path", "speech_intervals"):
        if any(extra in row for row in rows_out) and extra not in fieldnames:
            fieldnames.append(extra)
    for row in rows_out:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with args.pairs_manifest_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows_out:
            w.writerow(row)

    print(f"Wrote {n_done} stems to {args.stems_dir}")
    if voice_labels is not None:
        print(f"Voice stem labels: {sorted(voice_labels)}")
    print(f"Wrote pairs manifest: {args.pairs_manifest_out}")


if __name__ == "__main__":
    main()
