"""Manifest CSV helpers for this repository."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.data_preparation.scaper_mixes import SNR_TIERS
from src.data_preparation.scaper_source_count import SOURCE_COUNT_TIERS
from src.evaluation.adapters.audio_io import load_mono
from src.evaluation.adapters.paths import (
    find_repo_root,
    normalize_row_paths,
    resolve_manifest_path,
    row_paths_exist,
)
from src.evaluation.unet_evaluation.types import SeparationInputs

__all__ = [
    "find_repo_root",
    "load_csv",
    "normalize_row_paths",
    "parse_speaker_id_from_path",
    "parse_snr_tier",
    "parse_source_count_tier",
    "resolve_manifest_path",
    "row_metadata",
    "row_paths_exist",
    "row_to_separation_inputs",
]


def load_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_snr_tier(row: dict[str, str]) -> str | None:
    """Map manifest SNR columns to low/medium/high tier label."""
    for key in ("snr_tier",):
        if row.get(key):
            return row[key].strip().lower()

    try:
        snr_mean = float(row.get("snr_db_mean") or "")
    except ValueError:
        snr_mean = float("nan")

    if not np.isnan(snr_mean):
        for tier, (lo, hi) in SNR_TIERS.items():
            if lo <= snr_mean < hi or (tier == "high" and snr_mean >= lo):
                return tier

    try:
        snr_min = float(row.get("snr_min_db") or "")
        snr_max = float(row.get("snr_max_db") or "")
    except ValueError:
        return None

    mid = 0.5 * (snr_min + snr_max)
    for tier, (lo, hi) in SNR_TIERS.items():
        if lo <= mid < hi or (tier == "high" and mid >= lo):
            return tier
    return None


def parse_source_count_tier(row: dict[str, str]) -> str | None:
    """Map manifest source-count columns to sparse/moderate/dense tier label."""
    if row.get("source_count_tier"):
        return row["source_count_tier"].strip().lower()

    raw = row.get("n_interferers")
    if raw in (None, ""):
        return None
    try:
        n = int(raw)
    except ValueError:
        return None
    for tier, count in SOURCE_COUNT_TIERS.items():
        if count == n:
            return tier
    return None


def parse_speaker_id_from_path(foreground_source: str) -> str | None:
    """Extract VoxCeleb speaker ID from a foreground path."""
    if not foreground_source:
        return None
    parts = Path(foreground_source).parts
    for part in parts:
        if part.startswith("id") and len(part) > 2:
            return part
    return None


def row_metadata(row: dict[str, str]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if tier := parse_snr_tier(row):
        meta["snr_tier"] = tier
    if sc_tier := parse_source_count_tier(row):
        meta["source_count_tier"] = sc_tier
    if row.get("n_interferers") not in (None, ""):
        try:
            meta["n_interferers"] = int(row["n_interferers"])
        except ValueError:
            meta["n_interferers"] = row["n_interferers"]
    for key in (
        "preset",
        "mix_wav",
        "voice_wav",
        "foreground_source",
        "speech_source",
    ):
        if row.get(key):
            meta[key] = row[key]
    if row.get("transcript"):
        meta["transcript"] = row["transcript"]
    speech_path = row.get("speech_source") or row.get("foreground_source", "")
    if spk := parse_speaker_id_from_path(speech_path):
        meta["speaker_id"] = spk

    from src.evaluation.adapters.jams_speech import resolve_speech_intervals_for_row

    if row.get("jams_path"):
        meta["jams_path"] = row["jams_path"]
    intervals = resolve_speech_intervals_for_row(row)
    if intervals is not None:
        meta["speech_intervals"] = intervals
    return meta


def row_to_separation_inputs(
    row: dict[str, str],
    voice_est: np.ndarray,
    *,
    load_audio_fn: Callable[[str], tuple[np.ndarray, int]] | None = None,
    sr: int = 16000,
    repo_root: Path | None = None,
) -> SeparationInputs:
    """Build SeparationInputs from a manifest row and a voice estimate."""
    row = normalize_row_paths(row, repo_root=repo_root)
    loader = load_audio_fn or (lambda p: load_mono(p, sr=sr, repo_root=repo_root))
    mix, mix_sr = loader(row["mix_wav"])
    voice_ref, _ = loader(row["voice_wav"])
    if mix_sr != sr:
        sr = mix_sr
    return SeparationInputs(
        mix=mix,
        voice_ref=voice_ref,
        voice_est=np.asarray(voice_est, dtype=np.float32),
        sr=sr,
        metadata=row_metadata(row),
    )
