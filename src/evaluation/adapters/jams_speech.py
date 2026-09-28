"""Load Scaper speech event intervals from JAMS for speech-presence eval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SPEECH_LABEL = "speech"


def resolve_jams_path(mix_wav: str | Path) -> Path | None:
    """Map ``.../mix_XXXXXX.wav`` to sibling ``.../jams/mix_XXXXXX.jams`` if present."""
    mix_path = Path(mix_wav)
    candidate = mix_path.parent / "jams" / f"{mix_path.stem}.jams"
    if candidate.is_file():
        return candidate.resolve()
    # Some layouts put wav and jams in the same directory.
    sibling = mix_path.with_suffix(".jams")
    if sibling.is_file():
        return sibling.resolve()
    return None


def load_speech_intervals(
    jams_path: str | Path,
    *,
    speech_label: str = SPEECH_LABEL,
) -> list[tuple[float, float]]:
    """Return ``(start_sec, end_sec)`` for Scaper foreground speech events."""
    path = Path(jams_path)
    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    intervals: list[tuple[float, float]] = []
    for ann in data.get("annotations", []):
        if ann.get("namespace") != "scaper":
            continue
        for obs in ann.get("data", []):
            value = obs.get("value") or {}
            if not isinstance(value, dict):
                continue
            if value.get("role") != "foreground":
                continue
            if value.get("label") != speech_label:
                continue
            start = float(obs.get("time", 0.0))
            duration = float(obs.get("duration", 0.0))
            if duration <= 0:
                continue
            intervals.append((start, start + duration))
    intervals.sort(key=lambda x: x[0])
    return intervals


def parse_speech_intervals_json(raw: str | None) -> list[tuple[float, float]] | None:
    """Parse a manifest ``speech_intervals`` JSON column: ``[[start, end], ...]``."""
    if raw in (None, ""):
        return None
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("speech_intervals must be a JSON list of [start, end] pairs")
    out: list[tuple[float, float]] = []
    for item in data:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"invalid speech interval entry: {item!r}")
        start, end = float(item[0]), float(item[1])
        if end > start:
            out.append((start, end))
    return out


def speech_intervals_to_json(intervals: list[tuple[float, float]]) -> str:
    """Serialize intervals for a CSV cell."""
    return json.dumps([[float(s), float(e)] for s, e in intervals])


def resolve_speech_intervals_for_row(
    row: dict[str, Any],
    *,
    repo_root: Path | None = None,
) -> list[tuple[float, float]] | None:
    """Prefer manifest column; otherwise load from ``jams_path`` or sibling of ``mix_wav``."""
    from src.evaluation.adapters.paths import resolve_manifest_path

    parsed = parse_speech_intervals_json(row.get("speech_intervals"))
    if parsed is not None:
        return parsed

    jams_raw = row.get("jams_path")
    jams_path: Path | None = None
    if jams_raw:
        jams_path = Path(jams_raw)
        if not jams_path.is_file():
            jams_path = resolve_manifest_path(jams_raw, repo_root=repo_root)
            if not jams_path.is_file():
                jams_path = None

    if jams_path is None and row.get("mix_wav"):
        mix = resolve_manifest_path(row["mix_wav"], repo_root=repo_root)
        jams_path = resolve_jams_path(mix)

    if jams_path is None or not jams_path.is_file():
        return None
    return load_speech_intervals(jams_path)
