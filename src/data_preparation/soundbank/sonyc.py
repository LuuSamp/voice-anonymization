"""SONYC-UST → Scaper soundbank adapter (background bed or foreground interferers)."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from src.data_preparation.soundbank.base import BuildResult, Role, populate_label_dir, role_dir

# Soundbank copies are named {original_stem}_{index:04d}.wav (see populate_label_dir).
_SOUNDBANK_INDEX_SUFFIX = re.compile(r"^(.+)_\d{4}$")
# DCASE UST presence columns: "1_engine_presence", "5-3_siren_presence", "1-X_engine-of-uncertain-size_presence"
_PRESENCE_COL = re.compile(r"^(\d+)(?:-([0-9A-Za-z]+))?_(.+)_presence$")
_DEFAULT_PRESENCE_THRESHOLD = 0.5


def resolve_sonyc_wav(dataset_root: Path, split: str, audio_filename: str) -> Path:
    if split == "train":
        return dataset_root / "audio-dev" / "train" / audio_filename
    if split == "validate":
        return dataset_root / "audio-dev" / "validate" / audio_filename
    if split == "test":
        return dataset_root / "audio-eval" / audio_filename
    raise ValueError(f"Unknown SONYC split: {split!r}")


def load_unique_sonyc_files(
    annotations_path: Path, split_filter: str
) -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    with annotations_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            split = row["split"].strip()
            if split != split_filter:
                continue
            fn = row["audio_filename"].strip()
            seen.add((split, fn))
    return sorted(seen)


@dataclass
class SonycAdapter:
    dataset_root: Path
    annotations_path: Path
    split: str = "train"

    def build(
        self,
        out_root: Path,
        role: Role,
        label: str,
        *,
        use_symlinks: bool = True,
    ) -> BuildResult:
        if role not in ("background", "foreground"):
            raise ValueError(f"SONYC adapter does not support role={role!r}")

        rows = load_unique_sonyc_files(self.annotations_path, self.split)
        wavs: list[Path] = []
        for split, fn in rows:
            path = resolve_sonyc_wav(self.dataset_root, split, fn)
            if path.is_file():
                wavs.append(path)

        if not wavs:
            raise FileNotFoundError(
                f"No SONYC WAVs found for split={self.split!r} under {self.dataset_root}"
            )

        label_dir = role_dir(out_root, role, label)
        sources = populate_label_dir(wavs, label_dir, use_symlinks=use_symlinks)
        return BuildResult(
            role=role,
            label=label,
            label_dir=label_dir,
            n_files=len(sources),
            source_paths=sources,
        )


def sonyc_filename_from_soundbank_path(path: str | Path) -> str:
    """Map a soundbank WAV path back to the original SONYC ``audio_filename``.

    Prefers following a symlink to the dataset file. Otherwise strips the
    ``_{index:04d}`` suffix added by ``populate_label_dir``.
    """
    p = Path(path)
    try:
        if p.exists() or p.is_symlink():
            resolved = p.resolve()
            if resolved.name and not _SOUNDBANK_INDEX_SUFFIX.match(resolved.stem):
                return resolved.name
    except OSError:
        pass

    match = _SOUNDBANK_INDEX_SUFFIX.match(p.stem)
    if match:
        return f"{match.group(1)}{p.suffix or '.wav'}"
    return p.name


def _parse_presence_column(column: str) -> tuple[str, bool, str] | None:
    """Return ``(family_id, is_fine, human_name)`` or None if not a presence column."""
    match = _PRESENCE_COL.match(column.strip())
    if match is None:
        return None
    family_id, sub, name = match.group(1), match.group(2), match.group(3)
    return family_id, sub is not None, name


def _column_present(values: list[float], threshold: float) -> bool:
    if not values:
        return False
    return (sum(values) / len(values)) >= threshold


def _select_display_labels(
    present_fine: dict[str, list[str]],
    present_coarse: dict[str, str],
) -> list[str]:
    """Prefer fine names for a family; otherwise fall back to the coarse name."""
    families = sorted(set(present_fine) | set(present_coarse), key=lambda x: int(x))
    labels: list[str] = []
    seen: set[str] = set()
    for family in families:
        chosen = present_fine.get(family) or (
            [present_coarse[family]] if family in present_coarse else []
        )
        for name in chosen:
            if name not in seen:
                seen.add(name)
                labels.append(name)
    return labels


def labels_from_annotation_rows(
    rows: list[dict[str, str]],
    *,
    threshold: float = _DEFAULT_PRESENCE_THRESHOLD,
) -> list[str]:
    """Aggregate multi-annotator presence columns into human-readable tags."""
    numeric: dict[str, list[float]] = defaultdict(list)
    parsed: dict[str, tuple[str, bool, str]] = {}
    for row in rows:
        for column, raw in row.items():
            spec = parsed.get(column)
            if spec is None:
                parsed_col = _parse_presence_column(column)
                if parsed_col is None:
                    continue
                parsed[column] = parsed_col
                spec = parsed_col
            text = str(raw).strip()
            if text in ("", "-1"):
                continue
            try:
                value = float(text)
            except ValueError:
                continue
            if value < 0:
                continue
            numeric[column].append(value)

    present_fine: dict[str, list[str]] = defaultdict(list)
    present_coarse: dict[str, str] = {}
    for column, spec in parsed.items():
        if not _column_present(numeric.get(column, []), threshold):
            continue
        family_id, is_fine, name = spec
        if is_fine:
            if name not in present_fine[family_id]:
                present_fine[family_id].append(name)
        else:
            present_coarse[family_id] = name
    return _select_display_labels(present_fine, present_coarse)


class SonycPresenceIndex:
    """Lookup UST tags by original SONYC ``audio_filename``."""

    def __init__(self, labels_by_file: dict[str, list[str]]):
        self._labels_by_file = labels_by_file

    @classmethod
    def from_annotations(
        cls,
        annotations_path: str | Path,
        *,
        threshold: float = _DEFAULT_PRESENCE_THRESHOLD,
    ) -> SonycPresenceIndex:
        path = Path(annotations_path)
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                filename = (row.get("audio_filename") or "").strip()
                if filename:
                    grouped[filename].append(row)
        return cls(
            {
                filename: labels_from_annotation_rows(rows, threshold=threshold)
                for filename, rows in grouped.items()
            }
        )

    def labels_for(self, audio_filename: str) -> list[str]:
        return list(self._labels_by_file.get(audio_filename, []))

    def labeled_source(self, soundbank_path: str | Path) -> dict[str, object]:
        filename = sonyc_filename_from_soundbank_path(soundbank_path)
        return {"file": filename, "labels": self.labels_for(filename)}
