"""Shared helpers for CLI scripts under ``scripts/``."""

from __future__ import annotations

import csv
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def ensure_repo_on_path() -> Path:
    """Add the repository root to ``sys.path`` and return it."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    return REPO_ROOT


def concat_csvs(sources: Sequence[Path], dest: Path) -> Path:
    """Write ``dest`` as the concatenation of ``sources``, keeping one header."""
    paths = [Path(path) for path in sources]
    if not paths:
        raise ValueError("No source CSVs to concatenate")
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing CSV(s): " + ", ".join(str(path) for path in missing)
        )

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with paths[0].open(newline="", encoding="utf-8") as first:
        reader = csv.DictReader(first)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV (no header): {paths[0]}")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)
    for path in paths[1:]:
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))

    with dest.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return dest
