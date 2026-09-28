#!/usr/bin/env python3
"""Enrich an existing pair CSV with ``jams_path`` and ``speech_intervals`` (no audio regen)."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _common import ensure_repo_on_path

ensure_repo_on_path()

from src.evaluation.adapters.jams_speech import (
    load_speech_intervals,
    resolve_jams_path,
    speech_intervals_to_json,
)
from src.evaluation.adapters.paths import find_repo_root, resolve_manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()

    repo = find_repo_root()
    with args.manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        if not rows:
            raise SystemExit("Empty manifest")
        fieldnames = list(rows[0].keys())

    for key in ("jams_path", "speech_intervals"):
        if key not in fieldnames:
            fieldnames.append(key)

    n_ok = 0
    n_miss = 0
    out_rows: list[dict[str, str]] = []
    for row in rows:
        out = dict(row)
        mix = resolve_manifest_path(row["mix_wav"], repo_root=repo)
        jams = None
        if row.get("jams_path"):
            candidate = resolve_manifest_path(row["jams_path"], repo_root=repo)
            if candidate.is_file():
                jams = candidate
        if jams is None:
            jams = resolve_jams_path(mix)

        if jams is not None and jams.is_file():
            out["jams_path"] = str(jams)
            intervals = load_speech_intervals(jams)
            out["speech_intervals"] = speech_intervals_to_json(intervals)
            n_ok += 1
        else:
            out.setdefault("jams_path", "")
            out.setdefault("speech_intervals", "")
            n_miss += 1
        out_rows.append(out)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Wrote {len(out_rows)} rows to {args.out_csv} ({n_ok} with intervals, {n_miss} missing JAMS)")


if __name__ == "__main__":
    main()
