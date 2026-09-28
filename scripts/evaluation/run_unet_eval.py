#!/usr/bin/env python3
"""Batch U-Net separation evaluation over a manifest CSV."""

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

from src.evaluation.adapters.audio_io import load_mono
from src.evaluation.adapters.manifest import load_csv, row_to_separation_inputs
from src.evaluation.adapters.paths import find_repo_root, row_paths_exist
from src.evaluation.adapters.separator import make_separator
from src.evaluation.unet_evaluation import evaluate_many


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="CSV with mix_wav and voice_wav")
    parser.add_argument("--checkpoint", type=Path, required=True, help="U-Net checkpoint .pt")
    parser.add_argument("--out-csv", type=Path, required=True, help="Per-sample metrics CSV")
    parser.add_argument("--summary-csv", type=Path, default=None, help="Optional aggregated summary CSV")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-ibm", action="store_true", help="Skip IBM oracle metrics")
    parser.add_argument(
        "--group-by",
        default="snr_tier",
        help="Metadata key for aggregation (e.g. snr_tier, source_count_tier)",
    )
    args = parser.parse_args()

    repo_root = find_repo_root()
    rows = load_csv(args.manifest)

    separator = make_separator(args.checkpoint, device=args.device)
    items = []
    for row in rows:
        if not row_paths_exist(row, repo_root=repo_root):
            continue
        mix, sr = load_mono(row["mix_wav"], repo_root=repo_root)
        voice_est = separator(mix, sr)
        items.append(row_to_separation_inputs(row, voice_est, sr=sr, repo_root=repo_root))
        if args.max_samples is not None and len(items) >= args.max_samples:
            break

    if not items:
        raise SystemExit("No manifest rows with resolvable mix_wav/voice_wav paths.")

    report = evaluate_many(
        items,
        include_ibm=not args.no_ibm,
        group_by=args.group_by or None,
    )
    detail_rows = report.to_rows()
    _write_csv(args.out_csv, detail_rows)

    if args.summary_csv and report.group_summaries:
        summary_rows = []
        for group, stats in report.group_summaries.items():
            for metric, (mean, std) in stats.items():
                summary_rows.append(
                    {"group": group, "metric": metric, "mean": mean, "std": std}
                )
        _write_csv(args.summary_csv, summary_rows)

    print(f"Wrote {len(detail_rows)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
