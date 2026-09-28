#!/usr/bin/env python3
"""Generate Scaper mixes with a fixed speech target and N interferers."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _common import ensure_repo_on_path

ensure_repo_on_path()

from src.data_preparation.scaper_source_count import (
    MANIFEST_FIELDS,
    SNR_TIERS,
    SOURCE_COUNT_TIERS,
    generate_batch,
    resolve_snr_for_source_count,
    resolve_source_count,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Generate Scaper soundscapes with one speech event and N non-speech "
            "interferers (source-count difficulty). SNR is controlled separately."
        )
    )
    p.add_argument(
        "--soundbank",
        type=Path,
        required=True,
        help="Soundbank with background/, foreground/speech/, foreground/interferer/",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for mixes, jams, and manifest CSV",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target-sr", type=int, default=16000)
    p.add_argument("--max-mixes", type=int, default=None)
    p.add_argument(
        "--source-count-tier",
        choices=tuple(SOURCE_COUNT_TIERS.keys()),
        default=None,
        help="Interferer-count tier: sparse=1, moderate=3, dense=6",
    )
    p.add_argument(
        "--n-interferers",
        type=int,
        default=None,
        help="Exact interferer count (overrides --source-count-tier)",
    )
    p.add_argument(
        "--snr-min",
        type=float,
        default=None,
        help="Minimum foreground SNR in dB (overrides --snr-tier)",
    )
    p.add_argument(
        "--snr-max",
        type=float,
        default=None,
        help="Maximum foreground SNR in dB (overrides --snr-tier)",
    )
    p.add_argument(
        "--snr-tier",
        choices=tuple(SNR_TIERS.keys()),
        default=None,
        help="SNR range while sweeping source count (default: medium)",
    )
    p.add_argument(
        "--out-subdir",
        type=str,
        default=None,
        help="Subdirectory under --out-dir for WAVs",
    )
    p.add_argument(
        "--manifest-name",
        type=str,
        default=None,
        help="Manifest CSV filename (default: manifest_sources_{tier}.csv)",
    )
    p.add_argument(
        "--no-peak-limit",
        action="store_true",
        help="Disable post-mix peak limiting to 0.99",
    )
    return p.parse_args(argv)


def _default_manifest_name(source_count) -> str:
    if source_count.tier:
        return f"manifest_sources_{source_count.tier}.csv"
    return f"manifest_sources_n{source_count.n_interferers}.csv"


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.soundbank.is_dir():
        raise SystemExit(f"Soundbank not found: {args.soundbank}")

    source_count = resolve_source_count(args.n_interferers, args.source_count_tier)
    snr, snr_tier = resolve_snr_for_source_count(
        args.snr_min, args.snr_max, args.snr_tier
    )
    rng = np.random.default_rng(args.seed)
    peak_norm = not args.no_peak_limit

    rows = generate_batch(
        soundbank_root=args.soundbank,
        out_dir=args.out_dir,
        source_count=source_count,
        snr=snr,
        rng=rng,
        target_sr=args.target_sr,
        max_mixes=args.max_mixes,
        peak_norm=peak_norm,
        out_subdir=args.out_subdir,
        seed=args.seed,
        snr_tier=snr_tier,
    )

    manifest_name = args.manifest_name or _default_manifest_name(source_count)
    manifest_path = args.out_dir / manifest_name
    write_manifest(manifest_path, rows)

    print(f"Wrote {len(rows)} mixes under {args.out_dir}")
    print(f"Interferers: {source_count.n_interferers} (tier={source_count.tier!r})")
    print(f"SNR range: {snr.min_db:.1f} – {snr.max_db:.1f} dB")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
