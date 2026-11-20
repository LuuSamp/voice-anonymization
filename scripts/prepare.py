#!/usr/bin/env python3
"""Build SNR and source-count soundbanks, mixes, and pair CSVs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _common import REPO_ROOT, concat_csvs, ensure_repo_on_path
from check_datasets import raise_if_missing

ensure_repo_on_path()

SNR_EVAL_TIERS = ("low", "medium", "high")
SOURCE_COUNT_TIERS = ("sparse", "moderate", "dense")
SNR_TRAIN_MIXES = 1500
SOURCE_COUNT_TRAIN_MIXES = 700
DEFAULT_EVAL_MIXES = 20


def resolve_data_generations(data_generation: str) -> tuple[str, ...]:
    if data_generation == "both":
        return ("snr", "source_count")
    if data_generation in {"snr", "source_count"}:
        return (data_generation,)
    raise ValueError(f"Unknown data generation: {data_generation!r}")


def resolve_mix_caps(max_mixes: int | None) -> tuple[int | None, int]:
    """Train/eval mix caps. Unset → full train + 20 eval; set → both N."""
    if max_mixes is None:
        return None, DEFAULT_EVAL_MIXES
    return max_mixes, max_mixes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-generation",
        choices=("both", "snr", "source_count"),
        default="both",
        help="Which data-generation recipe to run (default: both)",
    )
    p.add_argument(
        "--split",
        choices=("train", "eval", "all"),
        default="all",
        help="Prepare train, eval, or both splits (default: all)",
    )
    p.add_argument(
        "--max-mixes",
        type=int,
        default=None,
        help="Cap train and eval mixes (default: 1500 SNR train / 700 SC train / 20 eval)",
    )
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip steps whose outputs already exist",
    )
    return p.parse_args(argv)


def _want_split(requested: str, target: str) -> bool:
    return requested in {"all", target}


def _soundbank_ready(out: Path) -> bool:
    return (out / "foreground").is_dir() and (out / "background").is_dir()


def _step_main(name: str):
    step_dir = _SCRIPTS_DIR / "data_preparation"
    if str(step_dir) not in sys.path:
        sys.path.insert(0, str(step_dir))
    return __import__(name).main


def _run_step(
    label: str,
    main_fn,
    argv: list[str],
    *,
    skip: bool,
    exists: bool,
) -> None:
    if skip and exists:
        print(f"==> skip {label} (exists)")
        return
    print(f"==> {label}")
    print(f"    {' '.join(argv)}")
    result = main_fn(argv)
    if isinstance(result, int) and result != 0:
        raise SystemExit(result)


def _maybe_max_mixes(argv: list[str], max_mixes: int | None) -> list[str]:
    if max_mixes is None:
        return argv
    return [*argv, "--max-mixes", str(max_mixes)]


def prepare_snr(*, split: str, train_max: int | None, eval_max: int | None, skip_existing: bool) -> None:
    build_soundbank = _step_main("build_soundbank")
    generate = _step_main("generate_soundscapes")
    build_pairs = _step_main("build_unet_pairs")

    train_bank = REPO_ROOT / "datasets" / "soundbanks" / "cohen_hadria"
    eval_bank = REPO_ROOT / "datasets" / "soundbanks" / "cohen_hadria_eval"
    train_mixes = REPO_ROOT / "data" / "synthetic" / "mixes_train"
    train_manifest = train_mixes / "manifest_train.csv"
    train_pairs = REPO_ROOT / "data" / "processed" / "unet" / "train_pairs.csv"
    train_stems = REPO_ROOT / "data" / "processed" / "unet" / "voice_stems"
    snr_train_max = SNR_TRAIN_MIXES if train_max is None else train_max

    if _want_split(split, "train"):
        _run_step(
            "SNR train soundbank",
            build_soundbank,
            [
                "--out",
                str(train_bank),
                "--config",
                str(REPO_ROOT / "configs" / "cohen_hadria_soundbank.json"),
            ],
            skip=skip_existing,
            exists=_soundbank_ready(train_bank),
        )
        _run_step(
            "SNR train mixes",
            generate,
            _maybe_max_mixes(
                [
                    "--preset",
                    "train",
                    "--snr-min",
                    "-19.1",
                    "--snr-max",
                    "7.4",
                    "--soundbank",
                    str(train_bank),
                    "--out-dir",
                    str(train_mixes),
                ],
                snr_train_max,
            ),
            skip=skip_existing,
            exists=train_manifest.is_file(),
        )
        _run_step(
            "SNR train pairs",
            build_pairs,
            [
                "--train-manifest",
                str(train_manifest),
                "--pairs-manifest-out",
                str(train_pairs),
                "--stems-dir",
                str(train_stems),
            ],
            skip=skip_existing,
            exists=train_pairs.is_file(),
        )

    if _want_split(split, "eval"):
        _run_step(
            "SNR eval soundbank",
            build_soundbank,
            [
                "--out",
                str(eval_bank),
                "--config",
                str(REPO_ROOT / "configs" / "cohen_hadria_eval_soundbank.json"),
            ],
            skip=skip_existing,
            exists=_soundbank_ready(eval_bank),
        )
        pair_csvs: list[Path] = []
        for tier in SNR_EVAL_TIERS:
            mix_dir = REPO_ROOT / "data" / "synthetic" / f"mixes_eval_{tier}"
            manifest = mix_dir / f"manifest_eval_{tier}.csv"
            pairs = REPO_ROOT / "data" / "processed" / "unet" / f"eval_pairs_{tier}.csv"
            stems = REPO_ROOT / "data" / "processed" / "unet" / f"eval_voice_stems_{tier}"
            pair_csvs.append(pairs)
            _run_step(
                f"SNR eval mixes ({tier})",
                generate,
                _maybe_max_mixes(
                    [
                        "--preset",
                        "eval",
                        "--snr-tier",
                        tier,
                        "--soundbank",
                        str(eval_bank),
                        "--out-dir",
                        str(mix_dir),
                    ],
                    eval_max,
                ),
                skip=skip_existing,
                exists=manifest.is_file(),
            )
            _run_step(
                f"SNR eval pairs ({tier})",
                build_pairs,
                [
                    "--train-manifest",
                    str(manifest),
                    "--pairs-manifest-out",
                    str(pairs),
                    "--stems-dir",
                    str(stems),
                ],
                skip=skip_existing,
                exists=pairs.is_file(),
            )
        dest = REPO_ROOT / "data" / "processed" / "unet" / "eval_pairs_all.csv"
        print("==> concat SNR eval_pairs_all.csv")
        concat_csvs(pair_csvs, dest)
        print(f"    {dest}")


def prepare_source_count(*, split: str, train_max: int | None, eval_max: int | None, skip_existing: bool) -> None:
    build_soundbank = _step_main("build_soundbank")
    generate = _step_main("generate_source_count_soundscapes")
    build_pairs = _step_main("build_unet_pairs")

    train_bank = REPO_ROOT / "datasets" / "soundbanks" / "cohen_hadria_source_count_train"
    eval_bank = REPO_ROOT / "datasets" / "soundbanks" / "cohen_hadria_source_count"
    sc_train_max = SOURCE_COUNT_TRAIN_MIXES if train_max is None else train_max

    if _want_split(split, "train"):
        _run_step(
            "source-count train soundbank",
            build_soundbank,
            [
                "--out",
                str(train_bank),
                "--config",
                str(REPO_ROOT / "configs" / "cohen_hadria_source_count_train_soundbank.json"),
            ],
            skip=skip_existing,
            exists=_soundbank_ready(train_bank),
        )
        pair_csvs: list[Path] = []
        for tier in SOURCE_COUNT_TIERS:
            mix_dir = REPO_ROOT / "data" / "synthetic" / f"mixes_sources_train_{tier}"
            manifest = mix_dir / f"manifest_sources_{tier}.csv"
            pairs = REPO_ROOT / "data" / "processed" / "unet" / f"train_pairs_sources_{tier}.csv"
            stems = (
                REPO_ROOT / "data" / "processed" / "unet" / f"voice_stems_sources_train_{tier}"
            )
            pair_csvs.append(pairs)
            _run_step(
                f"source-count train mixes ({tier})",
                generate,
                [
                    "--source-count-tier",
                    tier,
                    "--snr-min",
                    "0",
                    "--snr-max",
                    "0",
                    "--max-mixes",
                    str(sc_train_max),
                    "--soundbank",
                    str(train_bank),
                    "--out-dir",
                    str(mix_dir),
                ],
                skip=skip_existing,
                exists=manifest.is_file(),
            )
            _run_step(
                f"source-count train pairs ({tier})",
                build_pairs,
                [
                    "--train-manifest",
                    str(manifest),
                    "--pairs-manifest-out",
                    str(pairs),
                    "--stems-dir",
                    str(stems),
                ],
                skip=skip_existing,
                exists=pairs.is_file(),
            )
        dest = REPO_ROOT / "data" / "processed" / "unet" / "train_pairs_sources.csv"
        print("==> concat source-count train_pairs_sources.csv")
        concat_csvs(pair_csvs, dest)
        print(f"    {dest}")

    if _want_split(split, "eval"):
        _run_step(
            "source-count eval soundbank",
            build_soundbank,
            [
                "--out",
                str(eval_bank),
                "--config",
                str(REPO_ROOT / "configs" / "cohen_hadria_source_count_soundbank.json"),
            ],
            skip=skip_existing,
            exists=_soundbank_ready(eval_bank),
        )
        pair_csvs = []
        for tier in SOURCE_COUNT_TIERS:
            mix_dir = REPO_ROOT / "data" / "synthetic" / f"mixes_sources_{tier}"
            manifest = mix_dir / f"manifest_sources_{tier}.csv"
            pairs = REPO_ROOT / "data" / "processed" / "unet" / f"eval_pairs_sources_{tier}.csv"
            stems = (
                REPO_ROOT / "data" / "processed" / "unet" / f"eval_voice_stems_sources_{tier}"
            )
            pair_csvs.append(pairs)
            _run_step(
                f"source-count eval mixes ({tier})",
                generate,
                _maybe_max_mixes(
                    [
                        "--source-count-tier",
                        tier,
                        "--snr-min",
                        "0",
                        "--snr-max",
                        "0",
                        "--soundbank",
                        str(eval_bank),
                        "--out-dir",
                        str(mix_dir),
                    ],
                    eval_max,
                ),
                skip=skip_existing,
                exists=manifest.is_file(),
            )
            _run_step(
                f"source-count eval pairs ({tier})",
                build_pairs,
                [
                    "--train-manifest",
                    str(manifest),
                    "--pairs-manifest-out",
                    str(pairs),
                    "--stems-dir",
                    str(stems),
                ],
                skip=skip_existing,
                exists=pairs.is_file(),
            )
        dest = REPO_ROOT / "data" / "processed" / "unet" / "eval_pairs_sources_all.csv"
        print("==> concat source-count eval_pairs_sources_all.csv")
        concat_csvs(pair_csvs, dest)
        print(f"    {dest}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    train_max, eval_max = resolve_mix_caps(args.max_mixes)
    raise_if_missing(REPO_ROOT)
    for data_generation in resolve_data_generations(args.data_generation):
        print(f"==== prepare {data_generation} ({args.split}) ====")
        if data_generation == "snr":
            prepare_snr(
                split=args.split,
                train_max=train_max,
                eval_max=eval_max,
                skip_existing=args.skip_existing,
            )
        else:
            prepare_source_count(
                split=args.split,
                train_max=train_max,
                eval_max=eval_max,
                skip_existing=args.skip_existing,
            )
    print("prepare done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
