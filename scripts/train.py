#!/usr/bin/env python3
"""Train every named set in ``configs/train_sets.yaml``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _common import ensure_repo_on_path

ensure_repo_on_path()

from src.source_separation.registry import DEFAULT_TRAIN_SETS, load_train_sets


def resolve_train_set_ids(
    train_set: str | None,
    config_path: Path | None = None,
) -> list[str]:
    sets = load_train_sets(config_path)
    if train_set:
        if train_set not in sets:
            known = ", ".join(sets) or "(none)"
            raise SystemExit(f"Unknown train set {train_set!r}; known: {known}")
        return [train_set]
    return list(sets.keys())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--train-set",
        type=str,
        default=None,
        help="Train only this id from train_sets.yaml (default: every named set)",
    )
    p.add_argument(
        "--train-sets-config",
        type=Path,
        default=DEFAULT_TRAIN_SETS,
        help="Path to train_sets.yaml",
    )
    args, extra = p.parse_known_args(argv)
    args.extra = extra
    return args


def _train_unet_main():
    sep_dir = _SCRIPTS_DIR / "source_separation"
    if str(sep_dir) not in sys.path:
        sys.path.insert(0, str(sep_dir))
    from train_unet import main as train_main

    return train_main


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    train_main = _train_unet_main()
    for set_id in resolve_train_set_ids(args.train_set, args.train_sets_config):
        print(f"==== train {set_id} ====")
        train_argv = [
            "--train-set",
            set_id,
            "--train-sets-config",
            str(args.train_sets_config),
            *args.extra,
        ]
        print(f"    {' '.join(train_argv)}")
        train_main(train_argv)
    print("train done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
