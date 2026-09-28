#!/usr/bin/env python3
"""Fail early if required corpora are missing under ``datasets/``."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from _common import REPO_ROOT, ensure_repo_on_path

ensure_repo_on_path()


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    extract_to: str
    url: str
    markers: tuple[str, ...] = ()


@dataclass(frozen=True)
class DatasetIssue:
    name: str
    extract_to: Path
    url: str
    missing: tuple[str, ...]


REQUIRED_DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        name="SONYC-UST",
        extract_to="datasets/sonyc-v1-dataset",
        url="https://zenodo.org/records/3692954",
        markers=("annotations.csv", "audio-dev", "audio-eval"),
    ),
    DatasetSpec(
        name="VoxCeleb1",
        extract_to="datasets/voxceleb1-audio-wav-files-for-india-celebrity",
        url="https://www.kaggle.com/datasets/gaurav41/voxceleb1-audio-wav-files-for-india-celebrity",
        markers=("vox1_meta.csv",),
    ),
    DatasetSpec(
        name="LibriSpeech",
        extract_to="datasets/LibriSpeech/test-clean",
        url="https://www.openslr.org/12",
    ),
)


def _missing_markers(repo_root: Path, spec: DatasetSpec) -> list[str]:
    extract = repo_root / spec.extract_to
    if not spec.markers:
        return [] if extract.is_dir() else [spec.extract_to]
    if not extract.exists():
        return [spec.extract_to, *(f"{spec.extract_to}/{marker}" for marker in spec.markers)]
    return [
        f"{spec.extract_to}/{marker}"
        for marker in spec.markers
        if not (extract / marker).exists()
    ]


def missing_datasets(repo_root: Path) -> list[DatasetIssue]:
    issues: list[DatasetIssue] = []
    for spec in REQUIRED_DATASETS:
        missing = _missing_markers(repo_root, spec)
        if missing:
            issues.append(
                DatasetIssue(
                    name=spec.name,
                    extract_to=repo_root / spec.extract_to,
                    url=spec.url,
                    missing=tuple(missing),
                )
            )
    return issues


def format_missing_message(issue: DatasetIssue) -> str:
    return (
        f"Missing {issue.name}. Unpack it to {issue.extract_to} ({issue.url})."
    )


def raise_if_missing(repo_root: Path | None = None) -> None:
    issues = missing_datasets(Path(repo_root or REPO_ROOT))
    if issues:
        raise SystemExit("\n".join(format_missing_message(issue) for issue in issues))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return argparse.ArgumentParser(description=__doc__).parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    parse_args(argv)
    issues = missing_datasets(REPO_ROOT)
    if not issues:
        print("All required datasets found.")
        return 0
    for issue in issues:
        print(format_missing_message(issue), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
