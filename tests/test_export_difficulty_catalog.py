"""Unit tests for difficulty catalog pair indexing (no audio I/O)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "scripts" / "evaluation"
_SCRIPTS = _REPO / "scripts"
for path in (_SCRIPTS, _EVAL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from export_difficulty_catalog import (  # noqa: E402
    _infer_tier_from_path,
    _load_pairs_index,
)


def test_infer_tier_from_mix_eval_path() -> None:
    mix = Path("/repo/data/synthetic/mixes_eval_medium/eval/mix_000003.wav")
    assert _infer_tier_from_path(mix) == "medium"


def test_infer_tier_from_pairs_csv_name() -> None:
    mix = Path("/repo/data/synthetic/orphan/mix_000001.wav")
    csv_path = Path("data/processed/unet/eval_pairs_high.csv")
    assert _infer_tier_from_path(mix, csv_path) == "high"


def test_load_pairs_index_infers_snr_tier_when_column_missing(tmp_path: Path) -> None:
    pairs = tmp_path / "eval_pairs_all.csv"
    pairs.write_text(
        "mix_wav,voice_wav,snr_min_db,snr_max_db,snr_db_mean\n"
        "/data/synthetic/mixes_eval_low/eval/mix_000000.wav,/stems/v0.wav,-19.1,-3.5,-10.0\n"
        "/data/synthetic/mixes_eval_medium/eval/mix_000001.wav,/stems/v1.wav,-3.5,0.0,-1.0\n"
        "/data/synthetic/mixes_eval_high/eval/mix_000002.wav,/stems/v2.wav,0.0,7.4,3.0\n",
        encoding="utf-8",
    )

    index = _load_pairs_index(pairs)

    assert set(index) == {"low_000000", "medium_000001", "high_000002"}


def test_load_pairs_index_prefers_explicit_source_count_tier(tmp_path: Path) -> None:
    pairs = tmp_path / "eval_pairs_sources_all.csv"
    pairs.write_text(
        "mix_wav,voice_wav,source_count_tier,n_interferers\n"
        "/data/synthetic/mixes_sources_sparse/eval/mix_000007.wav,/stems/v.wav,sparse,1\n",
        encoding="utf-8",
    )

    index = _load_pairs_index(pairs)

    assert set(index) == {"sparse_000007"}
