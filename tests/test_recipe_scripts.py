"""Unit tests for recipe helpers (no Scaper, no training)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SCRIPTS = _REPO / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from _common import concat_csvs  # noqa: E402
from check_datasets import format_missing_message, missing_datasets  # noqa: E402
from prepare import SNR_TRAIN_MIXES, SOURCE_COUNT_TRAIN_MIXES  # noqa: E402
from prepare import parse_args as parse_prepare_args  # noqa: E402
from prepare import resolve_data_generations, resolve_mix_caps  # noqa: E402
from train import parse_args as parse_train_args  # noqa: E402
from train import resolve_train_set_ids  # noqa: E402


def test_concat_csvs_keeps_one_header(tmp_path: Path) -> None:
    first = tmp_path / "low.csv"
    second = tmp_path / "medium.csv"
    first.write_text("mix_wav,voice_wav\na.wav,va.wav\n", encoding="utf-8")
    second.write_text("mix_wav,voice_wav\nb.wav,vb.wav\n", encoding="utf-8")
    dest = tmp_path / "nested" / "all.csv"

    concat_csvs([first, second], dest)

    lines = dest.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "mix_wav,voice_wav"
    assert lines[1] == "a.wav,va.wav"
    assert lines[2] == "b.wav,vb.wav"
    assert sum(1 for line in lines if line.startswith("mix_wav")) == 1


def test_concat_csvs_reports_missing_source(tmp_path: Path) -> None:
    missing = tmp_path / "nope.csv"
    dest = tmp_path / "out.csv"
    with pytest.raises(FileNotFoundError, match="nope.csv"):
        concat_csvs([missing], dest)


def test_missing_sonyc_message_includes_extract_path_and_url(tmp_path: Path) -> None:
    issues = missing_datasets(tmp_path)
    sonyc = next(issue for issue in issues if issue.name == "SONYC-UST")
    message = format_missing_message(sonyc)
    assert "datasets/sonyc-v1-dataset" in message
    assert "zenodo.org/records/3692954" in message


def test_missing_voxceleb_message_includes_extract_path_and_url(tmp_path: Path) -> None:
    issues = missing_datasets(tmp_path)
    vox = next(issue for issue in issues if "VoxCeleb" in issue.name)
    message = format_missing_message(vox)
    assert "datasets/voxceleb1-audio-wav-files-for-india-celebrity" in message
    assert "kaggle.com" in message


def test_missing_librispeech_message_includes_extract_path_and_url(tmp_path: Path) -> None:
    issues = missing_datasets(tmp_path)
    libri = next(issue for issue in issues if "LibriSpeech" in issue.name)
    message = format_missing_message(libri)
    assert "datasets/LibriSpeech/test-clean" in message
    assert "openslr.org/12" in message


def test_missing_datasets_empty_when_markers_exist(tmp_path: Path) -> None:
    sonyc = tmp_path / "datasets" / "sonyc-v1-dataset"
    (sonyc / "audio-dev").mkdir(parents=True)
    (sonyc / "audio-eval").mkdir()
    (sonyc / "annotations.csv").write_text("id\n", encoding="utf-8")
    vox = tmp_path / "datasets" / "voxceleb1-audio-wav-files-for-india-celebrity"
    vox.mkdir(parents=True)
    (vox / "vox1_meta.csv").write_text("id\n", encoding="utf-8")
    (tmp_path / "datasets" / "LibriSpeech" / "test-clean").mkdir(parents=True)

    assert missing_datasets(tmp_path) == []


def test_prepare_defaults_to_both_data_generations() -> None:
    args = parse_prepare_args([])
    assert args.data_generation == "both"
    assert args.split == "all"
    assert args.max_mixes is None
    assert resolve_data_generations(args.data_generation) == ("snr", "source_count")


def test_resolve_mix_caps_unset_is_full_train_and_20_eval() -> None:
    assert resolve_mix_caps(None) == (None, 20)


def test_resolve_mix_caps_smoke_caps_train_and_eval() -> None:
    assert resolve_mix_caps(16) == (16, 16)


def test_default_train_mix_caps() -> None:
    assert SNR_TRAIN_MIXES == 1500
    assert SOURCE_COUNT_TRAIN_MIXES == 700


def test_prepare_data_generation_snr_is_opt_in() -> None:
    args = parse_prepare_args(["--data-generation", "snr"])
    assert resolve_data_generations(args.data_generation) == ("snr",)


def test_train_defaults_to_all_named_sets() -> None:
    args = parse_train_args([])
    assert args.train_set is None
    assert resolve_train_set_ids(args.train_set) == ["snr_cohen_hadria", "source_count"]


def test_train_set_flag_selects_one() -> None:
    assert resolve_train_set_ids("source_count") == ["source_count"]
