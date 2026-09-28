"""SONYC soundbank filename mapping and UST presence-tag aggregation."""

from __future__ import annotations

import csv
from pathlib import Path

from src.data_preparation.soundbank.sonyc import (
    SonycPresenceIndex,
    labels_from_annotation_rows,
    sonyc_filename_from_soundbank_path,
)


def test_sonyc_filename_strips_soundbank_index():
    path = Path("datasets/soundbanks/cohen_hadria_source_count/background/urban/01_000006_0000.wav")
    assert sonyc_filename_from_soundbank_path(path) == "01_000006.wav"


def test_sonyc_filename_follows_symlink(tmp_path: Path):
    original = tmp_path / "audio-eval" / "27_010283.wav"
    original.parent.mkdir(parents=True)
    original.write_bytes(b"fake")
    link = tmp_path / "interferer" / "27_010283_0180.wav"
    link.parent.mkdir(parents=True)
    link.symlink_to(original)
    assert sonyc_filename_from_soundbank_path(link) == "27_010283.wav"


def test_labels_prefer_fine_over_coarse():
    rows = [
        {
            "audio_filename": "a.wav",
            "5_alert-signal_presence": "1",
            "5-3_siren_presence": "1",
            "8_dog_presence": "1",
            "8-1_dog-barking-whining_presence": "0",
        }
    ]
    assert labels_from_annotation_rows(rows) == ["siren", "dog"]


def test_labels_ignore_unknown_and_majority_vote():
    rows = [
        {
            "audio_filename": "a.wav",
            "1_engine_presence": "1",
            "1-1_small-sounding-engine_presence": "-1",
            "6_music_presence": "0",
        },
        {
            "audio_filename": "a.wav",
            "1_engine_presence": "1",
            "1-1_small-sounding-engine_presence": "0",
            "6_music_presence": "1",
        },
    ]
    # engine: mean 1.0; small engine: only one usable 0; music: mean 0.5 → present
    assert labels_from_annotation_rows(rows) == ["engine", "music"]


def test_presence_index_from_annotations(tmp_path: Path):
    csv_path = tmp_path / "annotations.csv"
    fieldnames = [
        "audio_filename",
        "5_alert-signal_presence",
        "5-3_siren_presence",
        "8_dog_presence",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "audio_filename": "00_010587.wav",
                "5_alert-signal_presence": "1",
                "5-3_siren_presence": "1",
                "8_dog_presence": "0",
            }
        )
        writer.writerow(
            {
                "audio_filename": "00_010587.wav",
                "5_alert-signal_presence": "1",
                "5-3_siren_presence": "1",
                "8_dog_presence": "0",
            }
        )

    index = SonycPresenceIndex.from_annotations(csv_path)
    labeled = index.labeled_source("urban/00_010587_0005.wav")
    assert labeled == {"file": "00_010587.wav", "labels": ["siren"]}
    assert index.labels_for("missing.wav") == []
