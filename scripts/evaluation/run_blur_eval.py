#!/usr/bin/env python3
"""Batch blur / anonymization evaluation over a manifest CSV."""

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
from src.evaluation.adapters.manifest import load_csv, row_metadata
from src.evaluation.adapters.pipeline import make_anonymizer
from src.evaluation.adapters.speech_detector import SileroSpeechDetector
from src.evaluation.blur_evaluation import evaluate_content, evaluate_speech_presence
from src.evaluation.protocols.stubs import StubASRBackend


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
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--blur-mode", default="cascade", choices=["cascade", "low_pass", "mfcc"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--asr-backend", default="stub", choices=["stub"])
    parser.add_argument(
        "--skip-speech-presence",
        action="store_true",
        help="Skip Silero voice-coverage evaluation",
    )
    args = parser.parse_args()

    rows = load_csv(args.manifest)
    if args.max_samples is not None:
        rows = rows[: args.max_samples]

    anonymizer = make_anonymizer(args.checkpoint, device=args.device, blur_mode=args.blur_mode)
    asr = StubASRBackend()
    detector = None if args.skip_speech_presence else SileroSpeechDetector()

    out_rows: list[dict] = []
    for row in rows:
        meta = row_metadata(row)
        mix, sr = load_mono(row["mix_wav"])
        stages = anonymizer(mix, sr, metadata=meta)

        record = {k: v for k, v in meta.items() if not isinstance(v, (list, dict))}
        if stages.speech_intervals is not None:
            from src.evaluation.adapters.jams_speech import speech_intervals_to_json

            record["speech_intervals"] = speech_intervals_to_json(stages.speech_intervals)
        record["blur_mode"] = args.blur_mode

        if stages.reference_transcript and args.asr_backend != "stub":
            content = evaluate_content(stages, asr)
            for stage, sim in content.stage_similarities.items():
                record[f"similarity_{stage}"] = sim
        else:
            record["content_eval"] = "skipped (no transcript or stub ASR)"

        if detector is not None and stages.speech_intervals:
            presence = evaluate_speech_presence(stages, detector)
            for stage, cov in presence.stage_coverage.items():
                record[f"coverage_{stage}"] = cov
        elif detector is not None:
            record["speech_presence_eval"] = "skipped (no speech_intervals)"

        out_rows.append(record)

    _write_csv(args.out_csv, out_rows)
    print(f"Wrote {len(out_rows)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
