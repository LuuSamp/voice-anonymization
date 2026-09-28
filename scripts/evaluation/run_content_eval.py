#!/usr/bin/env python3
"""Content obfuscation eval: blur raw LibriSpeech and score with ASR vs GT transcripts."""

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

from src.evaluation.adapters.asr import GoogleASRBackend
from src.evaluation.adapters.librispeech import (
    iter_librispeech_utterances,
    load_utterance,
    stages_from_raw_utterance,
)
from src.evaluation.blur_evaluation import evaluate_content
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
    parser.add_argument(
        "--librispeech-root",
        type=Path,
        default=Path("datasets/LibriSpeech"),
        help="LibriSpeech root containing subset folders (e.g. test-clean)",
    )
    parser.add_argument("--subset", default="test-clean")
    parser.add_argument("--blur-mode", default="cascade", choices=["cascade", "low_pass", "mfcc"])
    parser.add_argument("--asr-backend", default="stub", choices=["stub", "google"])
    parser.add_argument("--api-key", default=None, help="Google Speech API key (or GOOGLE_SPEECH_API_KEY)")
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--target-sr", type=int, default=16000)
    args = parser.parse_args()

    if args.asr_backend == "google":
        asr = GoogleASRBackend(api_key=args.api_key)
    else:
        asr = StubASRBackend()

    out_rows: list[dict] = []
    n = 0
    for utt in iter_librispeech_utterances(args.librispeech_root, subset=args.subset):
        if args.max_samples is not None and n >= args.max_samples:
            break

        audio, sr = load_utterance(utt["path"], sr=args.target_sr)
        stages = stages_from_raw_utterance(
            audio,
            sr,
            utt["transcript"],
            blur_mode=args.blur_mode,
            metadata={"utt_id": utt["utt_id"], "path": str(utt["path"])},
        )

        record: dict = {
            "utt_id": utt["utt_id"],
            "path": str(utt["path"]),
            "transcript": utt["transcript"],
            "blur_mode": args.blur_mode,
            "asr_backend": args.asr_backend,
        }

        if args.asr_backend == "stub":
            record["content_eval"] = "skipped (stub ASR)"
        else:
            content = evaluate_content(stages, asr)
            for stage, sim in content.stage_similarities.items():
                record[f"similarity_{stage}"] = sim
            for stage, hyp in content.stage_transcripts.items():
                record[f"hypothesis_{stage}"] = hyp

        out_rows.append(record)
        n += 1

    _write_csv(args.out_csv, out_rows)
    print(f"Wrote {len(out_rows)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
