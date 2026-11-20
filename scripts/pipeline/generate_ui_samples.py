#!/usr/bin/env python3
"""Anonymize source-count mixes and write a catalog for the listening UI.

Layout::

  data/processed/ui_samples/
    models/{model_id}/{clip_id}/   # U-Net-dependent stems
    voices/{utt_id}/               # blur-only; shared

  UI/public/audio/models/{model_id}/{clip_id}/...
  UI/public/audio/voices/{utt_id}/...
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _common import REPO_ROOT, ensure_repo_on_path

ensure_repo_on_path()

from src.data_preparation.scaper_mixes import SNR_TIERS
from src.data_preparation.scaper_source_count import SOURCE_COUNT_TIERS
from src.data_preparation.soundbank.sonyc import SonycPresenceIndex
from src.source_separation.registry import DEFAULT_MODELS, load_models_registry

DataGenerationName = str  # "source_count" | "snr"

SC_TIER_ORDER = ("sparse", "moderate", "dense")
SNR_TIER_ORDER = ("low", "medium", "high")
TIER_ORDER = SC_TIER_ORDER  # backward-compat alias
SC_TIERS = frozenset(SC_TIER_ORDER)
SNR_TIER_NAMES = frozenset(SNR_TIERS.keys())
ALL_TIER_ORDER = SC_TIER_ORDER + SNR_TIER_ORDER

LEGACY_MODEL_ID = "unet_snr"
CLIP_DIR_RE = re.compile(r"^(sparse|moderate|dense|low|medium|high)_.+")
GENERATE_HINT_SC = (
    "python scripts/data_preparation/generate_source_count_soundscapes.py "
    "--source-count-tier {tier} --snr-min 0 --snr-max 0 "
    "--soundbank datasets/soundbanks/cohen_hadria_source_count "
    "--out-dir data/synthetic/mixes_sources_{tier}"
)
GENERATE_HINT_SNR = (
    "python scripts/data_preparation/generate_soundscapes.py "
    "--preset eval --snr-tier {tier} "
    "--out-dir data/synthetic/mixes_eval_{tier}"
)

DEFAULT_SC_MANIFESTS = tuple(
    REPO_ROOT / "data" / "synthetic" / f"mixes_sources_{tier}" / f"manifest_sources_{tier}.csv"
    for tier in SC_TIER_ORDER
)
DEFAULT_SNR_MANIFESTS = tuple(
    REPO_ROOT / "data" / "synthetic" / f"mixes_eval_{tier}" / f"manifest_eval_{tier}.csv"
    for tier in SNR_TIER_ORDER
)
DEFAULT_MANIFESTS = DEFAULT_SC_MANIFESTS  # backward-compat alias

PAIRS_SC = REPO_ROOT / "data" / "processed" / "unet" / "eval_pairs_sources_all.csv"
PAIRS_SNR = REPO_ROOT / "data" / "processed" / "unet" / "eval_pairs_all.csv"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-generation",
        choices=("source_count", "snr", "both"),
        default="both",
        help="Which eval set(s) to export into the catalog (default: both)",
    )
    p.add_argument(
        "--models-config",
        type=Path,
        default=DEFAULT_MODELS,
        help="Path to models.yaml",
    )
    p.add_argument(
        "--model",
        action="append",
        dest="models",
        default=None,
        help="Model id from models.yaml (repeatable)",
    )
    p.add_argument(
        "--all-models",
        action="store_true",
        help="Export every available model in models.yaml (this is the default)",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Override checkpoint for a single --model run (or implied sole model)",
    )
    p.add_argument("--blur-mode", choices=("cascade", "low_pass", "mfcc"), default="cascade")
    p.add_argument("--device", choices=("auto", "cuda", "cpu", "mps"), default="auto")
    p.add_argument(
        "--max-per-tier",
        type=int,
        default=20,
        help="Number of mixes to anonymize from each tier (per data generation; default: 20)",
    )
    p.add_argument(
        "--manifest",
        type=Path,
        action="append",
        dest="manifests",
        help=(
            "Mix manifest CSV (repeatable). Defaults depend on --data-generation: "
            "source-count sparse/moderate/dense and/or SNR low/medium/high."
        ),
    )
    p.add_argument(
        "--sonyc-annotations",
        type=Path,
        default=REPO_ROOT / "datasets" / "sonyc-v1-dataset" / "annotations.csv",
    )
    p.add_argument(
        "--samples-dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "ui_samples",
        help="Where anonymized WAVs are written",
    )
    p.add_argument(
        "--ui-public",
        type=Path,
        default=REPO_ROOT / "UI" / "public",
        help="Vite public dir for catalog.json and audio/ symlinks",
    )
    p.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse mix stem WAVs that already exist (default: on; --no-skip-existing to force)",
    )
    p.add_argument(
        "--max-voices",
        type=int,
        default=20,
        help="Number of clean LibriSpeech utterances to blur for the Voices tab (default: 20)",
    )
    p.add_argument(
        "--librispeech-root",
        type=Path,
        default=REPO_ROOT / "datasets" / "LibriSpeech",
    )
    p.add_argument(
        "--librispeech-subset",
        type=str,
        default="test-clean",
    )
    p.add_argument(
        "--export-difficulty",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="After writing catalog.json, also export UI/public/difficulty.json (default: on)",
    )
    p.add_argument(
        "--difficulty-cutoff-hz",
        type=float,
        default=2000.0,
        help="Band-split cutoff for difficulty features (with --export-difficulty)",
    )
    return p.parse_args(argv)


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _infer_data_generation_from_tier(tier: str) -> DataGenerationName:
    if tier in SNR_TIER_NAMES:
        return "snr"
    return "source_count"


def _parse_source_count_tier(row: dict[str, str]) -> str | None:
    if row.get("source_count_tier"):
        return row["source_count_tier"].strip().lower()
    raw = row.get("n_interferers")
    if raw in (None, ""):
        return None
    try:
        n = int(raw)
    except ValueError:
        return None
    for tier, count in SOURCE_COUNT_TIERS.items():
        if count == n:
            return tier
    return None


def _parse_snr_tier(row: dict[str, str]) -> str | None:
    raw = (row.get("snr_tier") or "").strip().lower()
    if raw in SNR_TIER_NAMES:
        return raw
    return None


def _parse_row_tier(row: dict[str, str], data_generation: DataGenerationName) -> str | None:
    if data_generation == "snr":
        return _parse_snr_tier(row)
    return _parse_source_count_tier(row)


def _snr_tier_from_manifest_path(path: Path) -> str | None:
    stem = path.stem.lower()
    for tier in SNR_TIER_ORDER:
        if stem == f"manifest_eval_{tier}" or stem.endswith(f"_{tier}"):
            return tier
    for part in path.parts:
        for tier in SNR_TIER_ORDER:
            if part == f"mixes_eval_{tier}":
                return tier
    return None


def _default_manifests_for_data_generation(data_generation: str) -> list[tuple[DataGenerationName, Path]]:
    out: list[tuple[DataGenerationName, Path]] = []
    if data_generation in ("source_count", "both"):
        out.extend(("source_count", path) for path in DEFAULT_SC_MANIFESTS)
    if data_generation in ("snr", "both"):
        out.extend(("snr", path) for path in DEFAULT_SNR_MANIFESTS)
    return out


def _pairs_for_data_generation(data_generation: str) -> list[Path]:
    paths: list[Path] = []
    if data_generation in ("source_count", "both"):
        paths.append(PAIRS_SC)
    if data_generation in ("snr", "both"):
        paths.append(PAIRS_SNR)
    return paths


def _resolve_wav(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_file():
        return p
    candidate = REPO_ROOT / p
    if candidate.is_file():
        return candidate
    return p


def _parse_path_list(raw: str) -> list[str]:
    text = (raw or "").strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return [text]
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    return [text]


def _clip_id(tier: str, row: dict[str, str]) -> str:
    raw = (row.get("mix_index") or "").strip()
    if raw:
        try:
            return f"{tier}_{int(raw):06d}"
        except ValueError:
            pass
    stem = Path(row.get("mix_wav") or "").stem
    suffix = stem.removeprefix("mix_") if stem.startswith("mix_") else (stem or "unknown")
    return f"{tier}_{suffix}"


def _relink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src.resolve())


def _load_manifests(
    entries: list[tuple[DataGenerationName, Path]],
) -> list[tuple[DataGenerationName, Path]]:
    missing = [(exp, path) for exp, path in entries if not path.is_file()]
    found = [(exp, path) for exp, path in entries if path.is_file()]
    if not found:
        hints: list[str] = []
        data_generations = {exp for exp, _ in entries}
        if "source_count" in data_generations:
            hints.extend(GENERATE_HINT_SC.format(tier=tier) for tier in SC_TIER_ORDER)
        if "snr" in data_generations:
            hints.extend(GENERATE_HINT_SNR.format(tier=tier) for tier in SNR_TIER_ORDER)
        examples = "\n  ".join(hints) if hints else "(no default manifests)"
        missing_list = "\n  ".join(str(path) for _, path in missing)
        raise SystemExit(
            "No manifests found. Generate mixes first, for example:\n"
            f"  {examples}\n"
            f"Looked for:\n  {missing_list}"
        )
    for _, path in missing:
        print(f"Warning: manifest not found, skipping {path}")
    return found


def _annotate_rows(
    path: Path,
    data_generation: DataGenerationName,
    rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Attach data_generation (+ snr_tier from path when missing) to each row."""
    path_snr = _snr_tier_from_manifest_path(path) if data_generation == "snr" else None
    annotated: list[dict[str, str]] = []
    for row in rows:
        copy = dict(row)
        copy["_data_generation"] = data_generation
        if data_generation == "snr" and not (copy.get("snr_tier") or "").strip() and path_snr:
            copy["snr_tier"] = path_snr
        annotated.append(copy)
    return annotated


def _sample_rows(
    rows: list[dict[str, str]],
    max_per_tier: int,
) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        data_generation = (row.get("_data_generation") or "source_count").strip()
        tier = _parse_row_tier(row, data_generation)
        if not tier:
            continue
        grouped[(data_generation, tier)].append(row)

    order: list[tuple[str, str]] = []
    for data_generation in ("source_count", "snr"):
        tiers = SC_TIER_ORDER if data_generation == "source_count" else SNR_TIER_ORDER
        for tier in tiers:
            order.append((data_generation, tier))

    sampled: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for key in order:
        bucket = grouped.get(key, [])
        if not bucket:
            continue
        seen.add(key)
        bucket.sort(key=lambda r: (r.get("mix_index") or "", r.get("mix_wav") or ""))
        sampled.extend(bucket[:max_per_tier])
    for key, bucket in grouped.items():
        if key in seen:
            continue
        bucket.sort(key=lambda r: (r.get("mix_index") or "", r.get("mix_wav") or ""))
        sampled.extend(bucket[:max_per_tier])
    return sampled


def _load_presence_index(annotations_path: Path) -> SonycPresenceIndex:
    if not annotations_path.is_file():
        print(f"Warning: SONYC annotations not found at {annotations_path}; labels will be empty")
        return SonycPresenceIndex({})
    return SonycPresenceIndex.from_annotations(annotations_path)


def _labeled_sources(index: SonycPresenceIndex, raw: str) -> list[dict[str, object]]:
    return [index.labeled_source(path) for path in _parse_path_list(raw)]


def _speaker_id(utt_id: str) -> str:
    return utt_id.split("-", 1)[0]


STEM_KEYS = ("mix", "voice_est", "background_est", "anonymized")


def _stem_wav_names() -> dict[str, str]:
    return {
        "mix": "original.wav",
        "voice_est": "voice_est.wav",
        "background_est": "background_est.wav",
        "anonymized": "anonymized.wav",
    }


def _stem_spec_names() -> dict[str, str]:
    return {
        "mix": "original_spec.png",
        "voice_est": "voice_est_spec.png",
        "background_est": "background_est_spec.png",
        "anonymized": "anonymized_spec.png",
    }


def _mix_outputs_complete(sample_dir: Path) -> bool:
    names = _stem_wav_names()
    return all((sample_dir / names[key]).is_file() for key in ("voice_est", "background_est", "anonymized"))


def _ensure_stem_specs(
    sample_dir: Path,
    *,
    mix_path: Path,
    sr_hint: int | None = None,
) -> None:
    """Rewrite spectrogram PNGs for mix stems (reuse notebook STFT settings)."""
    from src.source_separation.audioset_preprocess import save_spec_png
    import soundfile as sf

    wav_names = _stem_wav_names()
    spec_names = _stem_spec_names()
    for key in STEM_KEYS:
        if key == "mix":
            wav_path = mix_path
        else:
            wav_path = sample_dir / wav_names[key]
        if not wav_path.is_file():
            continue
        y, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if getattr(y, "ndim", 1) > 1:
            y = y.mean(axis=1)
        save_spec_png(y, int(sr_hint or sr), sample_dir / spec_names[key])


def _catalog_stems(model_id: str, clip_id: str) -> dict[str, dict[str, str]]:
    wav_names = _stem_wav_names()
    spec_names = _stem_spec_names()
    base = f"/audio/models/{model_id}/{clip_id}"
    return {
        key: {
            "wav": f"{base}/{wav_names[key]}",
            "spec": f"{base}/{spec_names[key]}",
        }
        for key in STEM_KEYS
    }


def _migrate_flat_layout(samples_dir: Path, audio_public: Path, legacy_model_id: str) -> int:
    """Move legacy flat clip dirs into models/{legacy_model_id}/. Idempotent."""
    models_root = samples_dir / "models"
    dest_root = models_root / legacy_model_id
    moved = 0

    if samples_dir.is_dir():
        for child in sorted(samples_dir.iterdir()):
            if not child.is_dir():
                continue
            if child.name in {"models", "voices"}:
                continue
            if not CLIP_DIR_RE.match(child.name):
                continue
            dest_root.mkdir(parents=True, exist_ok=True)
            dest = dest_root / child.name
            if dest.exists():
                print(f"Warning: skip migrate {child.name}; already at {dest}")
                continue
            shutil.move(str(child), str(dest))
            moved += 1
            print(f"Migrated sample {child.name} → models/{legacy_model_id}/")

    if audio_public.is_dir():
        audio_dest = audio_public / "models" / legacy_model_id
        for child in sorted(audio_public.iterdir()):
            if not child.is_dir() and not child.is_symlink():
                continue
            if child.name in {"models", "voices"}:
                continue
            if not CLIP_DIR_RE.match(child.name):
                continue
            audio_dest.mkdir(parents=True, exist_ok=True)
            dest = audio_dest / child.name
            if dest.exists() or dest.is_symlink():
                if child.exists() or child.is_symlink():
                    if child.is_symlink() or child.is_dir():
                        if child.is_symlink():
                            child.unlink()
                        else:
                            shutil.rmtree(child)
                continue
            shutil.move(str(child), str(dest))
            print(f"Migrated public audio {child.name} → models/{legacy_model_id}/")

    return moved


def _resolve_export_models(args: argparse.Namespace) -> list[dict]:
    registry = load_models_registry(args.models_config)
    all_models = registry["models"]

    if args.checkpoint is not None and not args.models and not args.all_models:
        ckpt = Path(args.checkpoint).expanduser()
        if not ckpt.is_absolute():
            ckpt = (REPO_ROOT / ckpt).resolve()
        # Prefer registry id that matches this checkpoint.
        matched = [
            meta for meta in all_models.values() if Path(meta["checkpoint"]).resolve() == ckpt.resolve()
        ]
        if matched:
            return matched
        return [
            {
                "id": LEGACY_MODEL_ID,
                "label": LEGACY_MODEL_ID,
                "train_set": "",
                "checkpoint": ckpt,
                "available": ckpt.is_file(),
            }
        ]

    if args.models:
        selected_ids = list(args.models)
    else:
        selected_ids = list(all_models.keys())

    selected: list[dict] = []
    for model_id in selected_ids:
        if model_id not in all_models:
            raise SystemExit(f"Unknown model id {model_id!r}; known: {', '.join(sorted(all_models))}")
        meta = dict(all_models[model_id])
        if args.checkpoint is not None and len(selected_ids) == 1:
            ckpt = Path(args.checkpoint).expanduser()
            if not ckpt.is_absolute():
                ckpt = (REPO_ROOT / ckpt).resolve()
            meta["checkpoint"] = ckpt
            meta["available"] = ckpt.is_file()
        if not meta["available"]:
            print(f"Warning: checkpoint missing for {model_id}: {meta['checkpoint']}; skipping")
            continue
        selected.append(meta)

    if not selected:
        raise SystemExit("No available models to export (check configs/models.yaml checkpoints)")
    return selected


def _scan_exported_model_ids(samples_dir: Path) -> list[str]:
    models_root = samples_dir / "models"
    if not models_root.is_dir():
        return []
    return sorted(p.name for p in models_root.iterdir() if p.is_dir())


def _export_voices(
    *,
    samples_dir: Path,
    audio_public: Path,
    blur_mode: str,
    max_voices: int,
    librispeech_root: Path,
    subset: str,
    skip_existing: bool,
) -> list[dict]:
    subset_dir = librispeech_root / subset
    if not subset_dir.is_dir():
        print(
            f"Warning: LibriSpeech subset not found at {subset_dir}; "
            "Voices tab will be empty"
        )
        return []

    from src.evaluation.adapters.librispeech import (
        iter_librispeech_utterances,
        load_utterance,
        stages_from_raw_utterance,
    )
    import soundfile as sf

    voices: list[dict] = []
    utterances = []
    try:
        for utt in iter_librispeech_utterances(librispeech_root, subset=subset):
            utterances.append(utt)
            if len(utterances) >= max_voices:
                break
    except FileNotFoundError as exc:
        print(f"Warning: {exc}; Voices tab will be empty")
        return []

    for i, utt in enumerate(utterances, start=1):
        utt_id = str(utt["utt_id"])
        src_path = Path(utt["path"])
        out_dir = samples_dir / "voices" / utt_id
        out_wav = out_dir / "anonymized.wav"
        original_wav = out_dir / "original.wav"

        if skip_existing and out_wav.is_file() and original_wav.is_file():
            print(f"[voice {i}/{len(utterances)}] skip existing {utt_id}")
        else:
            print(f"[voice {i}/{len(utterances)}] blur {utt_id}")
            audio, sr = load_utterance(src_path)
            stages = stages_from_raw_utterance(
                audio,
                sr,
                utt.get("transcript") or "",
                blur_mode=blur_mode,
                metadata={"utt_id": utt_id, "path": str(src_path)},
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            sf.write(original_wav, stages.isolated_voice, stages.sr)
            sf.write(out_wav, stages.resynthesis, stages.sr)

        public_dir = audio_public / "voices" / utt_id
        _relink(original_wav, public_dir / "original.wav")
        _relink(out_wav, public_dir / "anonymized.wav")
        voices.append(
            {
                "id": utt_id,
                "original": f"/audio/voices/{utt_id}/original.wav",
                "anonymized": f"/audio/voices/{utt_id}/anonymized.wav",
                "transcript": utt.get("transcript") or "",
                "speaker_id": _speaker_id(utt_id),
            }
        )

    voices.sort(key=lambda item: item["id"])
    return voices


def _build_item(
    *,
    model_id: str,
    clip_id: str,
    tier: str,
    data_generation: DataGenerationName,
    row: dict[str, str],
    index: SonycPresenceIndex,
) -> dict:
    if data_generation == "snr":
        n_interferers_val: int | str = 0
    else:
        n_interferers = row.get("n_interferers")
        try:
            n_interferers_val = int(n_interferers) if n_interferers not in (None, "") else 0
        except ValueError:
            n_interferers_val = n_interferers or 0

    snr_tier = (row.get("snr_tier") or "").strip()
    if data_generation == "snr" and not snr_tier:
        snr_tier = tier

    background_raw = row.get("background_source") or ""
    background = index.labeled_source(background_raw) if background_raw else {"file": "", "labels": []}
    stems = _catalog_stems(model_id, clip_id)
    return {
        "id": clip_id,
        "model": model_id,
        "data_generation": data_generation,
        "tier": tier,
        "n_interferers": n_interferers_val,
        "snr_tier": snr_tier,
        "original": stems["mix"]["wav"],
        "anonymized": stems["anonymized"]["wav"],
        "stems": stems,
        "background": background,
        "interferers": _labeled_sources(index, row.get("interferer_sources") or ""),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.manifests:
        # Explicit manifests: infer data generation from path/contents (default source_count).
        manifest_entries: list[tuple[DataGenerationName, Path]] = []
        for path in args.manifests:
            gen: DataGenerationName = "snr" if _snr_tier_from_manifest_path(path) else "source_count"
            if args.data_generation == "snr":
                gen = "snr"
            elif args.data_generation == "source_count":
                gen = "source_count"
            manifest_entries.append((gen, path))
    else:
        manifest_entries = _default_manifests_for_data_generation(args.data_generation)

    manifests = _load_manifests(manifest_entries)
    rows: list[dict[str, str]] = []
    for data_generation, path in manifests:
        rows.extend(_annotate_rows(path, data_generation, _load_csv(path)))
    selected = _sample_rows(rows, args.max_per_tier)
    if not selected:
        raise SystemExit(
            "Manifests have no rows with a resolvable tier "
            "(source_count_tier / n_interferers or snr_tier)"
        )

    index = _load_presence_index(args.sonyc_annotations)
    audio_public = args.ui_public / "audio"
    migrated = _migrate_flat_layout(args.samples_dir, audio_public, LEGACY_MODEL_ID)
    export_models = _resolve_export_models(args)

    stats = {"migrated": migrated, "skipped": 0, "separated": 0, "specs_filled": 0}
    row_by_clip: dict[str, dict[str, str]] = {}
    for row in selected:
        data_generation = (row.get("_data_generation") or "source_count").strip()
        tier = _parse_row_tier(row, data_generation) or "unknown"
        row_by_clip[_clip_id(tier, row)] = row

    for meta in export_models:
        model_id = meta["id"]
        anonymizer = None
        load_mono = None
        sf = None
        for i, row in enumerate(selected, start=1):
            data_generation = (row.get("_data_generation") or "source_count").strip()
            tier = _parse_row_tier(row, data_generation) or "unknown"
            clip_id = _clip_id(tier, row)
            mix_path = _resolve_wav(row["mix_wav"])
            if not mix_path.is_file():
                print(f"Warning: mix not found, skipping {row.get('mix_wav')}")
                continue

            sample_dir = args.samples_dir / "models" / model_id / clip_id
            out_wav = sample_dir / "anonymized.wav"
            voice_wav = sample_dir / "voice_est.wav"
            bg_wav = sample_dir / "background_est.wav"

            if args.skip_existing and _mix_outputs_complete(sample_dir):
                print(f"[{model_id} {i}/{len(selected)}] skip existing {clip_id}")
                stats["skipped"] += 1
            else:
                if anonymizer is None:
                    from src.evaluation.adapters.audio_io import load_mono as _load_mono
                    from src.evaluation.adapters.pipeline import make_anonymizer
                    import soundfile as _sf

                    load_mono = _load_mono
                    sf = _sf
                    anonymizer = make_anonymizer(
                        meta["checkpoint"],
                        device=args.device,
                        blur_mode=args.blur_mode,
                    )
                print(f"[{model_id} {i}/{len(selected)}] anonymize {clip_id}")
                mix, sr = load_mono(mix_path)
                stages = anonymizer(mix, sr, metadata=row)
                sample_dir.mkdir(parents=True, exist_ok=True)
                sf.write(voice_wav, stages.isolated_voice, stages.sr)
                sf.write(bg_wav, stages.background, stages.sr)
                sf.write(out_wav, stages.resynthesis, stages.sr)
                stats["separated"] += 1

            _ensure_stem_specs(sample_dir, mix_path=mix_path)
            stats["specs_filled"] += 1

            public_dir = audio_public / "models" / model_id / clip_id
            _relink(mix_path, public_dir / "original.wav")
            _relink(voice_wav, public_dir / "voice_est.wav")
            _relink(bg_wav, public_dir / "background_est.wav")
            _relink(out_wav, public_dir / "anonymized.wav")
            for spec_name in _stem_spec_names().values():
                spec_src = sample_dir / spec_name
                if spec_src.is_file():
                    _relink(spec_src, public_dir / spec_name)

    # Catalog covers all exported model folders (not only this invocation).
    registry = load_models_registry(args.models_config)
    catalog_model_ids = _scan_exported_model_ids(args.samples_dir)
    items: list[dict] = []
    models_meta: list[dict] = []
    seen_model_meta: set[str] = set()
    for model_id in catalog_model_ids:
        model_dir = args.samples_dir / "models" / model_id
        reg = registry["models"].get(model_id, {})
        if model_id not in seen_model_meta:
            models_meta.append(
                {
                    "id": model_id,
                    "label": reg.get("label") or model_id,
                    "train_set": reg.get("train_set") or "",
                }
            )
            seen_model_meta.add(model_id)
        for clip_dir in sorted(model_dir.iterdir()):
            if not clip_dir.is_dir():
                continue
            clip_id = clip_dir.name
            if not _mix_outputs_complete(clip_dir):
                continue
            row = row_by_clip.get(clip_id)
            if row is None:
                # Still include if we can infer tier/data generation from clip id.
                tier = clip_id.split("_", 1)[0] if "_" in clip_id else "unknown"
                data_generation = _infer_data_generation_from_tier(tier)
                row = {
                    "_data_generation": data_generation,
                    "source_count_tier": tier if data_generation == "source_count" else "",
                    "n_interferers": str(SOURCE_COUNT_TIERS.get(tier, 0)),
                    "snr_tier": tier if data_generation == "snr" else "",
                    "background_source": "",
                    "interferer_sources": "",
                }
            data_generation = (row.get("_data_generation") or "").strip() or _infer_data_generation_from_tier(
                clip_id.split("_", 1)[0] if "_" in clip_id else "unknown"
            )
            tier = (
                _parse_row_tier(row, data_generation)
                or (clip_id.split("_", 1)[0] if "_" in clip_id else "unknown")
            )
            items.append(
                _build_item(
                    model_id=model_id,
                    clip_id=clip_id,
                    tier=tier,
                    data_generation=data_generation,
                    row=row,
                    index=index,
                )
            )

            # Ensure public symlinks exist even if this model wasn't in export_models.
            mix_path = _resolve_wav(row["mix_wav"]) if row.get("mix_wav") else None
            public_dir = audio_public / "models" / model_id / clip_id
            wav_names = _stem_wav_names()
            if mix_path and mix_path.is_file():
                _relink(mix_path, public_dir / wav_names["mix"])
            for key in ("voice_est", "background_est", "anonymized"):
                src = clip_dir / wav_names[key]
                if src.is_file():
                    _relink(src, public_dir / wav_names[key])
            for spec_name in _stem_spec_names().values():
                spec_src = clip_dir / spec_name
                if spec_src.is_file():
                    _relink(spec_src, public_dir / spec_name)

    gen_rank = {"source_count": 0, "snr": 1}

    def _tier_rank(tier: str) -> int:
        if tier in ALL_TIER_ORDER:
            return ALL_TIER_ORDER.index(tier)
        return len(ALL_TIER_ORDER)

    items.sort(
        key=lambda item: (
            item.get("model") or "",
            gen_rank.get(item.get("data_generation") or "", 9),
            _tier_rank(item["tier"]),
            int(item["n_interferers"]) if isinstance(item["n_interferers"], int) else 0,
            item["id"],
        )
    )

    catalog = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "blur_mode": args.blur_mode,
        "models": models_meta,
        "items": items,
        "voices": _export_voices(
            samples_dir=args.samples_dir,
            audio_public=audio_public,
            blur_mode=args.blur_mode,
            max_voices=args.max_voices,
            librispeech_root=args.librispeech_root,
            subset=args.librispeech_subset,
            skip_existing=args.skip_existing,
        ),
    }
    catalog_path = args.ui_public / "catalog.json"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(items)} mixes ({len(models_meta)} models) and "
        f"{len(catalog['voices'])} voices to {catalog_path}"
    )
    print(
        f"Summary: migrated={stats['migrated']} skipped={stats['skipped']} "
        f"separated={stats['separated']} specs_filled={stats['specs_filled']}"
    )

    if args.export_difficulty:
        eval_dir = _SCRIPTS_DIR / "evaluation"
        if str(eval_dir) not in sys.path:
            sys.path.insert(0, str(eval_dir))
        from export_difficulty_catalog import export_difficulty

        pairs_paths = _pairs_for_data_generation(args.data_generation)
        export_difficulty(
            catalog_path=catalog_path,
            pairs_path=pairs_paths,
            samples_dir=args.samples_dir,
            out_json=args.ui_public / "difficulty.json",
            out_csv=REPO_ROOT / "results" / "difficulty_detail.csv",
            cutoff_hz=args.difficulty_cutoff_hz,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
