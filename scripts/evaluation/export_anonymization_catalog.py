#!/usr/bin/env python3
"""Export UI/public/anonymization.json from catalog mix vs anonymized stems.

Joins each catalog ``(model, id)`` to ``eval_pairs_sources_*.csv`` via
``tier_XXXXXX``, scores privacy/utility tradeoff features (speaker drop,
scene retention, optional speech coverage), embeds the change residual
``anonymized − mix``, and writes per-model PCA + UMAP coords.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _common import REPO_ROOT, ensure_repo_on_path

ensure_repo_on_path()

import numpy as np
import soundfile as sf

from src.evaluation.anonymization_evaluation.evaluate import evaluate_mix_vs_anonymized
from src.evaluation.anonymization_evaluation.scene_classes import SONYC_SCENE_CLASS_NAMES
from src.evaluation.adapters.manifest import parse_speaker_id_from_path
from src.evaluation.adapters.scene_tagger import FixedSceneTagger, SonycAlignedSceneTagger
from src.evaluation.adapters.speaker_ecapa import EcapaSpeakerEmbedder, FixedSpeakerEmbedder
from src.evaluation.adapters.speaker_pool import (
    enroll_speakers,
    load_speaker_pool,
    save_speaker_pool,
)
from src.evaluation.blur_evaluation.types import SpeakerPool
from src.evaluation.features.embedder import (
    ResidualLogMelStatsEmbedder,
    get_residual_embedder,
    list_residual_embedder_ids,
)
from src.evaluation.features.projection import (
    apply_per_model_pca,
    apply_umap_presets,
    embedding_metadata,
    merge_axes_with_embedding,
    projections_metadata,
)

DEFAULT_EMBEDDER_ID = ResidualLogMelStatsEmbedder.model_id
DEFAULT_PAIRS = Path("data/processed/unet/eval_pairs_sources_all.csv")
DEFAULT_CATALOG = Path("UI/public/catalog.json")
DEFAULT_OUT = Path("UI/public/anonymization.json")
DEFAULT_SAMPLES = Path("data/processed/ui_samples")
DEFAULT_SPEAKER_POOL = Path("data/processed/anonymization/speaker_pool.npz")
DEFAULT_VOX_ROOT = Path("datasets/voxceleb1-audio-wav-files-for-india-celebrity")

CLIP_RE = re.compile(r"^(sparse|moderate|dense)_(\d+)$")

TRADEOFF_AXES: dict[str, dict[str, str]] = {
    "speaker_drop": {"label": "Speaker drop", "better": "higher"},
    "scene_retention": {"label": "Scene retention", "better": "higher"},
    "speaker_acc_mix": {"label": "Speaker acc (mix)"},
    "speaker_acc_anon": {"label": "Speaker acc (anon)"},
    "scene_macro_auprc_mix": {"label": "Scene macro-AUPRC (mix)"},
    "scene_macro_auprc_anon": {"label": "Scene macro-AUPRC (anon)"},
    "speech_coverage_anon": {"label": "Speech coverage (anon)"},
}

CHANGE_AXIS_LABELS: dict[str, str] = {
    "emb_x": "Change PC1",
    "emb_y": "Change PC2",
    "umap8_x": "Change UMAP-8 1",
    "umap8_y": "Change UMAP-8 2",
    "umap15_x": "Change UMAP-15 1",
    "umap15_y": "Change UMAP-15 2",
}


def json_safe_float(x: float | None) -> float | None:
    """Convert NaN/Inf to JSON ``null``; pass through finite floats."""
    if x is None:
        return None
    try:
        val = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return val


def build_anonymization_document(
    *,
    samples: list[dict],
    axes: dict,
    embedding: dict,
    generated_at: str | None,
) -> dict:
    return {
        "schema_version": 1,
        "generated_at": generated_at,
        "defaults": {"x": "speaker_drop", "y": "scene_retention", "color": "tier"},
        "axes": axes,
        "embedding": embedding,
        "samples": samples,
        "clusters": [],
    }


def _load_mono(path: str | Path, sr: int = 16000) -> tuple[np.ndarray, int]:
    """Load mono float32 audio without importing librosa/adapters."""
    resolved = Path(path)
    if not resolved.is_file():
        candidate = REPO_ROOT / path
        if candidate.is_file():
            resolved = candidate
        else:
            raise FileNotFoundError(f"Audio file not found: {path}")
    y, file_sr = sf.read(str(resolved), dtype="float32", always_2d=False)
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1).astype(np.float32)
    if int(file_sr) != sr and len(y) > 1:
        duration = len(y) / float(file_sr)
        n_out = max(1, int(round(duration * sr)))
        x_old = np.linspace(0.0, 1.0, num=len(y), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        y = np.interp(x_new, x_old, y).astype(np.float32)
    return y, sr


def _resolve_under(repo_root: Path, path: Path) -> Path:
    if path.is_absolute():
        return path
    return (repo_root / path).resolve()


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_pairs_index(path: Path) -> dict[str, dict[str, str]]:
    """Map clip id ``tier_XXXXXX`` → pair row."""
    index: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tier = (row.get("source_count_tier") or "").strip().lower()
            mix_path = Path(row.get("mix_wav") or "")
            stem = mix_path.stem
            suffix = stem.removeprefix("mix_") if stem.startswith("mix_") else stem
            if not tier or not suffix:
                continue
            clip_id = f"{tier}_{suffix}"
            if suffix.isdigit():
                clip_id = f"{tier}_{int(suffix):06d}"
            index[clip_id] = row
    return index


def _speaker_id_from_pair(row: Mapping[str, str], *, repo_root: Path) -> str | None:
    """Resolve VoxCeleb speaker id from speech/foreground path (follow symlinks)."""
    raw = (row.get("speech_source") or row.get("foreground_source") or "").strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_file():
        candidate = repo_root / path
        if candidate.is_file():
            path = candidate
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    return parse_speaker_id_from_path(str(resolved)) or parse_speaker_id_from_path(str(path))


def _scene_labels_from_item(item: Mapping[str, Any]) -> list[str]:
    labels: list[str] = []
    background = item.get("background") or {}
    if isinstance(background, dict):
        labels.extend(str(x) for x in (background.get("labels") or []))
    for interferer in item.get("interferers") or []:
        if isinstance(interferer, dict):
            labels.extend(str(x) for x in (interferer.get("labels") or []))
    return labels


def _public_wav_path(repo_root: Path, url_path: str | None) -> Path | None:
    if not url_path:
        return None
    text = str(url_path).lstrip("/")
    candidate = repo_root / "UI" / "public" / text
    return candidate if candidate.is_file() else None


def _resolve_anonymized_path(
    *,
    repo_root: Path,
    samples_dir: Path,
    model: str,
    clip_id: str,
    item: Mapping[str, Any],
) -> Path | None:
    candidates = [
        samples_dir / "models" / model / clip_id / "anonymized.wav",
        repo_root / "UI" / "public" / "audio" / "models" / model / clip_id / "anonymized.wav",
    ]
    stems = item.get("stems") or {}
    anon_stem = stems.get("anonymized") if isinstance(stems, dict) else None
    if isinstance(anon_stem, dict):
        pub = _public_wav_path(repo_root, anon_stem.get("wav"))
        if pub is not None:
            candidates.append(pub)
    pub = _public_wav_path(repo_root, item.get("anonymized"))
    if pub is not None:
        candidates.append(pub)
    for path in candidates:
        if path.is_file():
            return path
    return None


def _resolve_mix_path(
    *,
    repo_root: Path,
    pair: Mapping[str, str],
    model: str,
    clip_id: str,
    item: Mapping[str, Any],
) -> Path | None:
    mix_raw = (pair.get("mix_wav") or "").strip()
    if mix_raw:
        mix_path = Path(mix_raw)
        if mix_path.is_file():
            return mix_path
        candidate = repo_root / mix_path
        if candidate.is_file():
            return candidate
    candidates = [
        repo_root / "UI" / "public" / "audio" / "models" / model / clip_id / "original.wav",
    ]
    stems = item.get("stems") or {}
    mix_stem = stems.get("mix") if isinstance(stems, dict) else None
    if isinstance(mix_stem, dict):
        pub = _public_wav_path(repo_root, mix_stem.get("wav"))
        if pub is not None:
            candidates.append(pub)
    pub = _public_wav_path(repo_root, item.get("original"))
    if pub is not None:
        candidates.append(pub)
    for path in candidates:
        if path.is_file():
            return path
    return None


def _collect_vox_wavs_by_speaker(
    vox_root: Path,
    speaker_ids: Sequence[str],
    *,
    max_utts_per_spk: int = 5,
) -> dict[str, list[Path]]:
    wanted = set(speaker_ids)
    by_label: dict[str, list[Path]] = {spk: [] for spk in wanted}
    if not vox_root.is_dir() or not wanted:
        return {k: v for k, v in by_label.items() if v}
    for path in sorted(vox_root.rglob("*.wav")):
        spk = parse_speaker_id_from_path(str(path))
        if spk is None or spk not in wanted:
            continue
        bucket = by_label[spk]
        if len(bucket) >= max_utts_per_spk:
            continue
        bucket.append(path)
        if all(len(by_label[s]) >= max_utts_per_spk for s in wanted):
            break
    return {k: v for k, v in by_label.items() if v}


def _synthetic_pool(labels: Sequence[str], *, dim: int = 8) -> SpeakerPool:
    labels_list = list(labels)
    if not labels_list:
        return SpeakerPool(embeddings=np.zeros((0, dim), dtype=np.float64), labels=[])
    n = len(labels_list)
    emb = np.eye(n, dim, dtype=np.float64) if n <= dim else np.eye(n, dtype=np.float64)[:, :dim]
    if emb.shape[1] < dim:
        pad = np.zeros((n, dim - emb.shape[1]), dtype=np.float64)
        emb = np.concatenate([emb, pad], axis=1)
    return SpeakerPool(embeddings=emb, labels=labels_list)


def _relabel_change_axes(axes: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    out = {k: dict(v) for k, v in axes.items()}
    for key, label in CHANGE_AXIS_LABELS.items():
        if key in out:
            out[key]["label"] = label
            if key.startswith("emb_"):
                out[key]["better"] = "near_zero"
    return out


def _apply_projections(samples: list[dict], *, no_umap: bool) -> tuple[bool, bool]:
    n_emb = apply_per_model_pca(samples)
    pca_ok = n_emb > 0
    if pca_ok:
        print(f"PCA: wrote emb_x/emb_y for {n_emb} samples (per model)")
    else:
        print("Warning: no change embeddings to project")
        return False, False

    if no_umap:
        return True, False

    try:
        counts = apply_umap_presets(samples)
    except ImportError as exc:
        print(f"Warning: UMAP skipped ({exc})")
        return True, False

    umap_ok = counts.get("umap8", 0) > 0 or counts.get("umap15", 0) > 0
    if umap_ok:
        print(
            f"UMAP-8: {counts.get('umap8', 0)} samples; "
            f"UMAP-15: {counts.get('umap15', 0)} samples (per model)"
        )
    else:
        print("Warning: UMAP ran but wrote no coordinates")
    return True, umap_ok


def _features_for_json(feats: Mapping[str, float]) -> dict[str, float | None]:
    return {k: json_safe_float(v) for k, v in feats.items()}


def _ensure_speaker_pool(
    *,
    pool_path: Path,
    pairs: Mapping[str, dict[str, str]],
    embedder,
    vox_root: Path,
    rebuild: bool,
    dry_run: bool,
    max_utts_per_spk: int,
    repo_root: Path,
) -> SpeakerPool:
    if pool_path.is_file() and not rebuild:
        print(f"Speaker pool: load {pool_path}")
        return load_speaker_pool(pool_path)

    speaker_ids: list[str] = []
    seen: set[str] = set()
    for row in pairs.values():
        spk = _speaker_id_from_pair(row, repo_root=repo_root)
        if spk and spk not in seen:
            seen.add(spk)
            speaker_ids.append(spk)

    if dry_run:
        print(f"Speaker pool: dry-run synthetic ({len(speaker_ids)} speakers)")
        pool = _synthetic_pool(speaker_ids)
        save_speaker_pool(pool_path, pool.embeddings, pool.labels)
        return pool

    wavs_by_label = _collect_vox_wavs_by_speaker(
        vox_root, speaker_ids, max_utts_per_spk=max_utts_per_spk
    )
    missing = sorted(set(speaker_ids) - set(wavs_by_label))
    if missing:
        print(f"Warning: no VoxCeleb WAVs for {len(missing)} speakers (e.g. {missing[:5]})")
    if not wavs_by_label:
        raise SystemExit(
            f"Cannot build speaker pool: no enrollment WAVs under {vox_root}. "
            "Pass --vox-root, prebuild --speaker-pool, or use --dry-run."
        )
    print(f"Speaker pool: enroll {len(wavs_by_label)} speakers → {pool_path}")
    pool = enroll_speakers(embedder, wavs_by_label, max_utts_per_spk=max_utts_per_spk)
    save_speaker_pool(pool_path, pool.embeddings, pool.labels)
    return pool


def _build_backends(
    *,
    dry_run: bool,
    scene_checkpoint: Path | None,
    device: str,
    pool: SpeakerPool | None = None,
):
    detector = None
    if dry_run:
        dim = 8
        if pool is not None and pool.embeddings.ndim == 2 and pool.embeddings.shape[1] > 0:
            dim = int(pool.embeddings.shape[1])
        # Prefer the first enrolled vector so dry-run speaker_acc is defined.
        if pool is not None and len(pool.labels) > 0 and pool.embeddings.size > 0:
            vector = np.asarray(pool.embeddings[0], dtype=np.float64).reshape(-1)
        else:
            vector = np.ones(dim, dtype=np.float64)
        embedder = FixedSpeakerEmbedder(vector)
        scores = np.linspace(0.1, 0.9, num=len(SONYC_SCENE_CLASS_NAMES))
        tagger = FixedSceneTagger(scores)
        print("Backends: dry-run FixedSpeakerEmbedder + FixedSceneTagger")
        return embedder, tagger, detector

    embedder = EcapaSpeakerEmbedder(device=device)
    try:
        from src.evaluation.adapters.speech_detector import SileroSpeechDetector

        detector = SileroSpeechDetector()
    except Exception as exc:  # noqa: BLE001 — optional supporting metric
        print(f"Warning: Silero speech detector unavailable ({exc}); speech_coverage_anon=null")

    if scene_checkpoint is not None:
        tagger = SonycAlignedSceneTagger(checkpoint=str(scene_checkpoint), device=device)
        print(f"Scene tagger: checkpoint {scene_checkpoint}")
    else:
        scores = np.linspace(0.1, 0.9, num=len(SONYC_SCENE_CLASS_NAMES))
        tagger = FixedSceneTagger(scores)
        print(
            "Warning: no --scene-checkpoint; using FixedSceneTagger placeholders. "
            "Pass a real checkpoint for scene_retention science."
        )
    print(f"Speaker embedder: ECAPA ({device})")
    return embedder, tagger, detector


def export_anonymization(
    *,
    catalog_path: Path,
    pairs_path: Path,
    samples_dir: Path,
    out_json: Path,
    out_csv: Path | None = None,
    speaker_pool_path: Path = DEFAULT_SPEAKER_POOL,
    vox_root: Path = DEFAULT_VOX_ROOT,
    rebuild_speaker_pool: bool = False,
    dry_run: bool = False,
    scene_checkpoint: Path | None = None,
    max_samples: int | None = None,
    no_embedding: bool = False,
    no_umap: bool = False,
    embedder_id: str = DEFAULT_EMBEDDER_ID,
    device: str = "cpu",
    max_utts_per_spk: int = 5,
) -> dict:
    repo_root = REPO_ROOT
    catalog_path = _resolve_under(repo_root, catalog_path)
    pairs_path = _resolve_under(repo_root, pairs_path)
    samples_dir = _resolve_under(repo_root, samples_dir)
    out_json = _resolve_under(repo_root, out_json)
    speaker_pool_path = _resolve_under(repo_root, speaker_pool_path)
    vox_root = _resolve_under(repo_root, vox_root)
    if scene_checkpoint is not None:
        scene_checkpoint = _resolve_under(repo_root, scene_checkpoint)
    if out_csv is not None:
        out_csv = _resolve_under(repo_root, out_csv)

    if not catalog_path.is_file():
        raise SystemExit(f"Catalog not found: {catalog_path}")
    if not pairs_path.is_file():
        raise SystemExit(f"Eval pairs not found: {pairs_path}")

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    items = catalog.get("items") or []
    pairs = _load_pairs_index(pairs_path)

    # Dry-run always builds a synthetic pool (ignore cached ECAPA enrollments).
    if dry_run:
        pool = _ensure_speaker_pool(
            pool_path=speaker_pool_path,
            pairs=pairs,
            embedder=FixedSpeakerEmbedder(np.ones(8, dtype=np.float64)),
            vox_root=vox_root,
            rebuild=True,
            dry_run=True,
            max_utts_per_spk=max_utts_per_spk,
            repo_root=repo_root,
        )
        embedder, tagger, detector = _build_backends(
            dry_run=True,
            scene_checkpoint=None,
            device=device,
            pool=pool,
        )
    else:
        embedder, tagger, detector = _build_backends(
            dry_run=False,
            scene_checkpoint=scene_checkpoint,
            device=device,
        )
        pool = _ensure_speaker_pool(
            pool_path=speaker_pool_path,
            pairs=pairs,
            embedder=embedder,
            vox_root=vox_root,
            rebuild=rebuild_speaker_pool,
            dry_run=False,
            max_utts_per_spk=max_utts_per_spk,
            repo_root=repo_root,
        )
    if pool.embeddings.size == 0:
        raise SystemExit("Speaker pool is empty; cannot score speaker_drop.")

    residual_embedder = None if no_embedding else get_residual_embedder(embedder_id)
    if residual_embedder is not None:
        print(f"Change embedder: {residual_embedder.model_id} (dim={residual_embedder.dim})")

    samples: list[dict] = []
    detail_rows: list[dict] = []
    skipped = 0

    from src.evaluation.adapters.jams_speech import resolve_speech_intervals_for_row

    for item in items:
        clip_id = item.get("id") or ""
        model = item.get("model") or "unknown"
        match = CLIP_RE.match(clip_id)
        if not match:
            skipped += 1
            continue
        pair = pairs.get(clip_id)
        if pair is None:
            print(f"Warning: no eval pair for {clip_id}; skip")
            skipped += 1
            continue

        ref_spk = _speaker_id_from_pair(pair, repo_root=repo_root)
        if not ref_spk:
            print(f"Warning: no speaker id for {clip_id}; skip")
            skipped += 1
            continue
        if ref_spk not in pool.labels:
            print(f"Warning: speaker {ref_spk} not in pool for {clip_id}; skip")
            skipped += 1
            continue

        mix_path = _resolve_mix_path(
            repo_root=repo_root, pair=pair, model=model, clip_id=clip_id, item=item
        )
        anon_path = _resolve_anonymized_path(
            repo_root=repo_root,
            samples_dir=samples_dir,
            model=model,
            clip_id=clip_id,
            item=item,
        )
        if mix_path is None or anon_path is None:
            print(f"Warning: missing mix/anonymized for {model}/{clip_id}; skip")
            skipped += 1
            continue

        try:
            mix, sr = _load_mono(mix_path)
            anonymized, _ = _load_mono(anon_path)
        except FileNotFoundError as exc:
            print(f"Warning: {exc}; skip {model}/{clip_id}")
            skipped += 1
            continue

        speech_intervals = resolve_speech_intervals_for_row(pair, repo_root=repo_root)
        feats = evaluate_mix_vs_anonymized(
            mix=mix,
            anonymized=anonymized,
            sr=sr,
            reference_speaker_id=ref_spk,
            scene_labels=_scene_labels_from_item(item),
            embedder=embedder,
            pool=pool,
            tagger=tagger,
            detector=detector,
            speech_intervals=speech_intervals,
        )

        embedding: list[float] | None = None
        if residual_embedder is not None:
            embedding = residual_embedder.embed(
                mix=mix,
                voice_ref=mix,
                voice_est=anonymized,
                sr=sr,
            )

        n_interferers = item.get("n_interferers")
        if str(n_interferers or "").isdigit() or isinstance(n_interferers, int):
            n_interferers = int(n_interferers or 0)

        feature_json = _features_for_json(feats)
        sample = {
            "id": clip_id,
            "model": model,
            "tier": item.get("tier") or match.group(1),
            "n_interferers": n_interferers,
            "snr_tier": item.get("snr_tier") or pair.get("snr_tier"),
            "features": feature_json,
            "embedding": embedding,
        }
        samples.append(sample)
        drop = feature_json.get("speaker_drop")
        ret = feature_json.get("scene_retention")
        print(
            f"[{len(samples)}] {model}/{clip_id} "
            f"speaker_drop={drop} scene_retention={ret}"
        )

        if max_samples is not None and len(samples) >= max_samples:
            break

    if not samples:
        raise SystemExit("No samples exported; check catalog, pairs, and anonymized stems.")

    embedding_ok = False
    umap_ok = False
    if residual_embedder is not None:
        embedding_ok, umap_ok = _apply_projections(samples, no_umap=no_umap)

    # Projection helpers write finite floats into features; sanitize again for JSON.
    for sample in samples:
        sample["features"] = {
            k: json_safe_float(v) if isinstance(v, (int, float)) else v
            for k, v in sample["features"].items()
        }
        detail_rows.append(
            {
                "id": sample["id"],
                "model": sample["model"],
                "tier": sample["tier"],
                "n_interferers": sample["n_interferers"],
                "snr_tier": sample.get("snr_tier"),
                **{k: sample["features"].get(k) for k in sample["features"]},
            }
        )

    axes = _relabel_change_axes(
        merge_axes_with_embedding(
            TRADEOFF_AXES,
            include_embedding_axes=embedding_ok,
            include_umap_axes=umap_ok,
        )
    )
    emb_meta = embedding_metadata(
        available=embedding_ok,
        dim=residual_embedder.dim if residual_embedder is not None else None,
        model_id=residual_embedder.model_id if residual_embedder is not None else None,
        projection="pca" if embedding_ok else None,
        fit="per_model" if embedding_ok else None,
        projections=projections_metadata(include_umap=umap_ok) if embedding_ok else None,
    )

    payload = build_anonymization_document(
        samples=samples,
        axes=axes,
        embedding=emb_meta,
        generated_at=datetime.now(timezone.utc).isoformat(),
    )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(samples)} samples ({skipped} skipped) → {out_json}")

    if out_csv is not None:
        _write_csv(out_csv, detail_rows)
        print(f"Wrote detail CSV → {out_csv}")

    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    p.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    p.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES)
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    p.add_argument(
        "--out-csv",
        type=Path,
        default=Path("results/anonymization_detail.csv"),
        help="Optional per-sample metrics CSV (pass empty string to skip)",
    )
    p.add_argument("--speaker-pool", type=Path, default=DEFAULT_SPEAKER_POOL)
    p.add_argument(
        "--rebuild-speaker-pool",
        action="store_true",
        help="Ignore cached speaker_pool.npz and re-enroll from VoxCeleb",
    )
    p.add_argument("--vox-root", type=Path, default=DEFAULT_VOX_ROOT)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Use FixedSpeakerEmbedder / FixedSceneTagger (no SpeechBrain download)",
    )
    p.add_argument(
        "--scene-checkpoint",
        type=Path,
        default=None,
        help="Torch checkpoint for SonycAlignedSceneTagger",
    )
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--max-utts-per-spk", type=int, default=5)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument(
        "--no-embedding",
        action="store_true",
        help="Skip change residual embedding + PCA + UMAP",
    )
    p.add_argument(
        "--embedder",
        type=str,
        default=DEFAULT_EMBEDDER_ID,
        choices=list_residual_embedder_ids(),
        help=f"Change residual embedder model_id (default: {DEFAULT_EMBEDDER_ID})",
    )
    p.add_argument(
        "--no-umap",
        action="store_true",
        help="Skip UMAP-8 / UMAP-15 (still compute embeddings + PCA)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_csv = args.out_csv
    # ``Path("")`` becomes ``.`` under pathlib; treat that as "skip CSV".
    if out_csv is not None and str(out_csv) in {"", "none", "None", "."}:
        out_csv = None

    export_anonymization(
        catalog_path=args.catalog,
        pairs_path=args.pairs,
        samples_dir=args.samples_dir,
        out_json=args.out_json,
        out_csv=out_csv,
        speaker_pool_path=args.speaker_pool,
        vox_root=args.vox_root,
        rebuild_speaker_pool=args.rebuild_speaker_pool,
        dry_run=args.dry_run,
        scene_checkpoint=args.scene_checkpoint,
        max_samples=args.max_samples,
        no_embedding=args.no_embedding,
        no_umap=args.no_umap,
        embedder_id=args.embedder,
        device=args.device,
        max_utts_per_spk=args.max_utts_per_spk,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
