#!/usr/bin/env python3
"""Export UI/public/difficulty.json from catalog samples + eval_pairs GT stems.

Joins each catalog ``(model, id)`` to ``eval_pairs_sources_*.csv`` via
``tier_XXXXXX`` ↔ mix stem, loads mix / voice_ref / voice_est, and runs the
separation feature registry (BSS + band SDR). Optionally embeds the separation
residual (default ``residual_logmel_stats_v2``) and writes per-model PCA +
UMAP-8 / UMAP-15 coords.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _common import REPO_ROOT, ensure_repo_on_path

ensure_repo_on_path()

import numpy as np
import soundfile as sf

from src.evaluation.difficulty_evaluation import extract_sample_features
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
from src.evaluation.features.registry import axes_dict, default_registry, register
from src.evaluation.features.separation import SeparationFeatureExtractor

# Default after 2026-09-11 geometry spike: mean+std, magnitude preserved.
DEFAULT_EMBEDDER_ID = ResidualLogMelStatsEmbedder.model_id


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


CLIP_RE = re.compile(r"^(sparse|moderate|dense|low|medium|high)_(\d+)$")
SNR_TIERS = frozenset({"low", "medium", "high"})
SOURCE_COUNT_TIERS = frozenset({"sparse", "moderate", "dense"})
ALL_TIERS = SNR_TIERS | SOURCE_COUNT_TIERS
DEFAULT_PAIRS = Path("data/processed/unet/eval_pairs_sources_all.csv")
DEFAULT_SNR_PAIRS = Path("data/processed/unet/eval_pairs_all.csv")
DEFAULT_CATALOG = Path("UI/public/catalog.json")
DEFAULT_OUT = Path("UI/public/difficulty.json")
DEFAULT_SAMPLES = Path("data/processed/ui_samples")


def _infer_data_generation(tier: str, explicit: str | None = None) -> str:
    if explicit in ("source_count", "snr"):
        return explicit
    if tier in SNR_TIERS:
        return "snr"
    return "source_count"


def _item_data_generation(item: dict) -> str | None:
    value = item.get("data_generation")
    return value if value else None


def _infer_tier_from_path(mix_path: Path, pairs_csv: Path | None = None) -> str | None:
    """Infer clip tier from mix path dirs or the pairs CSV filename."""
    parts_lower = [part.lower() for part in mix_path.parts]
    for tier in sorted(SNR_TIERS):
        if f"mixes_eval_{tier}" in parts_lower:
            return tier
    for tier in sorted(SOURCE_COUNT_TIERS):
        if (
            f"mixes_sources_{tier}" in parts_lower
            or f"mixes_sources_train_{tier}" in parts_lower
        ):
            return tier

    if pairs_csv is not None:
        stem = pairs_csv.stem.lower()
        for tier in sorted(ALL_TIERS):
            if stem in {
                f"eval_pairs_{tier}",
                f"eval_pairs_sources_{tier}",
                f"manifest_eval_{tier}",
                f"manifest_sources_{tier}",
            } or stem.endswith(f"_{tier}"):
                return tier
    return None


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_pairs_index(paths: Path | list[Path]) -> dict[str, dict[str, str]]:
    """Map clip id ``tier_XXXXXX`` → pair row (source-count and/or SNR).

    Tier comes from ``source_count_tier`` / ``snr_tier`` when present; otherwise
    from the mix path (``mixes_eval_{tier}`` / ``mixes_sources_{tier}``) or the
    pairs CSV filename. SNR eval pair CSVs often omit ``snr_tier``.
    """
    if isinstance(paths, Path):
        path_list = [paths]
    else:
        path_list = list(paths)

    index: dict[str, dict[str, str]] = {}
    for path in path_list:
        if not path.is_file():
            print(f"Warning: pairs file not found, skipping {path}")
            continue
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                mix_path = Path(row.get("mix_wav") or "")
                tier = (
                    (row.get("source_count_tier") or "").strip().lower()
                    or (row.get("snr_tier") or "").strip().lower()
                    or (_infer_tier_from_path(mix_path, path) or "")
                )
                if tier and tier not in ALL_TIERS:
                    tier = ""
                stem = mix_path.stem
                suffix = stem.removeprefix("mix_") if stem.startswith("mix_") else stem
                if not tier or not suffix:
                    continue
                clip_id = f"{tier}_{suffix}"
                # Prefer zero-padded numeric form when possible.
                if suffix.isdigit():
                    clip_id = f"{tier}_{int(suffix):06d}"
                index[clip_id] = row
    return index


def _cluster_means(samples: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    for sample in samples:
        key = (str(sample.get("model") or ""), str(sample.get("tier") or ""))
        groups[key].append(sample["features"])

    clusters: list[dict] = []
    for (model, tier), feat_list in sorted(groups.items()):
        means: dict[str, float] = {}
        keys = sorted({k for feats in feat_list for k in feats})
        for k in keys:
            vals = [float(feats[k]) for feats in feat_list if k in feats]
            if vals:
                means[k] = float(sum(vals) / len(vals))
        clusters.append(
            {
                "id": tier,
                "model": model,
                "n": len(feat_list),
                "means": means,
            }
        )
    return clusters


def _apply_projections(samples: list[dict], *, no_umap: bool) -> tuple[bool, bool]:
    """Run PCA (+ optional UMAP presets). Returns (pca_ok, umap_ok)."""
    n_emb = apply_per_model_pca(samples)
    pca_ok = n_emb > 0
    if pca_ok:
        print(f"PCA: wrote emb_x/emb_y for {n_emb} samples (per model)")
    else:
        print("Warning: no embeddings to project")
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


def _build_payload(
    samples: list[dict],
    *,
    cutoff_hz: float,
    embedding_ok: bool,
    umap_ok: bool,
    dim: int | None,
    model_id: str | None,
) -> dict:
    if embedding_ok:
        defaults = {"x": "emb_x", "y": "emb_y", "color": "tier"}
        emb_meta = embedding_metadata(
            available=True,
            dim=dim,
            model_id=model_id,
            projection="pca",
            fit="per_model",
            projections=projections_metadata(include_umap=umap_ok),
        )
    else:
        defaults = {"x": "voice_sdr", "y": "band_sdr_gap", "color": "tier"}
        emb_meta = embedding_metadata(available=False)

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cutoff_hz": cutoff_hz,
        "defaults": defaults,
        "axes": merge_axes_with_embedding(
            axes_dict(["separation"]),
            include_embedding_axes=embedding_ok,
            include_umap_axes=umap_ok,
        ),
        "embedding": emb_meta,
        "samples": samples,
        "clusters": _cluster_means(samples),
    }


def reproject_difficulty(
    *,
    out_json: Path,
    no_umap: bool = False,
    out_csv: Path | None = None,
) -> dict:
    """Reload stored embeddings; rewrite PCA + UMAP coords (no audio)."""
    repo_root = REPO_ROOT
    out_json = _resolve_under(repo_root, out_json)
    if out_csv is not None:
        out_csv = _resolve_under(repo_root, out_csv)

    if not out_json.is_file():
        raise SystemExit(f"difficulty.json not found: {out_json}")

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    samples = payload.get("samples") or []
    if not samples:
        raise SystemExit("No samples in difficulty.json; nothing to reproject.")

    n_with_emb = sum(
        1
        for s in samples
        if isinstance(s.get("embedding"), (list, tuple)) and len(s["embedding"]) > 0
    )
    if n_with_emb == 0:
        raise SystemExit(
            "No stored embeddings in difficulty.json; cannot --reproject. "
            "Re-run a full export without --no-embedding."
        )

    emb_info = payload.get("embedding") or {}
    dim = emb_info.get("dim")
    model_id = emb_info.get("model_id")
    cutoff_hz = float(payload.get("cutoff_hz") or 2000.0)

    # Ensure separation axes are registered for merge.
    default_registry(cutoff_hz=cutoff_hz)

    embedding_ok, umap_ok = _apply_projections(samples, no_umap=no_umap)
    if not embedding_ok:
        raise SystemExit("Reproject failed: embeddings present but PCA wrote nothing.")

    new_payload = _build_payload(
        samples,
        cutoff_hz=cutoff_hz,
        embedding_ok=True,
        umap_ok=umap_ok,
        dim=dim,
        model_id=model_id,
    )
    # Preserve metric feature values already on samples; only coords/axes/meta change.
    out_json.write_text(json.dumps(new_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Reprojected {n_with_emb} embeddings → {out_json}")

    if out_csv is not None:
        detail_rows = [
            {
                "id": s["id"],
                "model": s["model"],
                "data_generation": s.get("data_generation"),
                "tier": s["tier"],
                "n_interferers": s.get("n_interferers"),
                "snr_tier": s.get("snr_tier"),
                **s["features"],
            }
            for s in samples
        ]
        _write_csv(out_csv, detail_rows)
        print(f"Wrote detail CSV → {out_csv}")

    return new_payload


def export_difficulty(
    *,
    catalog_path: Path,
    pairs_path: Path | list[Path],
    samples_dir: Path,
    out_json: Path,
    out_csv: Path | None,
    cutoff_hz: float,
    max_samples: int | None = None,
    no_embedding: bool = False,
    no_umap: bool = False,
    embedder_id: str = DEFAULT_EMBEDDER_ID,
) -> dict:
    repo_root = REPO_ROOT
    catalog_path = _resolve_under(repo_root, catalog_path)
    if isinstance(pairs_path, Path):
        pairs_paths = [_resolve_under(repo_root, pairs_path)]
    else:
        pairs_paths = [_resolve_under(repo_root, p) for p in pairs_path]
    samples_dir = _resolve_under(repo_root, samples_dir)
    out_json = _resolve_under(repo_root, out_json)
    if out_csv is not None:
        out_csv = _resolve_under(repo_root, out_csv)

    if not catalog_path.is_file():
        raise SystemExit(f"Catalog not found: {catalog_path}")
    if not any(p.is_file() for p in pairs_paths):
        raise SystemExit(
            "Eval pairs not found: " + ", ".join(str(p) for p in pairs_paths)
        )

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    items = catalog.get("items") or []
    pairs = _load_pairs_index(pairs_paths)
    if not pairs:
        raise SystemExit(
            "No eval pair rows loaded from: " + ", ".join(str(p) for p in pairs_paths)
        )

    embedder = None if no_embedding else get_residual_embedder(embedder_id)
    default_registry(cutoff_hz=cutoff_hz)
    register(SeparationFeatureExtractor(cutoff_hz=cutoff_hz, embedder=embedder))
    if embedder is not None:
        print(f"Embedder: {embedder.model_id} (dim={embedder.dim})")

    samples: list[dict] = []
    detail_rows: list[dict] = []
    skipped = 0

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

        voice_est_path = samples_dir / "models" / model / clip_id / "voice_est.wav"
        if not voice_est_path.is_file():
            # Fall back to public symlink layout.
            voice_est_path = (
                repo_root / "UI" / "public" / "audio" / "models" / model / clip_id / "voice_est.wav"
            )
        if not voice_est_path.is_file():
            print(f"Warning: missing voice_est for {model}/{clip_id}; skip")
            skipped += 1
            continue

        try:
            mix, sr = _load_mono(pair["mix_wav"])
            voice_ref, _ = _load_mono(pair["voice_wav"])
            voice_est, _ = _load_mono(voice_est_path)
        except FileNotFoundError as exc:
            print(f"Warning: {exc}; skip {model}/{clip_id}")
            skipped += 1
            continue

        tier = item.get("tier") or match.group(1)
        data_generation = _infer_data_generation(
            str(tier),
            _item_data_generation(item),
        )
        meta = {
            "id": clip_id,
            "model": model,
            "data_generation": data_generation,
            "tier": tier,
            "n_interferers": item.get("n_interferers"),
            "snr_tier": item.get("snr_tier") or pair.get("snr_tier"),
        }
        result = extract_sample_features(
            mix,
            voice_ref,
            voice_est,
            sr=sr,
            extractor_id="separation",
            metadata=meta,
        )

        sample = {
            "id": clip_id,
            "model": model,
            "data_generation": data_generation,
            "tier": meta["tier"],
            "n_interferers": int(meta["n_interferers"] or 0)
            if str(meta["n_interferers"] or "").isdigit()
            or isinstance(meta["n_interferers"], int)
            else meta["n_interferers"],
            "snr_tier": meta["snr_tier"],
            "features": {k: float(v) for k, v in result.features.items()},
            "embedding": result.embedding,
        }
        samples.append(sample)
        print(f"[{len(samples)}] {model}/{clip_id} voice_sdr={sample['features'].get('voice_sdr'):.2f}")

        if max_samples is not None and len(samples) >= max_samples:
            break

    if not samples:
        raise SystemExit("No samples exported; check catalog, pairs, and voice_est stems.")

    embedding_ok = False
    umap_ok = False
    if embedder is not None:
        embedding_ok, umap_ok = _apply_projections(samples, no_umap=no_umap)

    for sample in samples:
        detail_rows.append(
            {
                "id": sample["id"],
                "model": sample["model"],
                "data_generation": sample.get("data_generation"),
                "tier": sample["tier"],
                "n_interferers": sample["n_interferers"],
                "snr_tier": sample["snr_tier"],
                **sample["features"],
            }
        )

    payload = _build_payload(
        samples,
        cutoff_hz=cutoff_hz,
        embedding_ok=embedding_ok,
        umap_ok=umap_ok,
        dim=embedder.dim if embedder is not None else None,
        model_id=embedder.model_id if embedder is not None else None,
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
    p.add_argument(
        "--pairs",
        type=Path,
        action="append",
        dest="pairs",
        default=None,
        help=(
            "Eval pairs CSV (repeatable). Defaults to eval_pairs_sources_all.csv "
            "and eval_pairs_all.csv."
        ),
    )
    p.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES)
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    p.add_argument(
        "--out-csv",
        type=Path,
        default=Path("results/difficulty_detail.csv"),
        help="Optional per-sample metrics CSV (pass empty string to skip)",
    )
    p.add_argument("--cutoff-hz", type=float, default=2000.0)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument(
        "--no-embedding",
        action="store_true",
        help="Skip residual log-mel embedding + PCA + UMAP (metrics-only re-export)",
    )
    p.add_argument(
        "--embedder",
        type=str,
        default=DEFAULT_EMBEDDER_ID,
        choices=list_residual_embedder_ids(),
        help=(
            f"Residual embedder model_id (default: {DEFAULT_EMBEDDER_ID}). "
            "Use residual_logmel_v1 for the legacy L2 mean-pool baseline."
        ),
    )
    p.add_argument(
        "--no-umap",
        action="store_true",
        help="Skip UMAP-8 / UMAP-15 (still compute embeddings + PCA)",
    )
    p.add_argument(
        "--reproject",
        action="store_true",
        help="Reload stored embeddings from --out-json; rewrite PCA + UMAP (no audio)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_csv = args.out_csv
    if out_csv is not None and str(out_csv) in {"", "none", "None"}:
        out_csv = None

    if args.reproject:
        if args.no_embedding:
            raise SystemExit("--reproject needs stored embeddings; do not pass --no-embedding.")
        reproject_difficulty(
            out_json=args.out_json,
            no_umap=args.no_umap,
            out_csv=out_csv,
        )
        return 0

    pairs = args.pairs if args.pairs else [DEFAULT_PAIRS, DEFAULT_SNR_PAIRS]
    export_difficulty(
        catalog_path=args.catalog,
        pairs_path=pairs,
        samples_dir=args.samples_dir,
        out_json=args.out_json,
        out_csv=out_csv,
        cutoff_hz=args.cutoff_hz,
        max_samples=args.max_samples,
        no_embedding=args.no_embedding,
        no_umap=args.no_umap,
        embedder_id=args.embedder,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
