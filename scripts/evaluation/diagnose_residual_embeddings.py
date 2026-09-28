#!/usr/bin/env python3
"""Compare residual embedding candidates on existing difficulty catalog audio.

Reports geometry diagnostics (pairwise cosine, NN gaps, PCA↔metric corr, tier
centroid separation) for each residual ``model_id``. Used to pick a richer
handcrafted embedder before re-exporting ``difficulty.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
_EVAL_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
if str(_EVAL_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_SCRIPTS_DIR))

from _common import REPO_ROOT, ensure_repo_on_path

ensure_repo_on_path()

import numpy as np

import export_difficulty_catalog as edc  # noqa: E402
from src.evaluation.features.embedder import (  # noqa: E402
    get_residual_embedder,
    list_residual_embedder_ids,
)
from src.evaluation.features.projection import pca_project_2d  # noqa: E402

CLIP_RE = edc.CLIP_RE
DEFAULT_CATALOG = edc.DEFAULT_CATALOG
DEFAULT_PAIRS = edc.DEFAULT_PAIRS
DEFAULT_SAMPLES = edc.DEFAULT_SAMPLES
_load_mono = edc._load_mono
_load_pairs_index = edc._load_pairs_index
_resolve_under = edc._resolve_under

CANDIDATE_IDS = list_residual_embedder_ids()


def _cosine_matrix(x: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Pairwise cosine similarity for rows of ``x`` (does not assume unit norm)."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    u = x / norms
    return u @ u.T


def _geometry_stats(x: np.ndarray) -> dict[str, float]:
    n = x.shape[0]
    if n < 2:
        return {
            "n": float(n),
            "mean_pairwise_cosine": float("nan"),
            "median_nn_cosine": float("nan"),
            "cos_dist_nn3": float("nan"),
            "cos_dist_nn8": float("nan"),
            "cos_dist_nn15": float("nan"),
        }
    sim = _cosine_matrix(x)
    # Exclude diagonal for pairwise mean.
    mask = ~np.eye(n, dtype=bool)
    mean_pair = float(sim[mask].mean())

    # For each point: sorted similarities descending (self first).
    nn_cos: list[float] = []
    dist_k = {3: [], 8: [], 15: []}
    for i in range(n):
        order = np.argsort(-sim[i])
        # order[0] is self
        if n >= 2:
            nn_cos.append(float(sim[i, order[1]]))
        for k in dist_k:
            if n > k:
                dist_k[k].append(float(1.0 - sim[i, order[k]]))

    def _med(vals: list[float]) -> float:
        return float(np.median(vals)) if vals else float("nan")

    return {
        "n": float(n),
        "mean_pairwise_cosine": mean_pair,
        "median_nn_cosine": _med(nn_cos),
        "cos_dist_nn3": _med(dist_k[3]),
        "cos_dist_nn8": _med(dist_k[8]),
        "cos_dist_nn15": _med(dist_k[15]),
    }


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or b.size < 3:
        return float("nan")
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _tier_centroid_separation(x: np.ndarray, tiers: list[str]) -> dict[str, float]:
    """Mean pairwise cosine between tier centroids (lower ⇒ more separated)."""
    by_tier: dict[str, list[np.ndarray]] = defaultdict(list)
    for row, tier in zip(x, tiers):
        by_tier[str(tier)].append(row)
    centroids: dict[str, np.ndarray] = {}
    for tier, rows in by_tier.items():
        if not rows:
            continue
        c = np.mean(np.stack(rows, axis=0), axis=0)
        nrm = float(np.linalg.norm(c))
        centroids[tier] = c / nrm if nrm > 1e-12 else c

    keys = sorted(centroids)
    if len(keys) < 2:
        return {"mean_inter_tier_centroid_cosine": float("nan"), "n_tiers": float(len(keys))}

    sims: list[float] = []
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            sims.append(float(np.dot(centroids[a], centroids[b])))
    return {
        "mean_inter_tier_centroid_cosine": float(np.mean(sims)),
        "n_tiers": float(len(keys)),
    }


def _pca_metric_corrs(
    x: np.ndarray,
    voice_sdr: np.ndarray,
    band_gap: np.ndarray,
) -> dict[str, float]:
    coords = pca_project_2d(x)
    return {
        "corr_pca1_voice_sdr": _corr(coords[:, 0], voice_sdr),
        "corr_pca2_voice_sdr": _corr(coords[:, 1], voice_sdr),
        "corr_pca1_band_sdr_gap": _corr(coords[:, 0], band_gap),
        "corr_pca2_band_sdr_gap": _corr(coords[:, 1], band_gap),
    }


def _load_catalog_rows(
    *,
    catalog_path: Path,
    pairs_path: Path,
    samples_dir: Path,
    model_filter: str | None,
    max_samples: int | None,
) -> list[dict]:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    items = catalog.get("items") or []
    pairs = _load_pairs_index(pairs_path)
    rows: list[dict] = []
    skipped = 0

    for item in items:
        clip_id = item.get("id") or ""
        model = item.get("model") or "unknown"
        if model_filter and model != model_filter:
            continue
        match = CLIP_RE.match(clip_id)
        if not match:
            skipped += 1
            continue
        pair = pairs.get(clip_id)
        if pair is None:
            skipped += 1
            continue

        voice_est_path = samples_dir / "models" / model / clip_id / "voice_est.wav"
        if not voice_est_path.is_file():
            voice_est_path = (
                REPO_ROOT / "UI" / "public" / "audio" / "models" / model / clip_id / "voice_est.wav"
            )
        if not voice_est_path.is_file():
            skipped += 1
            continue

        try:
            mix, sr = _load_mono(pair["mix_wav"])
            voice_ref, _ = _load_mono(pair["voice_wav"])
            voice_est, _ = _load_mono(voice_est_path)
        except FileNotFoundError:
            skipped += 1
            continue

        rows.append(
            {
                "id": clip_id,
                "model": model,
                "tier": item.get("tier") or match.group(1),
                "mix": mix,
                "voice_ref": voice_ref,
                "voice_est": voice_est,
                "sr": sr,
            }
        )
        if max_samples is not None and len(rows) >= max_samples:
            break

    print(f"Loaded {len(rows)} audio rows ({skipped} skipped)")
    return rows


def _attach_metrics_from_difficulty(rows: list[dict], difficulty_path: Path) -> None:
    """Fill voice_sdr / band_sdr_gap from an existing difficulty.json when present."""
    if not difficulty_path.is_file():
        print(f"Warning: no difficulty.json at {difficulty_path}; metrics corrs skipped")
        return
    payload = json.loads(difficulty_path.read_text(encoding="utf-8"))
    index = {
        (s.get("model"), s.get("id")): s.get("features") or {}
        for s in (payload.get("samples") or [])
    }
    hit = 0
    for row in rows:
        feats = index.get((row["model"], row["id"]))
        if not feats:
            continue
        row["voice_sdr"] = feats.get("voice_sdr")
        row["band_sdr_gap"] = feats.get("band_sdr_gap")
        hit += 1
    print(f"Attached metrics for {hit}/{len(rows)} rows from {difficulty_path}")


def diagnose_model(
    rows: list[dict],
    *,
    embedder_id: str,
    model_name: str,
) -> dict[str, float | str]:
    subset = [r for r in rows if r["model"] == model_name]
    embedder = get_residual_embedder(embedder_id)
    vectors: list[np.ndarray] = []
    tiers: list[str] = []
    sdrs: list[float] = []
    gaps: list[float] = []

    for row in subset:
        emb = embedder.embed(
            mix=row["mix"],
            voice_ref=row["voice_ref"],
            voice_est=row["voice_est"],
            sr=int(row["sr"]),
        )
        if emb is None:
            continue
        vectors.append(np.asarray(emb, dtype=np.float64))
        tiers.append(str(row["tier"]))
        if row.get("voice_sdr") is not None:
            sdrs.append(float(row["voice_sdr"]))
        if row.get("band_sdr_gap") is not None:
            gaps.append(float(row["band_sdr_gap"]))

    if not vectors:
        return {"model_id": embedder_id, "separator": model_name, "n": 0.0}

    x = np.stack(vectors, axis=0)
    out: dict[str, float | str] = {
        "model_id": embedder_id,
        "separator": model_name,
        "dim": float(x.shape[1]),
    }
    out.update(_geometry_stats(x))
    out.update(_tier_centroid_separation(x, tiers))

    if len(sdrs) == len(vectors) and len(gaps) == len(vectors):
        out.update(
            _pca_metric_corrs(
                x,
                np.asarray(sdrs, dtype=np.float64),
                np.asarray(gaps, dtype=np.float64),
            )
        )
    return out


def _fmt(v: float | str) -> str:
    if isinstance(v, str):
        return v
    if v != v:  # NaN
        return "nan"
    return f"{v:.4f}"


def print_table(rows: list[dict[str, float | str]]) -> None:
    cols = [
        "separator",
        "model_id",
        "n",
        "dim",
        "mean_pairwise_cosine",
        "median_nn_cosine",
        "cos_dist_nn3",
        "cos_dist_nn8",
        "mean_inter_tier_centroid_cosine",
        "corr_pca1_voice_sdr",
        "corr_pca2_voice_sdr",
        "corr_pca1_band_sdr_gap",
    ]
    widths = {c: max(len(c), max(len(_fmt(r.get(c, "nan"))) for r in rows)) for c in cols}
    header = "  ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-" * len(header))
    for r in rows:
        print("  ".join(_fmt(r.get(c, "nan")).ljust(widths[c]) for c in cols))


def pick_winner(rows: list[dict[str, float | str]], *, separator: str = "unet_snr") -> str | None:
    """Apply plan win criteria on one separator; prefer simplest if close."""
    subset = [r for r in rows if r.get("separator") == separator and r.get("model_id") != "residual_logmel_v1"]
    baseline = next(
        (r for r in rows if r.get("separator") == separator and r.get("model_id") == "residual_logmel_v1"),
        None,
    )
    if baseline is None or not subset:
        return None

    base_cos = float(baseline.get("mean_pairwise_cosine", float("nan")))  # type: ignore[arg-type]
    base_tier = float(baseline.get("mean_inter_tier_centroid_cosine", float("nan")))  # type: ignore[arg-type]
    base_corr = abs(float(baseline.get("corr_pca1_voice_sdr", float("nan"))))  # type: ignore[arg-type]

    preference = {
        "residual_logmel_stats_v2": 0,
        "residual_logmel_energy_v2": 1,
        "residual_logmel_bands_v2": 2,
    }
    scored: list[tuple[float, int, str]] = []
    for r in subset:
        mid = str(r["model_id"])
        cos = float(r.get("mean_pairwise_cosine", float("nan")))  # type: ignore[arg-type]
        tier = float(r.get("mean_inter_tier_centroid_cosine", float("nan")))  # type: ignore[arg-type]
        corr = abs(float(r.get("corr_pca1_voice_sdr", float("nan"))))  # type: ignore[arg-type]
        cos_drop = (base_cos - cos) if (base_cos == base_cos and cos == cos) else 0.0
        tier_imp = (base_tier - tier) if (base_tier == base_tier and tier == tier) else 0.0
        corr_imp = (corr - base_corr) if (corr == corr and base_corr == base_corr) else 0.0
        # Material quality/layout link OR clear cosine drop.
        if corr_imp < 0.05 and cos_drop < 0.01 and tier_imp < 0.01:
            continue
        score = 2.0 * max(corr_imp, 0.0) + max(cos_drop, 0.0) + max(tier_imp, 0.0)
        scored.append((score, preference.get(mid, 9), mid))

    if not scored:
        return None
    scored.sort(key=lambda t: (-t[0], t[1]))
    return scored[0][2]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    p.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    p.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES)
    p.add_argument("--difficulty-json", type=Path, default=Path("UI/public/difficulty.json"))
    p.add_argument("--model", type=str, default=None, help="Optional separator filter (e.g. unet_snr)")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument(
        "--embedders",
        nargs="+",
        default=CANDIDATE_IDS,
        help=f"Embedder model_ids (default: all). Known: {', '.join(CANDIDATE_IDS)}",
    )
    p.add_argument("--out-json", type=Path, default=Path("results/residual_embedding_diagnostics.json"))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    catalog_path = _resolve_under(REPO_ROOT, args.catalog)
    pairs_path = _resolve_under(REPO_ROOT, args.pairs)
    samples_dir = _resolve_under(REPO_ROOT, args.samples_dir)
    difficulty_path = _resolve_under(REPO_ROOT, args.difficulty_json)
    out_json = _resolve_under(REPO_ROOT, args.out_json)

    rows = _load_catalog_rows(
        catalog_path=catalog_path,
        pairs_path=pairs_path,
        samples_dir=samples_dir,
        model_filter=args.model,
        max_samples=args.max_samples,
    )
    if not rows:
        raise SystemExit("No audio rows loaded.")
    _attach_metrics_from_difficulty(rows, difficulty_path)

    separators = sorted({r["model"] for r in rows})
    results: list[dict[str, float | str]] = []
    for sep in separators:
        for emb_id in args.embedders:
            print(f"Embedding {sep} with {emb_id} …")
            results.append(diagnose_model(rows, embedder_id=emb_id, model_name=sep))

    print()
    print_table(results)

    winner = pick_winner(results, separator="unet_snr" if "unet_snr" in separators else separators[0])
    print()
    if winner:
        print(f"Suggested winner (win criteria on primary separator): {winner}")
    else:
        print("Suggested winner: none met strict criteria; inspect table manually.")

    payload = {
        "candidates": results,
        "suggested_winner": winner,
        "embedders": list(args.embedders),
        "separators": separators,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
