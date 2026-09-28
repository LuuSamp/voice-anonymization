"""Load named train sets and served model registries from YAML configs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_SETS = REPO_ROOT / "configs" / "train_sets.yaml"
DEFAULT_MODELS = REPO_ROOT / "configs" / "models.yaml"


def _resolve_path(raw: str | Path, *, base: Path = REPO_ROOT) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = (base / path).resolve()
    return path


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


def load_train_sets(config_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    path = _resolve_path(config_path or DEFAULT_TRAIN_SETS)
    data = _load_yaml(path)
    raw = data.get("train_sets") or data
    if not isinstance(raw, dict):
        raise ValueError(f"train_sets mapping missing in {path}")
    out: dict[str, dict[str, Any]] = {}
    for set_id, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        out[str(set_id)] = {
            "id": str(set_id),
            "label": str(entry.get("label") or set_id),
            "manifest": _resolve_path(entry["manifest"]),
            "checkpoint_dir": _resolve_path(entry.get("checkpoint_dir") or f"checkpoints/{set_id}"),
        }
    return out


def resolve_train_set(
    train_set_id: str,
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    sets = load_train_sets(config_path)
    if train_set_id not in sets:
        known = ", ".join(sorted(sets)) or "(none)"
        raise KeyError(f"Unknown train set {train_set_id!r}; known: {known}")
    return sets[train_set_id]


def load_models_registry(config_path: str | Path | None = None) -> dict[str, Any]:
    path = _resolve_path(config_path or DEFAULT_MODELS)
    data = _load_yaml(path)
    raw_models = data.get("models") or {}
    if not isinstance(raw_models, dict):
        raise ValueError(f"models mapping missing in {path}")
    default_id = str(data.get("default") or "").strip() or None
    models: dict[str, dict[str, Any]] = {}
    for model_id, entry in raw_models.items():
        if not isinstance(entry, dict):
            continue
        ckpt = _resolve_path(entry["checkpoint"])
        models[str(model_id)] = {
            "id": str(model_id),
            "label": str(entry.get("label") or model_id),
            "train_set": str(entry.get("train_set") or ""),
            "checkpoint": ckpt,
            "available": ckpt.is_file(),
        }
    if default_id is None and models:
        default_id = next(iter(models))
    if default_id and default_id not in models:
        default_id = next(iter(models), None)
    return {"default": default_id, "models": models, "config_path": path}
