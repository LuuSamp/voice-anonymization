"""Feature extractor registry (id → extractor; axis specs for JSON)."""

from __future__ import annotations

from typing import Iterable

from src.evaluation.features.base import FeatureExtractor, FeatureSpec
from src.evaluation.features.embedder import NoOpEmbedder
from src.evaluation.features.separation import SeparationFeatureExtractor


_REGISTRY: dict[str, FeatureExtractor] = {}


def register(extractor: FeatureExtractor) -> FeatureExtractor:
    _REGISTRY[extractor.id] = extractor
    return extractor


def get(extractor_id: str) -> FeatureExtractor:
    try:
        return _REGISTRY[extractor_id]
    except KeyError as exc:
        raise KeyError(f"Unknown feature extractor: {extractor_id!r}") from exc


def list_extractors() -> list[str]:
    return sorted(_REGISTRY)


def all_specs(extractor_ids: Iterable[str] | None = None) -> list[FeatureSpec]:
    """Deduplicated FeatureSpec list (first registration wins per feature id)."""
    ids = list(extractor_ids) if extractor_ids is not None else list_extractors()
    seen: set[str] = set()
    out: list[FeatureSpec] = []
    for eid in ids:
        for spec in get(eid).specs:
            if spec.id in seen:
                continue
            seen.add(spec.id)
            out.append(spec)
    return out


def axes_dict(extractor_ids: Iterable[str] | None = None) -> dict[str, dict[str, str]]:
    """JSON-ready axes metadata keyed by feature id."""
    return {
        spec.id: {"label": spec.label, "unit": spec.unit, "better": spec.better}
        for spec in all_specs(extractor_ids)
    }


def default_registry(*, cutoff_hz: float = 2000.0) -> None:
    """Register built-in extractors (idempotent)."""
    register(SeparationFeatureExtractor(cutoff_hz=cutoff_hz))
    register(NoOpEmbedder())


# Populate defaults on import so ``from …registry import get`` works out of the box.
default_registry()
