"""Feature extractor protocol and shared types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol, Sequence


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata for one numeric feature that can become a plot axis."""

    id: str
    label: str
    unit: str = ""
    better: str = "higher"  # higher | lower | near_zero


@dataclass(frozen=True)
class SampleFeatures:
    """Flat feature map for one mix sample (+ optional embedding hook)."""

    features: dict[str, float]
    embedding: list[float] | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def axis_dict(self) -> dict[str, float]:
        return dict(self.features)


class FeatureExtractor(Protocol):
    """Named extractor → flat feature dict (+ optional embedding)."""

    id: str
    specs: Sequence[FeatureSpec]

    def extract(
        self,
        *,
        mix: object,
        voice_ref: object,
        voice_est: object,
        sr: int = 16000,
        metadata: Mapping[str, object] | None = None,
    ) -> SampleFeatures: ...
