"""Types for source separation evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class SeparationInputs:
    mix: np.ndarray
    voice_ref: np.ndarray
    voice_est: np.ndarray
    sr: int = 16000
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SeparationScores:
    voice: dict[str, float]
    background: dict[str, float]
    mean: dict[str, float]
    ibm: dict[str, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def flat_dict(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for prefix, block in (
            ("voice", self.voice),
            ("background", self.background),
            ("mean", self.mean),
        ):
            for k, v in block.items():
                out[f"{prefix}_{k}" if not k.startswith(prefix) else k] = v
        if self.ibm:
            out.update(self.ibm)
        return out


@dataclass
class SeparationReport:
    items: list[SeparationScores]
    summary: dict[str, Any]
    group_summaries: dict[str, dict[str, tuple[float, float]]] | None = None

    def to_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for scores in self.items:
            row = {**scores.metadata, **scores.flat_dict()}
            rows.append(row)
        return rows
