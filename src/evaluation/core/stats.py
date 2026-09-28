"""Aggregate metric rows into mean and standard deviation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(np.mean(arr)), float(np.std(arr, ddof=1))


def summarize(
    rows: Sequence[dict[str, Any]],
    metric_keys: Sequence[str],
    group_by: str | None = None,
) -> dict[str, Any]:
    """Summarize metric columns, optionally grouped by a metadata key."""
    if not rows:
        return {}

    if group_by is None:
        out: dict[str, tuple[float, float]] = {}
        for key in metric_keys:
            vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
            if vals:
                out[key] = _mean_std(vals)
        return {"all": out}

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        label = str(row.get(group_by, "unknown"))
        groups[label].append(row)

    result: dict[str, dict[str, tuple[float, float]]] = {}
    for label, group_rows in sorted(groups.items()):
        group_stats: dict[str, tuple[float, float]] = {}
        for key in metric_keys:
            vals = [float(r[key]) for r in group_rows if key in r and r[key] is not None]
            if vals:
                group_stats[key] = _mean_std(vals)
        result[label] = group_stats
    return result
