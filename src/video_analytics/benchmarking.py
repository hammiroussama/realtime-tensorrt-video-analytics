from __future__ import annotations

import math
import statistics
from collections.abc import Iterable


def percentile(values: list[float], percentage: float) -> float:
    if not values:
        raise ValueError("Cannot calculate a percentile from an empty sample")
    if not 0 <= percentage <= 100:
        raise ValueError("Percentage must be between 0 and 100")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * percentage / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarize_latencies(milliseconds: Iterable[float]) -> dict[str, float | int]:
    values = [float(value) for value in milliseconds]
    if not values:
        raise ValueError("At least one latency measurement is required")
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("Latency measurements must be finite and positive")
    mean_ms = statistics.fmean(values)
    return {
        "samples": len(values),
        "mean_ms": mean_ms,
        "median_ms": statistics.median(values),
        "p95_ms": percentile(values, 95),
        "stdev_ms": statistics.pstdev(values),
        "throughput_fps": 1000.0 / mean_ms,
    }
