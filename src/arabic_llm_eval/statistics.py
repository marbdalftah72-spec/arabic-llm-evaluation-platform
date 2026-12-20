"""Descriptive statistics, bootstrap confidence intervals, paired comparison."""
from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence

from .utils import safe_div


def mean(values: Sequence[float]) -> float:
    return safe_div(sum(values), len(values))


def median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def stdev(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[int(rank)])
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def describe(values: Sequence[float]) -> Dict[str, float]:
    vals = [float(v) for v in values]
    return {
        "n": float(len(vals)),
        "mean": mean(vals),
        "median": median(vals),
        "stdev": stdev(vals),
        "min": min(vals) if vals else 0.0,
        "max": max(vals) if vals else 0.0,
        "p25": percentile(vals, 25),
        "p75": percentile(vals, 75),
        "p95": percentile(vals, 95),
    }


def bootstrap_ci(values: Sequence[float], *, iterations: int = 1000,
                 confidence: float = 0.95, seed: int = 42) -> Dict[str, float]:
    """Deterministic (seeded) bootstrap CI for the mean."""
    vals = [float(v) for v in values]
    if not vals:
        return {"mean": 0.0, "low": 0.0, "high": 0.0, "confidence": confidence}
    rng = random.Random(seed)
    means = []
    n = len(vals)
    for _ in range(iterations):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    alpha = (1.0 - confidence) / 2.0
    return {
        "mean": mean(vals),
        "low": percentile(means, alpha * 100),
        "high": percentile(means, (1 - alpha) * 100),
        "confidence": confidence,
    }


def paired_comparison(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Compare two models on the same examples (win/tie/loss + mean diff)."""
    if len(a) != len(b):
        raise ValueError("paired comparison requires equal-length sequences")
    if not a:
        return {"n": 0.0, "mean_a": 0.0, "mean_b": 0.0, "mean_diff": 0.0,
                "wins_a": 0.0, "wins_b": 0.0, "ties": 0.0, "win_rate_a": 0.0}
    wins_a = sum(1 for x, y in zip(a, b) if x > y)
    wins_b = sum(1 for x, y in zip(a, b) if y > x)
    ties = len(a) - wins_a - wins_b
    return {
        "n": float(len(a)),
        "mean_a": mean(a),
        "mean_b": mean(b),
        "mean_diff": mean(a) - mean(b),
        "wins_a": float(wins_a),
        "wins_b": float(wins_b),
        "ties": float(ties),
        "win_rate_a": safe_div(wins_a + 0.5 * ties, len(a)),
    }


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    pooled = math.sqrt(((len(a) - 1) * stdev(a) ** 2 + (len(b) - 1) * stdev(b) ** 2)
                       / (len(a) + len(b) - 2))
    return safe_div(mean(a) - mean(b), pooled)
