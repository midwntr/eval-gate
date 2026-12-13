from __future__ import annotations

import random
from collections import Counter
from typing import Iterable, Sequence


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return float(sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction)


def bootstrap_ci(
    values: Sequence[float],
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 12345,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of paired values."""
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    return percentile(means, alpha), percentile(means, 1.0 - alpha)


def paired_verdict(
    diffs: Sequence[float],
    margin: float = 0.0,
    confidence: float = 0.95,
    min_cases: int = 20,
    repeats: int = 1,
    min_repeats: int = 1,
    seed: int = 12345,
) -> tuple[str, float, float, float, list[str]]:
    """Return (verdict, mean_diff, ci_low, ci_high, reasons).

    A regression is only declared when the upper confidence bound is below
    -margin. A pass requires the lower bound to be at or above -margin. Anything
    else is inconclusive, never a forced call.
    """
    reasons: list[str] = []
    if len(diffs) < min_cases:
        reasons.append(f"too few cases: {len(diffs)} < {min_cases}")
        return "inconclusive", mean(diffs), 0.0, 0.0, reasons
    if repeats < min_repeats:
        reasons.append(f"too few repeats: {repeats} < {min_repeats}")
        return "inconclusive", mean(diffs), 0.0, 0.0, reasons

    avg = mean(diffs)
    low, high = bootstrap_ci(diffs, confidence=confidence, seed=seed)
    if high < -margin:
        reasons.append(
            f"significant regression: mean diff {avg:.3f}, "
            f"{int(confidence * 100)}% CI [{low:.3f}, {high:.3f}] below -{margin:.3f}"
        )
        return "fail", avg, low, high, reasons
    if low >= -margin:
        reasons.append(
            f"no significant regression: mean diff {avg:.3f}, "
            f"{int(confidence * 100)}% CI [{low:.3f}, {high:.3f}] within margin"
        )
        return "pass", avg, low, high, reasons
    reasons.append(
        f"inconclusive: mean diff {avg:.3f}, "
        f"{int(confidence * 100)}% CI [{low:.3f}, {high:.3f}] straddles -{margin:.3f}"
    )
    return "inconclusive", avg, low, high, reasons


def agreement(predicted: Iterable[int], truth: Iterable[int]) -> float:
    predicted = list(predicted)
    truth = list(truth)
    if not truth:
        return 0.0
    return sum(int(p == t) for p, t in zip(predicted, truth)) / len(truth)


def cohens_kappa(predicted: Iterable[int], truth: Iterable[int]) -> float:
    predicted = list(predicted)
    truth = list(truth)
    if not truth or len(predicted) != len(truth):
        return 0.0
    observed = agreement(predicted, truth)
    pred_counts = Counter(predicted)
    true_counts = Counter(truth)
    n = len(truth)
    expected = sum(
        (pred_counts[label] / n) * (true_counts[label] / n)
        for label in set(pred_counts) | set(true_counts)
    )
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def confusion(predicted: Sequence[int], truth: Sequence[int]) -> dict[str, int]:
    tp = sum(1 for p, t in zip(predicted, truth) if p == 1 and t == 1)
    tn = sum(1 for p, t in zip(predicted, truth) if p == 0 and t == 0)
    fp = sum(1 for p, t in zip(predicted, truth) if p == 1 and t == 0)
    fn = sum(1 for p, t in zip(predicted, truth) if p == 0 and t == 1)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}
