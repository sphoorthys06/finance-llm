"""Small, dependency-free statistics for comparing two models on the same questions."""
from __future__ import annotations

import math
import random


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion k/n (better than the plain +/- formula at small n)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p-value. b = questions only model A got right, c = only model B."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(a: list[bool], b: list[bool], iters: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (b - a) per question, with a 95% bootstrap interval. a and b are correct flags."""
    if len(a) != len(b):
        raise ValueError("a and b must be the same length")
    diffs = [int(y) - int(x) for x, y in zip(a, b)]
    n = len(diffs)
    mean = sum(diffs) / n
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return mean, means[int(0.025 * iters)], means[int(0.975 * iters) - 1]
