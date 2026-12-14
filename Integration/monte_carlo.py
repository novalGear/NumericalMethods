"""Mean-value Monte Carlo quadrature and a repeated sinc experiment."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import frexp, isfinite, sqrt
from numbers import Real
from operator import index

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .problems import SINC_INTEGRAL, sinc


@dataclass(frozen=True)
class MonteCarloEstimate:
    estimate: float
    se: float
    ci95: tuple[float, float]


@dataclass(frozen=True)
class StudyRecord:
    n: int
    rmse: float
    empirical_sd: float
    mean_se: float
    coverage: float
    repeats: int
    seed: int


def _integer_at_least(value: int, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    try:
        value = index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _interval(a: float, b: float) -> tuple[float, float, float]:
    if not isinstance(a, Real) or not isinstance(b, Real):
        raise TypeError("interval endpoints must be real numbers")
    left, right = float(a), float(b)
    width = right - left
    if not all(map(isfinite, (left, right, width))):
        raise ValueError("interval endpoints and their difference must be finite")
    return left, right, width


def sample_uniform(
    a: float, b: float, n: int, *, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Draw n uniform points using the supplied generator; bounds may be reversed."""
    n = _integer_at_least(n, "n", 2)
    left, right, _ = _interval(a, b)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    return rng.uniform(min(left, right), max(left, right), size=n)


def estimate_from_values(values: ArrayLike, a: float, b: float) -> MonteCarloEstimate:
    """Compute an estimate, sample-based SE and approximate normal 95% CI.

    The values must be a finite, real 1-D sample of size at least two,
    evaluated at independent uniform points between the endpoints. The SE
    requires finite population variance. Reversing the bounds changes the
    sign of the estimate, not the SE; equal bounds give zero.
    """
    _, _, width = _interval(a, b)
    sample = np.asarray(values)
    if sample.ndim != 1 or sample.size < 2:
        raise ValueError("values must be one-dimensional with at least two entries")
    if sample.dtype.kind not in "iuf":
        raise ValueError("values must be real numbers")
    sample = sample.astype(float, copy=False)
    if not np.all(np.isfinite(sample)):
        raise ValueError("values must be finite")
    if width == 0:
        return MonteCarloEstimate(0.0, 0.0, (0.0, 0.0))

    # Scale by a power of two before summing or squaring the sample.
    _, sample_exponent = frexp(float(np.max(np.abs(sample))))
    scaled = np.ldexp(sample, -sample_exponent)
    width_fraction, width_exponent = frexp(width)
    mean = float(scaled.mean())
    mean_se = float(scaled.std(ddof=1)) / sqrt(sample.size)

    # Form the interval endpoints before restoring scale, so an overflowing
    # margin does not hide a representable endpoint.
    exponent = sample_exponent + width_exponent
    scaled_estimate = width_fraction * mean
    scaled_se = abs(width_fraction) * mean_se
    margin = 1.96 * scaled_se
    with np.errstate(over="ignore"):
        estimate = float(np.ldexp(scaled_estimate, exponent))
        se = float(np.ldexp(scaled_se, exponent))
        low = float(np.ldexp(scaled_estimate - margin, exponent))
        high = float(np.ldexp(scaled_estimate + margin, exponent))
    return MonteCarloEstimate(estimate, se, (low, high))


def study(
    sample_counts: Iterable[int], *, repeats: int = 30, seed: int = 2026
) -> tuple[StudyRecord, ...]:
    """Summarize repeated Monte Carlo integrations of sinc on [0, 2].

    Each count and the repeat count must be at least two; the seed must be
    nonnegative. One child stream is spawned for each count in input order
    and then for each repeat within that count. Each repeat evaluates sinc
    at exactly n points. The same ordered counts, repeats and seed reproduce
    the records. Coverage is a fraction, and empirical SD uses ddof=1.
    """
    repeats = _integer_at_least(repeats, "repeats", 2)
    seed = _integer_at_least(seed, "seed", 0)
    counts = tuple(_integer_at_least(n, "sample count", 2) for n in sample_counts)
    if not counts:
        raise ValueError("sample_counts must not be empty")

    records = []
    root = np.random.SeedSequence(seed)
    for n, count_seed in zip(counts, root.spawn(len(counts))):
        estimates = np.empty(repeats)
        standard_errors = np.empty(repeats)
        covered = 0
        for i, repeat_seed in enumerate(count_seed.spawn(repeats)):
            points = sample_uniform(0.0, 2.0, n, rng=np.random.default_rng(repeat_seed))
            result = estimate_from_values(sinc(points), 0.0, 2.0)
            estimates[i] = result.estimate
            standard_errors[i] = result.se
            low, high = result.ci95
            covered += low <= SINC_INTEGRAL <= high

        errors = estimates - SINC_INTEGRAL
        records.append(
            StudyRecord(
                n=n,
                rmse=sqrt(float(np.mean(errors**2))),
                empirical_sd=float(estimates.std(ddof=1)),
                mean_se=float(standard_errors.mean()),
                coverage=covered / repeats,
                repeats=repeats,
                seed=seed,
            )
        )

    return tuple(records)
