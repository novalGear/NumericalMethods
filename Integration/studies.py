"""Deterministic experiment inputs and measurements, without plotting or output I/O."""

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from math import log2, sin, tau, ulp
from operator import index
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from .problems import (
    SINC_INTEGRAL,
    SINGULAR_INTEGRAL,
    inverse_sqrt,
    sinc,
    transformed_inverse_sqrt,
)
from .quadrature import Rule, integrate, integrate_table
from .runge import refine, richardson

_TABLE = Path(__file__).with_name("data") / "vii_9_5a.csv"
_TOLERANCES = (1e-4, 1e-6, 1e-8)
_EFFICIENCY_MAX_REFINEMENTS = 14
_INTERIOR_RULES = (Rule.MIDPOINT, Rule.GAUSS2, Rule.GAUSS3, Rule.GAUSS4)
_ENDPOINT_RULES = (Rule.TRAPEZOID, Rule.SIMPSON)
_SPECIAL_RULES = (_INTERIOR_RULES[0], *_ENDPOINT_RULES, *_INTERIOR_RULES[1:])
_CUTOFFS = (1e-2, 1e-4, 1e-6)
_RESONANT_OMEGA = tau * 64


@dataclass(frozen=True)
class TabulatedRow:
    quantity: str
    rule: str
    n: int
    h: float
    value: float
    evaluations: int
    abs_error_to_sinc: float | None


@dataclass(frozen=True)
class QuadratureRow:
    rule: str
    n: int
    h: float
    evaluations: int
    value: float
    abs_error: float


@dataclass(frozen=True)
class SmoothRow(QuadratureRow):
    relative_error: float
    estimated_error: float | None
    observed_order: float | None
    median_seconds: float


@dataclass(frozen=True)
class EfficiencyRow:
    """One adaptive run; ``abs_error`` describes the raw (fine-grid) value."""

    rule: str
    n: int
    h: float
    evaluations: int
    value: float | None
    abs_error: float | None
    tolerance: float
    status: str
    refined: float | None
    estimated_error: float | None
    refined_abs_error: float | None


@dataclass(frozen=True)
class SingularRow(QuadratureRow):
    case: str
    epsilon: float | None
    cutoff_error: float
    quadrature_error: float


@dataclass(frozen=True)
class OscillatoryRow(QuadratureRow):
    omega: float
    steps_per_period: float
    aliasing: bool
    estimated_error: float | None


def _read_table(path: Path) -> tuple[list[float], list[float]]:
    x, y = [], []
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        try:
            if next(rows, None) != ["x", "f(x)"]:
                raise ValueError("table CSV header must be x,f(x)")
            for row in rows:
                try:
                    coordinate, value = map(float, row)
                except ValueError as exc:
                    raise ValueError(f"table CSV line {rows.line_num} needs two numeric fields") from exc
                x.append(coordinate)
                y.append(value)
        except csv.Error as exc:
            raise ValueError(f"invalid table CSV at line {rows.line_num}: {exc}") from exc
    return x, y


def tabulated() -> tuple[TabulatedRow, ...]:
    """Use the rounded data verbatim; Si(2) is only a comparison benchmark.

    Finite tabulated data do not determine an exact integral. The agreement
    between refined trapezoids and Simpson is a same-grid algebraic identity.
    """
    x, y = _read_table(_TABLE)
    fine = integrate_table(x, y, Rule.TRAPEZOID)
    simpson = integrate_table(x, y, Rule.SIMPSON)
    coarse = integrate_table(x[::2], y[::2], Rule.TRAPEZOID)
    correction = richardson(coarse.value, fine.value, Rule.TRAPEZOID)

    def row(quantity, rule, n, value, evaluations=0, compare=True):
        return TabulatedRow(
            quantity, rule.value, n, float((x[-1] - x[0]) / n), value,
            evaluations, abs(value - SINC_INTEGRAL) if compare else None,
        )

    n = len(x) - 1
    trap = Rule.TRAPEZOID
    return (
        row("trapezoid_coarse", trap, n // 2, coarse.value, coarse.evaluations),
        row("trapezoid_fine", trap, n, fine.value, fine.evaluations),
        row("correction", trap, n, correction.correction, compare=False),
        row("estimated_error", trap, n, correction.estimated_error, compare=False),
        row("trapezoid_refined", trap, n, correction.refined),
        row("simpson", Rule.SIMPSON, n, simpson.value, simpson.evaluations),
    )


def _positive_integer(value, name):
    if not isinstance(value, (bool, np.bool_)):
        try:
            result = index(value)
        except TypeError:
            pass
        else:
            if result > 0:
                return result
    raise ValueError(f"{name} must be a positive integer")


def _panels(ns):
    return sorted({_positive_integer(n, "n") for n in ns})


def _valid_panels(panels, rule):
    return (n for n in panels if rule != Rule.SIMPSON or n % 2 == 0)


def _timed_sinc(n, rule, repeats):
    durations = []
    for _ in range(repeats):
        start = perf_counter()
        result = integrate(sinc, 0.0, 2.0, n, rule)
        durations.append(perf_counter() - start)
    return result, median(durations)


def _sinc_error(value: float | None) -> float | None:
    return None if value is None else abs(value - SINC_INTEGRAL)


def _observed_order(n, slopes):
    # Use only exact grid doublings and ignore the floating-point noise floor.
    # Confirm a slope against an adjacent slope rather than forcing agreement
    # with a rule's theoretical order (which would hide superconvergence).
    slope = slopes.get(n)
    if slope is None or slope <= 0:
        return None
    # Each key is the fine panel count of an exact doubling, so n is even.
    for k in (n // 2, 2 * n):
        other = slopes.get(k)
        if other is not None and other > 0 and abs(other - slope) <= 0.5:
            return slope
    return None


def smooth(
    ns: Iterable[int], *, timing_repeats: int,
) -> tuple[tuple[SmoothRow, ...], tuple[EfficiencyRow, ...]]:
    """Study analytic sinc on [0, 2] and refinement at three fixed tolerances.

    Sizes are sorted and deduplicated; odd sizes are skipped for Simpson.
    Curve evaluation counts describe one integration, not the timing repeats.
    Efficiency evaluation counts describe the entire refinement run.
    Each run allows at most 14 doublings: left and right rectangles meet
    1e-4, but report ``budget_exhausted`` at 1e-6 and 1e-8.
    Runge estimates assume an asymptotic error law and are only computed on
    available pairs with an exact factor of two between panel counts.
    An observed order needs two consecutive doublings with positive slopes
    above the error noise floor that agree within 0.5.
    """
    panels = _panels(ns)
    repeats = _positive_integer(timing_repeats, "timing_repeats")
    rows = []
    efficiency = []
    floor = 16 * ulp(SINC_INTEGRAL)
    for rule in Rule:
        measurements = {n: _timed_sinc(n, rule, repeats) for n in _valid_panels(panels, rule)}
        errors = {n: abs(result.value - SINC_INTEGRAL) for n, (result, _) in measurements.items()}
        slopes = {
            n: log2(errors[n // 2] / error)
            for n, error in errors.items()
            if n % 2 == 0 and error > floor and errors.get(n // 2, 0.0) > floor
        }
        for n, (result, seconds) in measurements.items():
            coarse = measurements.get(n // 2) if n % 2 == 0 else None
            estimate = None if coarse is None else richardson(
                coarse[0].value, result.value, rule,
            ).estimated_error
            rows.append(SmoothRow(
                rule.value, n, 2.0 / n, result.evaluations, result.value, errors[n],
                errors[n] / abs(SINC_INTEGRAL), estimate,
                _observed_order(n, slopes), seconds,
            ))
        for tolerance in _TOLERANCES:
            result = refine(
                sinc, 0.0, 2.0, rule, tolerance, max_refinements=_EFFICIENCY_MAX_REFINEMENTS,
            )
            efficiency.append(EfficiencyRow(
                rule.value, result.n, 2.0 / result.n, result.evaluations, result.value,
                _sinc_error(result.value), tolerance, result.status,
                result.refined, result.estimated_error, _sinc_error(result.refined),
            ))
    return tuple(rows), tuple(efficiency)


def singular(ns: Iterable[int]) -> tuple[SingularRow, ...]:
    """Fallback example (not a numbered VII.9 problem): x^(-1/2) on [0, 1].

    The usual smooth-integrand order and Runge estimates may fail on direct
    grids. For cutoff rows the two error magnitudes need not add: quadrature
    error can partially cancel the missing contribution from [0, epsilon].
    """
    panels = _panels(ns)
    rows = []

    def add_case(case, f, rules, epsilon=None):
        a = 0.0 if epsilon is None else epsilon
        cutoff_error = SINGULAR_INTEGRAL * a**0.5
        reference = SINGULAR_INTEGRAL - cutoff_error
        for rule in rules:
            for n in _valid_panels(panels, rule):
                result = integrate(f, a, 1.0, n, rule)
                rows.append(SingularRow(
                    rule.value, n, (1.0 - a) / n, result.evaluations, result.value,
                    abs(result.value - SINGULAR_INTEGRAL), case, epsilon, cutoff_error,
                    abs(result.value - reference),
                ))

    add_case("direct", inverse_sqrt, _INTERIOR_RULES)
    add_case("transformed", transformed_inverse_sqrt, _SPECIAL_RULES)
    for epsilon in _CUTOFFS:
        add_case("cutoff", inverse_sqrt, _ENDPOINT_RULES, epsilon)
    return tuple(rows)


def oscillatory(ns: Iterable[int]) -> tuple[OscillatoryRow, ...]:
    """Fallback example: cos(omega*x) on [0, 1], including 64 full cycles.

    ``aliasing`` flags grids at or below two panels per period. It is a
    grid-resolution warning, not a diagnosis for each rule's sample nodes.
    The 64-cycle case always includes n=16 and n=32. On those trapezoid grids,
    the sampled values are all near one, so the Runge estimate can incorrectly
    be near zero.
    """
    panels = _panels(ns)
    resonant_panels = sorted(set(panels).union((16, 32)))
    rows = []
    for omega in (10.0, 100.0, 1000.0, _RESONANT_OMEGA):
        resonant = omega == _RESONANT_OMEGA
        reference = 0.0 if resonant else sin(omega) / omega
        case_panels = resonant_panels if resonant else panels

        def integrand(x):
            return np.cos(omega * x)

        for rule in _SPECIAL_RULES:
            values = {}
            for n in _valid_panels(case_panels, rule):
                h = 1.0 / n
                steps = n / (omega / tau)  # 2π / (omega*h)
                result = integrate(integrand, 0.0, 1.0, n, rule)
                coarse = values.get(n // 2) if n % 2 == 0 else None
                estimate = None if coarse is None else richardson(
                    coarse, result.value, rule,
                ).estimated_error
                values[n] = result.value
                rows.append(OscillatoryRow(
                    rule.value, n, h, result.evaluations, result.value,
                    abs(result.value - reference), omega, steps, steps <= 2.0, estimate,
                ))
    return tuple(rows)
