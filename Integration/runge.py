"""Runge error estimates and Richardson extrapolation for composite rules."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal

from .quadrature import Rule, _GridExhausted, _Integrand, _bounds, _count, integrate

__all__ = ['richardson', 'refine']

_ORDER = {
    Rule.LEFT: 1,
    Rule.RIGHT: 1,
    Rule.MIDPOINT: 2,
    Rule.TRAPEZOID: 2,
    Rule.SIMPSON: 4,
    Rule.GAUSS2: 4,
    Rule.GAUSS3: 6,
    Rule.GAUSS4: 8,
}


@dataclass(frozen=True)
class _Richardson:
    correction: float
    refined: float
    estimated_error: float


@dataclass(frozen=True)
class _Refinement:
    status: Literal['accepted', 'budget_exhausted', 'nonfinite', 'grid_exhausted']
    n: int
    evaluations: int
    value: float | None = None
    correction: float | None = None
    refined: float | None = None
    estimated_error: float | None = None


def richardson(coarse: float, fine: float, rule: Rule | str) -> _Richardson:
    """Extrapolate from step sizes 2h and h using the rule's error order.

    The estimated error applies to the raw fine value. It assumes the
    leading asymptotic error term dominates; singularities and under-resolved
    oscillations can invalidate that estimate.
    """
    denominator = 2 ** _ORDER[Rule(rule)] - 1
    coarse, fine = float(coarse), float(fine)
    difference = fine - coarse
    if not isfinite(difference) and isfinite(coarse) and isfinite(fine):
        # The subtraction may overflow even if the scaled difference fits.
        correction = fine / denominator - coarse / denominator
    else:
        correction = difference / denominator
    return _Richardson(correction, fine + correction, abs(correction))


def refine(
    f: _Integrand, a: float, b: float, rule: Rule | str, tolerance: float,
    *, max_refinements: int = 12,
) -> _Refinement:
    """Double the panel count until the fine-grid error estimate meets tolerance.

    Start at two panels for Simpson and one for other rules. The budget counts
    doublings after the initial grid, and evaluations counts points on all
    sampled grids, including repeated points. The returned value is the raw
    fine estimate; it is absent if no finite fine value is available. If grid
    construction fails, retain the last completed result, if any. A zero-width
    interval is accepted immediately with zero error and no evaluations.
    """
    rule = Rule(rule)
    a, b = _bounds(a, b)
    tolerance = float(tolerance)
    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError('tolerance must be finite and positive')
    budget = _count(max_refinements, 'max_refinements', 0)
    n = 2 if rule == Rule.SIMPSON else 1
    if a == b:
        return _Refinement('accepted', n, 0, 0.0, 0.0, 0.0, 0.0)

    try:
        coarse = integrate(f, a, b, n, rule)
    except _GridExhausted:
        return _Refinement('grid_exhausted', n, 0)
    if not isfinite(coarse.value):
        return _Refinement('nonfinite', n, coarse.evaluations)

    result = _Refinement('budget_exhausted', n, coarse.evaluations)
    for _ in range(budget):
        n *= 2
        try:
            fine = integrate(f, a, b, n, rule)
        except _GridExhausted:
            return replace(result, status='grid_exhausted')
        evaluations = result.evaluations + fine.evaluations
        if not isfinite(fine.value):
            return _Refinement('nonfinite', n, evaluations)

        estimate = richardson(coarse.value, fine.value, rule)
        if not (isfinite(estimate.refined) and isfinite(estimate.estimated_error)):
            return _Refinement('nonfinite', n, evaluations, value=fine.value)
        status = 'accepted' if estimate.estimated_error <= tolerance else 'budget_exhausted'
        result = _Refinement(status, n, evaluations, fine.value, estimate.correction,
                             estimate.refined, estimate.estimated_error)
        if status == 'accepted':
            return result
        coarse = fine

    return result
