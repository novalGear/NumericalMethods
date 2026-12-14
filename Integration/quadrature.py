"""Composite quadrature for real-valued functions and equally spaced tables."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite, sqrt
from operator import index
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ['Rule', 'integrate', 'integrate_table']


class Rule(str, Enum):
    LEFT = 'left'
    RIGHT = 'right'
    MIDPOINT = 'midpoint'
    TRAPEZOID = 'trapezoid'
    SIMPSON = 'simpson'
    GAUSS2 = 'gauss2'
    GAUSS3 = 'gauss3'
    GAUSS4 = 'gauss4'


@dataclass(frozen=True)
class _Result:
    value: float
    evaluations: int


class _GridExhausted(ValueError):
    """The requested quadrature grid cannot be represented."""


_Integrand = Callable[[NDArray[np.float64]], ArrayLike]
_PANEL_RTOL = 1e-6


def _interior_rule(nodes, weights):
    # Map from [-1, 1] to panel fractions in (0, 1).
    return (1 + np.array(nodes)) / 2, np.array(weights) / 2


_g2 = 1 / sqrt(3)
_g3 = sqrt(3 / 5)
_inner = sqrt((3 - 2 * sqrt(6 / 5)) / 7)
_outer = sqrt((3 + 2 * sqrt(6 / 5)) / 7)
_wi = (18 + sqrt(30)) / 36
_wo = (18 - sqrt(30)) / 36
_INTERIOR = {
    Rule.MIDPOINT: _interior_rule([0.0], [2.0]),
    Rule.GAUSS2: _interior_rule([-_g2, _g2], [1, 1]),
    Rule.GAUSS3: _interior_rule([-_g3, 0, _g3], [5 / 9, 8 / 9, 5 / 9]),
    Rule.GAUSS4: _interior_rule([-_outer, -_inner, _inner, _outer], [_wo, _wi, _wi, _wo]),
}


def _count(value: int, name: str, minimum: int) -> int:
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        count = index(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be an integer >= {minimum}') from exc
    if count < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return count


def _check_panels(n: int, rule: Rule) -> None:
    if rule == Rule.SIMPSON and n % 2:
        raise ValueError('Simpson requires an even number of panels')


def _bounds(a: float, b: float) -> tuple[float, float]:
    a, b = float(a), float(b)
    if not (isfinite(a) and isfinite(b)):
        raise ValueError('integration bounds must be finite')
    return a, b


def _real_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(values)
    if np.iscomplexobj(arr):
        raise ValueError(f'{name} must be real')
    return np.asarray(arr, dtype=np.float64)


def _closed_weights(n: int, rule: Rule) -> NDArray[np.float64]:
    if rule == Rule.SIMPSON:
        weights = np.full(n + 1, 2 / 3)
        weights[1:-1:2] = 4 / 3
        weights[[0, -1]] = 1 / 3
    else:
        weights = np.ones(n + 1)
        weights[[0, -1]] = {
            Rule.LEFT: (1, 0), Rule.RIGHT: (0, 1), Rule.TRAPEZOID: (0.5, 0.5),
        }[rule]
    return weights


def _uniform_steps(steps: NDArray[np.float64], width: float, n: int) -> bool:
    # Measure distortion in panel units, independent of the coordinate offset.
    return bool(np.all(np.abs(steps / (width / n) - 1) <= _PANEL_RTOL))


def _grid(a: float, b: float, n: int, rule: Rule) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    width = b - a
    interior = _INTERIOR.get(rule)
    points_per_panel = 1 if interior is None else len(interior[0])
    if not isfinite(width) or n >= np.iinfo(np.intp).max // points_per_panel:
        raise _GridExhausted('quadrature grid is too large to represent')

    edges = np.linspace(a, b, n + 1)
    direction = 1 if b > a else -1
    steps = np.diff(edges)
    if not np.all(direction * steps > 0):
        raise _GridExhausted('panel boundaries coincide in floating point')
    if not _uniform_steps(steps, width, n):
        raise _GridExhausted('panel widths are distorted in floating point')

    if interior is None:
        weights = _closed_weights(n, rule)
        if rule == Rule.LEFT:
            return edges[:-1], weights[:-1]
        if rule == Rule.RIGHT:
            return edges[1:], weights[1:]
        return edges, weights

    fractions, weights = interior
    starts, ends = edges[:-1, None], edges[1:, None]
    panel_steps = steps[:, None]
    nodes = starts + panel_steps * fractions
    if not (np.all(direction * (nodes[:, :1] - starts) > 0)
            and np.all(direction * (ends - nodes[:, -1:]) > 0)
            and np.all(direction * np.diff(nodes, axis=1) > 0)):
        raise _GridExhausted('interior quadrature nodes coincide in floating point')
    if not np.all(np.abs((nodes - starts) / panel_steps - fractions) <= _PANEL_RTOL):
        raise _GridExhausted('interior quadrature nodes are distorted in floating point')
    return nodes.ravel(), np.tile(weights, n)


def _weighted_value(y: NDArray[np.float64], weights: NDArray[np.float64], width: float, n: int) -> float:
    # Normalize before summing; the unscaled sum can overflow even for a
    # representable integral.
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        # On wide intervals, tiny samples can underflow before the width
        # rescales them. Move a power of two from the width into the samples
        # when both rescalings are safe, keeping the weights normalized.
        scale = 2.0**512
        if abs(width) > 1 and np.max(np.abs(y)) <= 1 / scale:
            y = y * scale
            width /= scale
        return float(width * np.sum(y * (weights / n)))


def integrate(f: _Integrand, a: float, b: float, n: int, rule: Rule | str) -> _Result:
    """Integrate over n directed panels using a vectorized real integrand.

    The callback receives a flat array and must return the same shape or a
    scalar constant. Evaluations counts sample points; a zero-width interval
    returns (0, 0) without sampling. Nonfinite samples propagate to the result.
    Panel widths may deviate by at most 1e-6 times the nominal panel width.
    Interior nodes may deviate from their intended position by at most 1e-6
    times their panel's width.
    """
    rule = Rule(rule)
    n = _count(n, 'n', 1)
    _check_panels(n, rule)
    a, b = _bounds(a, b)
    if a == b:
        return _Result(0.0, 0)

    points, weights = _grid(a, b, n, rule)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        y = _real_array(f(points), 'callback output')
    if y.ndim == 0:
        return _Result((b - a) * float(y), points.size)
    if y.shape != points.shape:
        raise ValueError('callback must return a scalar or one value per point')
    return _Result(_weighted_value(y, weights, b - a, n), points.size)


def integrate_table(x: ArrayLike, y: ArrayLike, rule: Rule | str) -> _Result:
    """Integrate finite samples on a uniform ascending or descending grid.

    Only left, right, trapezoid and Simpson are defined on the supplied nodes.
    At least two nodes are required and no callback evaluations are counted.
    Each step must differ from the nominal step by at most 1e-6 of its size.
    """
    rule = Rule(rule)
    if rule in _INTERIOR:
        raise ValueError(f'{rule.value} needs samples at interior panel nodes')
    x, y = _real_array(x, 'x'), _real_array(y, 'y')
    if x.ndim != 1 or x.shape != y.shape or x.size < 2:
        raise ValueError('x and y must be matching 1-D arrays with at least two samples')
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError('table coordinates and values must be finite')

    n = x.size - 1
    _check_panels(n, rule)
    width = float(x[-1]) - float(x[0])
    if not isfinite(width) or not width:
        raise ValueError('table width must be finite and nonzero')
    with np.errstate(over='ignore', invalid='ignore'):
        steps = np.diff(x)
        monotone = np.all(steps > 0) if width > 0 else np.all(steps < 0)
        if not monotone:
            raise ValueError('table coordinates must be strictly monotone and equally spaced')
        if not _uniform_steps(steps, width, n):
            raise ValueError('table coordinates must be equally spaced')

    return _Result(_weighted_value(y, _closed_weights(n, rule), width, n), 0)
