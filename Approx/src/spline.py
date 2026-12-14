"""Cubic spline interpolation with explicit right-hand continuation."""

import numpy as np
from numpy.typing import ArrayLike

from . import tridiagonal
from ._validation import FloatArray, real_array, training_data


class _CubicSpline:
    def __init__(
        self, nodes: FloatArray, values: FloatArray, slopes: FloatArray,
        quadratic: FloatArray, cubic: FloatArray,
    ) -> None:
        self._nodes = nodes.copy()
        self._values = values.copy()
        self._slopes = slopes
        self._quadratic = quadratic
        self._cubic = cubic
        h = nodes[-1] - nodes[-2]
        self._end_slope = slopes[-1] + h * (2 * quadratic[-1] + 3 * (h * cubic[-1]))

    def evaluate(self, x: ArrayLike, *, continuation: str = "cubic") -> float | FloatArray:
        """Evaluate on or to the right of the domain, preserving query shape."""
        if not isinstance(continuation, str) or continuation not in ("cubic", "tangent"):
            raise ValueError("continuation must be 'cubic' or 'tangent'")
        points = real_array(x, "x")
        if np.any(points < self._nodes[0]):
            raise ValueError("cannot evaluate to the left of the spline domain")

        end = self._nodes[-1]
        segment_points = np.minimum(points, end) if continuation == "tangent" else points
        index = np.searchsorted(self._nodes, segment_points, side="right") - 1
        index = np.minimum(index, self._nodes.size - 2)
        z = segment_points - self._nodes[index]
        result = self._values[index] + z * (
            self._slopes[index] + z * (self._quadratic[index] + z * self._cubic[index])
        )
        if continuation == "tangent":
            offset = np.maximum(points, end) - end
            result = np.where(points > end, self._values[-1] + offset * self._end_slope, result)
        return float(result) if points.ndim == 0 else result


def fit(x: ArrayLike, y: ArrayLike, *, boundary: str = "natural") -> _CubicSpline:
    """Fit strictly increasing nodes, using adjacent secants for clamped ends."""
    if not isinstance(boundary, str) or boundary not in ("natural", "clamped"):
        raise ValueError("boundary must be 'natural' or 'clamped'")
    nodes, values = training_data(x, y, min_nodes=2, increasing=True)
    # Finite inputs can still overflow when forming the adjacent secants.
    with np.errstate(over="ignore"):
        h = np.diff(nodes)
        if not np.all(np.isfinite(h)):
            raise ValueError("adjacent node spacing exceeds the float64 range")
        dy = np.diff(values)
        if not np.all(np.isfinite(dy)):
            raise ValueError("adjacent value differences exceed the float64 range")
        secants = dy / h
        if not np.all(np.isfinite(secants)):
            raise ValueError("adjacent secant slopes exceed the float64 range")
    n = nodes.size
    if n == 2:
        return _CubicSpline(nodes, values, secants, np.zeros(1), np.zeros(1))

    # Solve for the second derivatives at the nodes.
    lower, upper = h.copy(), h.copy()
    diagonal = np.empty(n)
    diagonal[1:-1] = 2 * (h[:-1] + h[1:])
    rhs = np.zeros(n)
    rhs[1:-1] = 6 * np.diff(secants)
    if boundary == "natural":
        diagonal[0] = diagonal[-1] = 1
        upper[0] = lower[-1] = 0
    else:
        # The endpoint RHS terms vanish because the prescribed slopes are secants.
        diagonal[0], diagonal[-1] = 2 * h[0], 2 * h[-1]
    second = tridiagonal.solve(lower, diagonal, upper, rhs)

    slopes = secants - h * (2 * second[:-1] + second[1:]) / 6
    return _CubicSpline(nodes, values, slopes, second[:-1] / 2, np.diff(second) / (6 * h))
