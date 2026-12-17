"""Cubic spline interpolation with explicit right-hand continuation."""

from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import tridiagonal
from ._validation import FloatArray, real_array, training_data


class _CubicSpline:
    def __init__(
        self, nodes: FloatArray, values: FloatArray, slopes: FloatArray,
        quadratic: FloatArray, cubic: FloatArray,
    ) -> None:
        self._nodes: FloatArray = nodes.copy()
        self._values: FloatArray = values.copy()
        self._slopes: FloatArray = slopes
        self._quadratic: FloatArray = quadratic
        self._cubic: FloatArray = cubic

        # S_i'(x) = B_i + z*(2*C_i + 3*(z*D_i)), where z = x - x_i.
        # At the last knot x_{n-1}, use segment i = n-2 and z = h_{n-2}.
        h: np.float64 = nodes[-1] - nodes[-2]
        self._end_slope: np.float64 = slopes[-1] + h * (
            2 * quadratic[-1] + 3 * (h * cubic[-1])
        )

    def evaluate(self, x: ArrayLike, *, continuation: str = "cubic") -> float | FloatArray:
        """Evaluate on or to the right of the domain, preserving query shape."""
        if not isinstance(continuation, str) or continuation not in ("cubic", "tangent"):
            raise ValueError("continuation must be 'cubic' or 'tangent'")
        points: FloatArray = real_array(x, "x")
        if np.any(points < self._nodes[0]):
            raise ValueError("cannot evaluate to the left of the spline domain")

        # For a query q, use t = q in cubic mode and t = min(q, end)
        # in tangent mode, where end = x_{n-1} is the last of n knots.
        end: np.float64 = self._nodes[-1]
        segment_points: FloatArray | np.float64 = (
            np.minimum(points, end) if continuation == "tangent" else points
        )
        # The right-sided search selects the segment starting at an interior
        # knot. Cap its index at n-2 for the last knot and any query beyond it.
        index: NDArray[np.intp] | np.intp = (
            np.searchsorted(self._nodes, segment_points, side="right") - 1
        )
        index = np.minimum(index, self._nodes.size - 2)
        # At segment index i, z = t - x_i and Horner evaluation gives
        # S_i(t) = A_i + z*(B_i + z*(C_i + z*D_i)), with A_i = y_i.
        z: FloatArray | np.float64 = segment_points - self._nodes[index]
        result: FloatArray | np.float64 = self._values[index] + z * (
            self._slopes[index] + z * (self._quadratic[index] + z * self._cubic[index])
        )
        if continuation == "tangent":
            # For q > end, use y_{n-1} + (q - end)*S'(end).
            # offset = max(q, end) - end is zero for queries inside the domain.
            offset: FloatArray | np.float64 = np.maximum(points, end) - end
            result = np.where(points > end, self._values[-1] + offset * self._end_slope, result)
        # A non-scalar query guarantees an ndarray result of the same shape.
        return float(result) if points.ndim == 0 else cast(FloatArray, result)


def _checked_secants(nodes: FloatArray, values: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return widths and secants for validated, strictly increasing knots."""
    # At knots (x_i, y_i), adjacent widths h_i = x_{i+1} - x_i and
    # value differences dy_i = y_{i+1} - y_i give secants s_i = dy_i / h_i.
    # Finite inputs can still overflow when forming the adjacent secants.
    with np.errstate(over="ignore"):
        h: FloatArray = np.diff(nodes)
        if not np.all(np.isfinite(h)):
            raise ValueError("adjacent node spacing exceeds the float64 range")
        dy: FloatArray = np.diff(values)
        if not np.all(np.isfinite(dy)):
            raise ValueError("adjacent value differences exceed the float64 range")
        secants: FloatArray = dy / h
        if not np.all(np.isfinite(secants)):
            raise ValueError("adjacent secant slopes exceed the float64 range")
    return h, secants


def _spline_moments(h: FloatArray, secants: FloatArray, boundary: str) -> FloatArray:
    """Solve for moments at three or more knots, with one secant per positive width.

    The caller has validated boundary as 'natural' or 'clamped'.
    """
    # For n knots, the moments are M_i = S''(x_i), i = 0, ..., n-1.
    # With widths h_i and secants s_i, continuity of S' at 1 <= i <= n-2 gives
    # h_{i-1}*M_{i-1} + 2*(h_{i-1} + h_i)*M_i + h_i*M_{i+1} = 6*(s_i - s_{i-1}).
    # Row i uses lower[i-1], diagonal[i], upper[i] for those coefficients
    # (where the corresponding column exists), and rhs[i] on the right.
    n: int = h.size + 1
    lower: FloatArray = h.copy()
    upper: FloatArray = h.copy()
    diagonal: FloatArray = np.empty(n)
    diagonal[1:-1] = 2 * (h[:-1] + h[1:])
    rhs: FloatArray = np.zeros(n)
    rhs[1:-1] = 6 * np.diff(secants)
    if boundary == "natural":
        # Natural endpoints: M_0 = 0 and M_{n-1} = 0.
        diagonal[0] = diagonal[-1] = 1
        upper[0] = lower[-1] = 0
    else:
        # Clamped endpoints with slopes s_L = S'(x_0), s_R = S'(x_{n-1}):
        # 2*h_0*M_0 + h_0*M_1 = 6*(s_0 - s_L),
        # h_{n-2}*M_{n-2} + 2*h_{n-2}*M_{n-1} = 6*(s_R - s_{n-2}).
        # Here s_L = s_0 and s_R = s_{n-2}, so both RHS entries stay zero.
        diagonal[0], diagonal[-1] = 2 * h[0], 2 * h[-1]
    return tridiagonal.solve(lower, diagonal, upper, rhs)


def fit(x: ArrayLike, y: ArrayLike, *, boundary: str = "natural") -> _CubicSpline:
    """Fit strictly increasing nodes, using adjacent secants for clamped ends."""
    if not isinstance(boundary, str) or boundary not in ("natural", "clamped"):
        raise ValueError("boundary must be 'natural' or 'clamped'")
    nodes: FloatArray
    values: FloatArray
    nodes, values = training_data(x, y, min_nodes=2, increasing=True)
    h: FloatArray
    secants: FloatArray
    h, secants = _checked_secants(nodes, values)
    if nodes.size == 2:
        # Both boundary choices give the secant line, with no moment solve.
        return _CubicSpline(nodes, values, secants, np.zeros(1), np.zeros(1))

    # second[i] = M_i. For segment i, the Horner coefficients are
    # A_i = y_i, B_i = s_i - h_i*(2*M_i + M_{i+1})/6,
    # C_i = M_i/2, and D_i = (M_{i+1} - M_i)/(6*h_i).
    second: FloatArray = _spline_moments(h, secants, boundary)
    slopes: FloatArray = secants - h * (2 * second[:-1] + second[1:]) / 6
    quadratic: FloatArray = second[:-1] / 2
    cubic: FloatArray = np.diff(second) / (6 * h)
    return _CubicSpline(nodes, values, slopes, quadratic, cubic)
