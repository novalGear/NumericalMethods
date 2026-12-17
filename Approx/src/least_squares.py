"""Polynomial least squares via reduced QR and backward substitution."""

import operator
from typing import cast

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, real_array, training_data


class _LeastSquaresPolynomial:
    def __init__(self, coefficients: FloatArray) -> None:
        self._coefficients: FloatArray = coefficients

    @property
    def coefficients(self) -> FloatArray:
        """Return a copy of the monomial coefficients, in ascending degree order."""
        return self._coefficients.copy()

    def evaluate(self, x: ArrayLike) -> float | FloatArray:
        """Evaluate at finite real points using Horner's method."""
        points: FloatArray = real_array(x, "x")
        # For p(x) = sum_{k=0}^{degree} a_k * x**k, a_k multiplies x**k.
        # Start at a_degree and fold downward:
        # result <- a_k + x * result at each query point x.
        result: FloatArray | np.float64 = np.full(points.shape, self._coefficients[-1])
        for coefficient in self._coefficients[-2::-1]:
            result = coefficient + points * result
        # Array queries retain their shape throughout the recurrence.
        return float(result) if points.ndim == 0 else cast(FloatArray, result)


def fit(x: ArrayLike, y: ArrayLike, degree: int) -> _LeastSquaresPolynomial:
    """Fit a nonnegative integer degree with strictly more points than coefficients."""
    normalized_degree: int = _normalize_degree(degree)
    nodes: FloatArray
    values: FloatArray
    nodes, values = training_data(x, y, min_nodes=normalized_degree + 2)
    design: FloatArray = _monomial_design(nodes, normalized_degree)
    coefficients: FloatArray = _solve_qr(design, values)
    return _LeastSquaresPolynomial(coefficients)


def _normalize_degree(degree: int) -> int:
    if isinstance(degree, (bool, np.bool_)):
        raise ValueError("degree must be a nonnegative integer")
    try:
        normalized: int = operator.index(degree)
    except TypeError as exc:
        raise ValueError("degree must be a nonnegative integer") from exc
    if normalized < 0:
        raise ValueError("degree must be a nonnegative integer")
    return normalized


def _monomial_design(nodes: FloatArray, degree: int) -> FloatArray:
    # V has m = nodes.size rows and n = degree + 1 columns.
    # V[i, k] = x_i**k for node i = 0, ..., m - 1 and power k = 0, ..., n - 1.
    design: FloatArray = np.empty((nodes.size, degree + 1))
    design[:, 0] = 1
    with np.errstate(over="ignore"):
        for k in range(1, degree + 1):
            design[:, k] = design[:, k - 1] * nodes
    if not np.all(np.isfinite(design)):
        raise ValueError("monomial design exceeds the float64 range")
    return design


def _solve_qr(design: FloatArray, values: FloatArray) -> FloatArray:
    """Solve for the coefficients of an m-by-n design (m >= n) and length-m data.

    Raise ValueError if the design is numerically rank deficient.
    """
    # Minimize ||V a - y||_2**2 over coefficients a, with y the m observed values.
    # Reduced QR: V = Q R, with Q (m x n), Q.T @ Q = I (the identity),
    # and upper-triangular R (n x n).
    q: FloatArray
    r: FloatArray
    q, r = np.linalg.qr(design, mode="reduced")
    # Rank threshold: tau = eps64 * max(m, n) * max_i |R[i, i]|.
    # eps64 is float64 machine epsilon.
    pivots: FloatArray = np.abs(np.diag(r))
    tolerance: np.float64 = np.finfo(np.float64).eps * max(design.shape) * pivots.max()
    if not np.all(np.isfinite(pivots)) or np.any(pivots <= tolerance):
        raise ValueError("monomial design is numerically rank deficient")

    # Project onto Q's columns: b = Q.T @ y; solve R a = b.
    projected: FloatArray = q.T @ values
    n: int = design.shape[1]
    coefficients: FloatArray = np.empty(n)
    # a_i = (b_i - sum_{j > i} R[i, j] * a_j) / R[i, i], from i = n - 1 to 0.
    for i in range(n - 1, -1, -1):
        tail: np.float64 = r[i, i + 1 :] @ coefficients[i + 1 :]
        coefficients[i] = (projected[i] - tail) / r[i, i]
    return coefficients
