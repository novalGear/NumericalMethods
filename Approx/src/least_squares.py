"""Polynomial least squares via reduced QR and backward substitution."""

import operator

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, real_array, training_data


class _LeastSquaresPolynomial:
    def __init__(self, coefficients: FloatArray) -> None:
        self._coefficients = coefficients

    @property
    def coefficients(self) -> FloatArray:
        """Return a copy of the monomial coefficients, in ascending degree order."""
        return self._coefficients.copy()

    def evaluate(self, x: ArrayLike) -> float | FloatArray:
        """Evaluate at finite real points using Horner's method."""
        points = real_array(x, "x")
        result = np.full(points.shape, self._coefficients[-1])
        for coefficient in self._coefficients[-2::-1]:
            result = coefficient + points * result
        return float(result) if points.ndim == 0 else result


def fit(x: ArrayLike, y: ArrayLike, degree: int) -> _LeastSquaresPolynomial:
    """Fit a nonnegative integer degree with strictly more points than coefficients."""
    if isinstance(degree, (bool, np.bool_)):
        raise ValueError("degree must be a nonnegative integer")
    try:
        degree = operator.index(degree)
    except TypeError as exc:
        raise ValueError("degree must be a nonnegative integer") from exc
    if degree < 0:
        raise ValueError("degree must be a nonnegative integer")
    nodes, values = training_data(x, y, min_nodes=degree + 2)

    design = np.empty((nodes.size, degree + 1))
    design[:, 0] = 1
    with np.errstate(over="ignore"):
        for k in range(1, degree + 1):
            design[:, k] = design[:, k - 1] * nodes
    if not np.all(np.isfinite(design)):
        raise ValueError("monomial design exceeds the float64 range")
    q, r = np.linalg.qr(design, mode="reduced")
    pivots = np.abs(np.diag(r))
    tolerance = np.finfo(np.float64).eps * max(design.shape) * pivots.max()
    if not np.all(np.isfinite(pivots)) or np.any(pivots <= tolerance):
        raise ValueError("monomial design is numerically rank deficient")

    projected = q.T @ values
    coefficients = np.empty(degree + 1)
    for i in range(degree, -1, -1):
        coefficients[i] = (projected[i] - r[i, i + 1 :] @ coefficients[i + 1 :]) / r[i, i]
    return _LeastSquaresPolynomial(coefficients)
