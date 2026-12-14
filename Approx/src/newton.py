"""Newton interpolation using divided differences and nested evaluation."""

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, real_array, training_data


class _NewtonPolynomial:
    def __init__(self, nodes: FloatArray, coefficients: FloatArray) -> None:
        self._nodes = nodes.copy()
        self._coefficients = coefficients

    def evaluate(self, x: ArrayLike) -> float | FloatArray:
        """Evaluate at finite real points, including outside the training interval."""
        points = real_array(x, "x")
        result = np.full(points.shape, self._coefficients[-1])
        for i in range(self._coefficients.size - 2, -1, -1):
            result = self._coefficients[i] + (points - self._nodes[i]) * result
        return float(result) if points.ndim == 0 else result


def fit(x: ArrayLike, y: ArrayLike) -> _NewtonPolynomial:
    """Interpolate distinct nodes in any order; one node gives a constant."""
    nodes, values = training_data(x, y, min_nodes=1)
    coefficients = values.copy()
    # Each step replaces the trailing entries with differences of the next order.
    # The first entry of each order stays in place as a Newton coefficient.
    for order in range(1, nodes.size):
        coefficients[order:] = (
            (coefficients[order:] - coefficients[order - 1 : -1])
            / (nodes[order:] - nodes[:-order])
        )
    return _NewtonPolynomial(nodes, coefficients)
