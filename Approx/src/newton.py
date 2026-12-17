"""Newton interpolation using divided differences and nested evaluation."""

from typing import cast

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, real_array, training_data


class _NewtonPolynomial:
    def __init__(self, nodes: FloatArray, coefficients: FloatArray) -> None:
        self._nodes: FloatArray = nodes.copy()
        self._coefficients: FloatArray = coefficients

    def evaluate(self, x: ArrayLike) -> float | FloatArray:
        """Evaluate at finite real points, including outside the training interval."""
        points: FloatArray = real_array(x, "x")
        # With n nodes x[j] and coefficients c[k],
        # P(t) = sum_{k=0}^{n-1} c[k] * prod_{j=0}^{k-1} (t - x[j]),
        # where the empty product is 1. For each query t, start with
        # B[n-1](t) = c[n-1] and work down to B[0](t) = P(t) using
        # B[i](t) = c[i] + (t - x[i]) * B[i+1](t). result holds B[i](t)
        # after each step, a partial nested polynomial at each query t.
        result: FloatArray | np.float64 = np.full(points.shape, self._coefficients[-1])
        for i in range(self._coefficients.size - 2, -1, -1):
            result = self._coefficients[i] + (points - self._nodes[i]) * result
        # Array queries retain their shape throughout the recurrence.
        return float(result) if points.ndim == 0 else cast(FloatArray, result)


def fit(x: ArrayLike, y: ArrayLike) -> _NewtonPolynomial:
    """Interpolate distinct nodes in any order; one node gives a constant."""
    nodes: FloatArray
    values: FloatArray
    nodes, values = training_data(x, y, min_nodes=1)
    coefficients: FloatArray = values.copy()
    # D[i,k] is the order-k divided difference on nodes x[i-k], ..., x[i],
    # ending at index i. Initially coefficients[i] = D[i,0] = y[i],
    # where y[i] is the observed value at node x[i].
    # At order k, update the work array for all i >= k at once:
    # D[i,k] = (D[i,k-1] - D[i-1,k-1]) / (x[i] - x[i-k]).
    # The slices read the previous order before writing the new one. Entry k
    # then stays fixed at c[k] = D[k,k], the Newton coefficient on the first k+1 nodes.
    for order in range(1, nodes.size):
        coefficients[order:] = (
            (coefficients[order:] - coefficients[order - 1 : -1])
            / (nodes[order:] - nodes[:-order])
        )
    return _NewtonPolynomial(nodes, coefficients)
