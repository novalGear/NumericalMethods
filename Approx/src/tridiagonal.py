"""Linear-time tridiagonal solve by the Thomas algorithm."""

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, vector


def solve(
    lower: ArrayLike, diagonal: ArrayLike, upper: ArrayLike, rhs: ArrayLike
) -> FloatArray:
    """Solve without pivoting; both off-diagonals must have length n - 1.

    Raise ValueError for invalid inputs or a zero elimination pivot.
    """
    a, b = vector(lower, "lower"), vector(diagonal, "diagonal")
    c, d = vector(upper, "upper"), vector(rhs, "rhs")
    n = b.size
    if n == 0 or d.size != n or a.size != n - 1 or c.size != n - 1:
        raise ValueError("expected a nonempty diagonal and rhs of length n and off-diagonals of length n - 1")

    upper_reduced = np.empty(n - 1)
    result = np.empty(n)
    for i in range(n):
        pivot, value = b[i], d[i]
        if i:
            pivot -= a[i - 1] * upper_reduced[i - 1]
            value -= a[i - 1] * result[i - 1]
        if pivot == 0 or not np.isfinite(pivot):
            raise ValueError(f"zero or nonfinite Thomas pivot at index {i}")
        if i < n - 1:
            upper_reduced[i] = c[i] / pivot
        result[i] = value / pivot

    for i in range(n - 2, -1, -1):
        result[i] -= upper_reduced[i] * result[i + 1]
    return result
