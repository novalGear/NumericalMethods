"""Linear-time tridiagonal solve by the Thomas algorithm."""

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, vector


def solve(
    lower: ArrayLike, diagonal: ArrayLike, upper: ArrayLike, rhs: ArrayLike
) -> FloatArray:
    """Solve an n-by-n tridiagonal system without pivoting or mutating inputs.

    Row i (zero-based) is a[i-1]*u[i-1] + b[i]*u[i] + c[i]*u[i+1] = d[i],
    omitting the lower term in the first row and the upper term in the last.
    The lower and upper diagonals a and c have length n - 1; the main diagonal b
    and right-hand side d have length n, with n >= 1.
    In the README's row notation, a_i is stored as a[i-1].

    Raise ValueError for invalid inputs or a zero or nonfinite elimination pivot.
    """
    a: FloatArray = vector(lower, "lower")
    b: FloatArray = vector(diagonal, "diagonal")
    c: FloatArray = vector(upper, "upper")
    d: FloatArray = vector(rhs, "rhs")
    n: int = b.size
    if n == 0 or d.size != n or a.size != n - 1 or c.size != n - 1:
        raise ValueError("expected a nonempty diagonal and rhs of length n and off-diagonals of length n - 1")

    # Forward sweep: eliminate u[i-1], then divide by pivot q[i] to get
    # u[i] + c'[i]*u[i+1] = d'[i], or u[i] = d'[i] in the last row.
    # Start with q[0] = b[0], v[0] = d[0].
    # For i > 0, q[i] = b[i] - a[i-1]*c'[i-1] and
    # v[i] = d[i] - a[i-1]*d'[i-1], the RHS before normalization.
    # Store c'[i] = c[i]/q[i] except in the last row, and d'[i] = v[i]/q[i].
    upper_reduced: FloatArray = np.empty(n - 1)  # c'
    result: FloatArray = np.empty(n)  # d' during the forward sweep
    for i in range(n):
        pivot: np.float64 = b[i]
        value: np.float64 = d[i]
        if i:
            pivot -= a[i - 1] * upper_reduced[i - 1]
            value -= a[i - 1] * result[i - 1]
        # Normalization requires a finite, nonzero q[i]; no row swaps are used.
        if pivot == 0 or not np.isfinite(pivot):
            raise ValueError(f"zero or nonfinite Thomas pivot at index {i}")
        if i < n - 1:
            upper_reduced[i] = c[i] / pivot
        result[i] = value / pivot

    # Back substitution overwrites d' with u. The last entry is already
    # u[n-1] = d'[n-1]; moving upward gives u[i] = d'[i] - c'[i]*u[i+1].
    for i in range(n - 2, -1, -1):
        result[i] -= upper_reduced[i] * result[i + 1]
    return result
