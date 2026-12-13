import warnings
from sys import float_info

import numpy as np
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve

from ..model import ModifiedNewton, SolverStatus
from ._run import NumericalStop


def newton_step(run, method):
    """Build a step rule with per-solve ownership of the frozen linearization."""
    frozen = isinstance(method, ModifiedNewton)
    linearization = None

    def advance(x, fx, shape):
        nonlocal linearization
        if linearization is None or not frozen:
            linearization = _linearize(run, method.derivative, x, shape)
        if not shape:
            return x - fx / linearization

        run.count("linear_solves")
        try:
            delta = lu_solve(linearization, -fx, check_finite=False)
        except np.linalg.LinAlgError as error:
            raise NumericalStop(
                SolverStatus.BREAKDOWN, f"linear solve failed: {error}"
            ) from error
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            return np.asarray(x) + delta

    return advance


def _linearize(run, derivative, x, shape):
    value = run.evaluate(
        derivative, x, shape + shape, "derivative", "derivative_evaluations"
    )
    if not shape:
        if abs(value) <= float_info.epsilon:
            raise NumericalStop(SolverStatus.BREAKDOWN, "derivative is zero or near zero")
        return value

    run.count("factorizations")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", LinAlgWarning)
            lu, pivots = lu_factor(value, check_finite=False)
    except (LinAlgWarning, np.linalg.LinAlgError) as error:
        raise NumericalStop(SolverStatus.BREAKDOWN, f"singular Jacobian: {error}") from error
    if not np.isfinite(lu).all():
        raise NumericalStop(SolverStatus.NONFINITE, "Jacobian factorization produced NaN or Inf")
    return lu, pivots
