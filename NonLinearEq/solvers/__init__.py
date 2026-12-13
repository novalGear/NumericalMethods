from math import isfinite

from ..model import Bisection, Callback, FixedPoint, ModifiedNewton, Newton, SolverResult
from ._run import NumericalStop, Run
from .bisection import bisect
from .newton import newton_step
from .open_methods import iterate


def solve(
    residual: Callback,
    method: Bisection | FixedPoint | Newton | ModifiedNewton,
    *,
    residual_tol: float = 1e-10,
    max_iter: int = 500,
) -> SolverResult:
    """Solve using one method and return its last fully evaluated iterate, if any.

    Open methods use the residual infinity norm; bisection uses its bracket
    radius or an exact zero. A fixed-point contraction factor supplies a
    diagnostic bound in the infinity norm, assuming the caller justified it.
    Iterations count completed steps; counts include failed operations. LU and
    linear solve counts are vector-only.
    """
    if not isfinite(residual_tol) or residual_tol < 0:
        raise ValueError("residual_tol must be finite and nonnegative")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int):
        raise TypeError("max_iter must be an integer")
    if max_iter < 0:
        raise ValueError("max_iter must be nonnegative")

    run = Run(residual)
    try:
        if isinstance(method, Bisection):
            status, reason = bisect(run, method, max_iter)
        elif isinstance(method, FixedPoint):

            def advance(x, _fx, shape):
                return run.evaluate(method.mapping, x, shape, "mapping", "map_evaluations")

            status, reason = iterate(
                run, method.x0, advance, residual_tol, max_iter, method.contraction
            )
        elif isinstance(method, (Newton, ModifiedNewton)):
            status, reason = iterate(
                run, method.x0, newton_step(run, method), residual_tol, max_iter
            )
        else:
            raise TypeError(f"unsupported method: {type(method).__name__}")
    except NumericalStop as stop:
        status, reason = stop.status, str(stop)
    return run.finish(status, reason)
