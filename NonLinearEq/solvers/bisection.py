from math import inf, isfinite, nextafter
from typing import cast

from ..model import Bisection, SolverStatus
from ._run import NumericalStop, Run


def _outward_distance(upper: float, lower: float) -> float:
    distance: float = upper - lower
    if not isfinite(distance):
        return distance

    # FastTwoSum on upper + (-lower) recovers the rounding error when the
    # larger-magnitude operand comes first. Bump only an underestimate.
    large: float = upper
    small: float = -lower
    if abs(large) < abs(small):
        large, small = small, large
    error: float = small - (distance - large)
    return nextafter(distance, inf) if error > 0 else distance


def _initial_bracket(run: Run, method: Bisection) -> tuple[float, float, float, float]:
    """Return (a, b, fa, fb) for a valid bracket, or stop before iterating."""
    a: float = float(method.a)
    b: float = float(method.b)
    if not isfinite(method.x_tol) or method.x_tol < 0:
        raise ValueError("x_tol must be finite and nonnegative")
    if not (isfinite(a) and isfinite(b) and a < b):
        raise NumericalStop(
            SolverStatus.INVALID_BRACKET, "expected finite endpoints with a < b"
        )

    # Run.function checks the scalar shape () and returns a float for it.
    fa: float = cast(float, run.function(a, ()))
    if fa == 0:
        run.record(0, a, 0.0, error_bound=0.0)
        raise NumericalStop(SolverStatus.CONVERGED, "left endpoint is a root")
    fb: float = cast(float, run.function(b, ()))
    if fb == 0:
        run.record(0, b, 0.0, error_bound=0.0)
        raise NumericalStop(SolverStatus.CONVERGED, "right endpoint is a root")
    if (fa < 0) == (fb < 0):
        raise NumericalStop(
            SolverStatus.INVALID_BRACKET, "endpoint residuals have the same sign"
        )
    return a, b, fa, fb


def _stopping_result(
    fx: float, bound: float, method: Bisection, at_endpoint: bool
) -> tuple[SolverStatus, str] | None:
    if fx == 0:
        return SolverStatus.CONVERGED, "midpoint is a root"
    if bound <= method.x_tol:
        return SolverStatus.CONVERGED, "bracket error bound met x_tol"
    if at_endpoint:
        return SolverStatus.STAGNATED, "no representable interior point in bracket"
    return None


def bisect(run: Run, method: Bisection, max_iter: int) -> tuple[SolverStatus, str]:
    a, b, fa, fb = _initial_bracket(run, method)
    previous: float | None = None
    for iteration in range(1, max_iter + 1):
        width: float = b - a
        x: float = a + width / 2 if isfinite(width) else a / 2 + b / 2
        # A rounded midpoint can be off center; bound both endpoint distances.
        bound: float = max(_outward_distance(x, a), _outward_distance(b, x))

        if x == a:
            at_endpoint: bool = True
            fx: float = fa
        elif x == b:
            at_endpoint = True
            fx = fb
        else:
            at_endpoint = False
            fx = cast(float, run.function(x, ()))
        step: float | None = None if previous is None else abs(x - previous)
        run.record(iteration, x, abs(fx), step, 0.0 if fx == 0 else bound)

        stop: tuple[SolverStatus, str] | None = _stopping_result(
            fx, bound, method, at_endpoint
        )
        if stop is not None:
            return stop

        # Compare signs directly; multiplying residuals could underflow.
        if (fx < 0) == (fa < 0):
            a, fa = x, fx
        else:
            b, fb = x, fx
        previous = x

    return SolverStatus.MAX_ITER, "iteration limit reached"
