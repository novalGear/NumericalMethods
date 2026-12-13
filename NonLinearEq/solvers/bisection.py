from math import inf, isfinite, nextafter

from ..model import SolverStatus


def _outward_distance(upper: float, lower: float) -> float:
    distance = upper - lower
    if not isfinite(distance):
        return distance

    # FastTwoSum on upper + (-lower) recovers the rounding error when the
    # larger-magnitude operand comes first. Bump only an underestimate.
    large, small = upper, -lower
    if abs(large) < abs(small):
        large, small = small, large
    error = small - (distance - large)
    return nextafter(distance, inf) if error > 0 else distance


def bisect(run, method, max_iter):
    a, b = float(method.a), float(method.b)
    if not isfinite(method.x_tol) or method.x_tol < 0:
        raise ValueError("x_tol must be finite and nonnegative")
    if not (isfinite(a) and isfinite(b) and a < b):
        return SolverStatus.INVALID_BRACKET, "expected finite endpoints with a < b"

    fa = run.function(a, ())
    if fa == 0:
        run.record(0, a, 0.0, error_bound=0.0)
        return SolverStatus.CONVERGED, "left endpoint is a root"
    fb = run.function(b, ())
    if fb == 0:
        run.record(0, b, 0.0, error_bound=0.0)
        return SolverStatus.CONVERGED, "right endpoint is a root"
    if (fa < 0) == (fb < 0):
        return SolverStatus.INVALID_BRACKET, "endpoint residuals have the same sign"

    previous = None
    for iteration in range(1, max_iter + 1):
        width = b - a
        x = a + width / 2 if isfinite(width) else a / 2 + b / 2
        # A rounded midpoint can be off center; bound both endpoint distances.
        bound = max(_outward_distance(x, a), _outward_distance(b, x))
        at_endpoint = x == a or x == b
        fx = fa if x == a else fb if x == b else run.function(x, ())
        step = None if previous is None else abs(x - previous)
        run.record(iteration, x, abs(fx), step, 0.0 if fx == 0 else bound)
        if fx == 0:
            return SolverStatus.CONVERGED, "midpoint is a root"
        if bound <= method.x_tol:
            return SolverStatus.CONVERGED, "bracket error bound met x_tol"
        if at_endpoint:
            return SolverStatus.STAGNATED, "no representable interior point in bracket"
        if (fx < 0) == (fa < 0):
            a, fa = x, fx
        else:
            b, fb = x, fx
        previous = x

    return SolverStatus.MAX_ITER, "iteration limit reached"
