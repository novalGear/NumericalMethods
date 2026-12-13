import numpy as np

from ..model import SolverStatus
from ._run import NumericalStop, real_array


def point(value):
    if not np.isfinite(value).all():
        raise NumericalStop(SolverStatus.NONFINITE, "iterate contains NaN or Inf")
    return tuple(map(float, value)) if np.ndim(value) else float(value)


def norm(value):
    return float(np.max(np.abs(value))) if np.ndim(value) else abs(float(value))


def step_norm(x, y):
    if isinstance(x, tuple):
        return max(abs(a - b) for a, b in zip(x, y))
    return abs(x - y)


def iterate(run, x0, advance, residual_tol, max_iter, contraction=None):
    if contraction is not None and not 0 <= contraction < 1:
        raise ValueError("contraction must be in [0, 1)")
    initial = real_array(x0, "x0")
    if initial.ndim > 1 or initial.size == 0:
        raise ValueError("x0 must be a scalar or a nonempty one-dimensional vector")
    shape = initial.shape
    x = point(initial)
    fx = run.function(x, shape)
    residual_norm = norm(fx)
    run.record(0, x, residual_norm)
    if residual_norm <= residual_tol:
        return SolverStatus.CONVERGED, "initial residual met residual_tol"

    for iteration in range(1, max_iter + 1):
        candidate = point(advance(x, fx, shape))
        fx = run.function(candidate, shape)
        distance = step_norm(x, candidate)
        bound = None
        if contraction is not None:
            bound = (contraction / (1 - contraction)) * distance if contraction else 0.0
        residual_norm = norm(fx)
        run.record(iteration, candidate, residual_norm, distance, bound)
        if residual_norm <= residual_tol:
            return SolverStatus.CONVERGED, "residual met residual_tol"
        if distance == 0:
            return SolverStatus.STAGNATED, "iterate did not change above residual_tol"
        x = candidate

    return SolverStatus.MAX_ITER, "iteration limit reached"
