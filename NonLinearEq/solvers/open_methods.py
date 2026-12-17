from collections.abc import Callable
from typing import cast

import numpy as np

from ..model import FixedPoint, Point, SolverStatus
from ._run import FloatArray, NumericalStop, Run, real_array


Outcome = tuple[SolverStatus, str]


def _as_point(value: FloatArray) -> Point:
    # Callbacks and history use Python floats and tuples rather than NumPy arrays.
    if value.ndim == 0:
        return float(value)
    return tuple(map(float, value))


def check_finite_iterate(value: float | FloatArray) -> None:
    if not np.isfinite(value).all():
        raise NumericalStop(SolverStatus.NONFINITE, "iterate contains NaN or Inf")


def _record_and_stop(
    run: Run,
    iteration: int,
    x: Point,
    residual_norm: float,
    residual_tol: float,
    distance: float | None = None,
    bound: float | None = None,
) -> Outcome | None:
    run.record(iteration, x, residual_norm, distance, bound)
    if residual_norm <= residual_tol:
        reason: str = (
            "residual met residual_tol" if iteration else "initial residual met residual_tol"
        )
        return SolverStatus.CONVERGED, reason
    if distance == 0:
        return SolverStatus.STAGNATED, "iterate did not change above residual_tol"
    return None


def _iterate_open[P: Point, R](
    run: Run,
    x: P,
    residual_tol: float,
    max_iter: int,
    *,
    step: Callable[[P, R], P],
    residual: Callable[[P], R],
    residual_norm: Callable[[R], float],
    step_distance: Callable[[P, P], float],
    contraction_bound: Callable[[float], float] | None = None,
) -> Outcome:
    """Drive an open method from a checked, normalized initial point.

    The step returns a checked, normalized candidate before residual is called.
    The residual operation checks and counts evaluations. The optional bound
    uses only the step distance and is recorded for diagnostics, never stopping.
    """
    fx: R = residual(x)
    outcome: Outcome | None = _record_and_stop(run, 0, x, residual_norm(fx), residual_tol)
    if outcome is not None:
        return outcome

    for iteration in range(1, max_iter + 1):
        candidate: P = step(x, fx)
        fx = residual(candidate)
        distance: float = step_distance(x, candidate)
        bound: float | None = None if contraction_bound is None else contraction_bound(distance)
        outcome = _record_and_stop(
            run, iteration, candidate, residual_norm(fx), residual_tol, distance, bound
        )
        if outcome is not None:
            return outcome
        x = candidate

    return SolverStatus.MAX_ITER, "iteration limit reached"


def checked_initial_point(x0: Point) -> FloatArray:
    initial: FloatArray = real_array(x0, "x0")
    if initial.ndim > 1 or initial.size == 0:
        raise ValueError("x0 must be a scalar or a nonempty one-dimensional vector")
    check_finite_iterate(initial)
    return initial


def fixed_point(run: Run, method: FixedPoint, residual_tol: float, max_iter: int) -> Outcome:
    bound: Callable[[float], float] | None = None
    if method.contraction is not None:
        q: float = method.contraction
        if not 0 <= q < 1:
            raise ValueError("contraction must be in [0, 1)")

        def error_bound(distance: float) -> float:
            # A constant mapping has a zero bound even if the distance overflowed.
            return (q / (1 - q)) * distance if q else 0.0

        bound = error_bound

    initial: FloatArray = checked_initial_point(method.x0)
    shape: tuple[int, ...] = initial.shape

    def step(x: Point, _: FloatArray) -> Point:
        # x_next = Phi(x); evaluate_array checks the mapping output before conversion.
        return _as_point(
            run.evaluate_array(method.mapping, x, shape, "mapping", "map_evaluations")
        )

    def step_distance(x: Point, candidate: Point) -> float:
        if isinstance(x, tuple):
            return max(abs(a - b) for a, b in zip(x, cast(tuple[float, ...], candidate)))
        return abs(x - cast(float, candidate))

    return _iterate_open(
        run,
        _as_point(initial),
        residual_tol,
        max_iter,
        step=step,
        residual=lambda x: run.function_array(x, shape),
        residual_norm=lambda fx: float(np.max(np.abs(fx))),
        step_distance=step_distance,
        contraction_bound=bound,
    )
