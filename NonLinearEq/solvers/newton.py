import warnings
from sys import float_info

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve

from ..model import Callback, ModifiedNewton, Newton, SolverStatus
from ._run import FloatArray, NumericalStop, Run
from .open_methods import (
    Outcome,
    _iterate_open,
    check_finite_iterate,
    checked_initial_point,
)


LUFactors = tuple[FloatArray, NDArray[np.intc]]


def solve_newton(
    run: Run, method: Newton | ModifiedNewton, residual_tol: float, max_iter: int
) -> Outcome:
    initial: FloatArray = checked_initial_point(method.x0)
    frozen: bool = isinstance(method, ModifiedNewton)
    if initial.ndim == 0:
        return _solve_scalar(
            run, method.derivative, float(initial), frozen, residual_tol, max_iter
        )
    return _solve_system(
        run, method.derivative, tuple(map(float, initial)), frozen, residual_tol, max_iter
    )


def _solve_scalar(
    run: Run, derivative: Callback, x0: float, frozen: bool, residual_tol: float, max_iter: int
) -> Outcome:
    dfx: float | None = None

    def step(x: float, fx: float) -> float:
        nonlocal dfx
        if dfx is None or not frozen:
            dfx = float(
                run.evaluate_array(derivative, x, (), "derivative", "derivative_evaluations")
            )
            if abs(dfx) <= float_info.epsilon:
                raise NumericalStop(SolverStatus.BREAKDOWN, "derivative is zero or near zero")
        candidate: float = x - fx / dfx
        check_finite_iterate(candidate)
        return candidate

    def residual(x: float) -> float:
        return float(run.function_array(x, ()))

    return _iterate_open(
        run,
        x0,
        residual_tol,
        max_iter,
        step=step,
        residual=residual,
        residual_norm=abs,
        step_distance=lambda x, candidate: abs(candidate - x),
    )


def _solve_system(
    run: Run,
    derivative: Callback,
    x0: tuple[float, ...],
    frozen: bool,
    residual_tol: float,
    max_iter: int,
) -> Outcome:
    n: int = len(x0)
    factors: LUFactors | None = None

    def step(x: tuple[float, ...], fx: FloatArray) -> tuple[float, ...]:
        nonlocal factors
        if factors is None or not frozen:
            J: FloatArray = run.evaluate_array(
                derivative, x, (n, n), "derivative", "derivative_evaluations"
            )
            run.count("factorizations")
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", LinAlgWarning)
                    factors = lu_factor(J, check_finite=False)
            except (LinAlgWarning, np.linalg.LinAlgError) as error:
                raise NumericalStop(SolverStatus.BREAKDOWN, f"singular Jacobian: {error}") from error
            if not np.isfinite(factors[0]).all():
                raise NumericalStop(
                    SolverStatus.NONFINITE, "Jacobian factorization produced NaN or Inf"
                )

        # Solve J delta = -F(x), then take x + delta.
        run.count("linear_solves")
        try:
            delta: FloatArray = lu_solve(factors, -fx, check_finite=False)
        except np.linalg.LinAlgError as error:
            raise NumericalStop(SolverStatus.BREAKDOWN, f"linear solve failed: {error}") from error
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            candidate: FloatArray = np.asarray(x) + delta
        check_finite_iterate(candidate)
        return tuple(map(float, candidate))

    def residual(x: tuple[float, ...]) -> FloatArray:
        return run.function_array(x, (n,))

    def residual_norm(fx: FloatArray) -> float:
        return float(np.max(np.abs(fx)))

    def step_distance(x: tuple[float, ...], candidate: tuple[float, ...]) -> float:
        return max(abs(a - b) for a, b in zip(x, candidate))

    return _iterate_open(
        run,
        x0,
        residual_tol,
        max_iter,
        step=step,
        residual=residual,
        residual_norm=residual_norm,
        step_distance=step_distance,
    )
