import math
from collections.abc import Callable, Iterator
from fractions import Fraction

import numpy as np
import pytest

from NonLinearEq import Bisection, FixedPoint, ModifiedNewton, Newton, SolverStatus, solve
from NonLinearEq.model import IterationRecord, SolverCounts, SolverResult
from NonLinearEq.solvers._run import Run
from NonLinearEq.solvers.open_methods import Outcome, _iterate_open


def test_bisection_endpoint_root_does_not_spend_an_iteration():
    result = solve(lambda x: x - 2, Bisection(2, 4), max_iter=0)

    assert result.status is SolverStatus.CONVERGED
    assert result.solution == 2.0
    assert result.iterations == 0
    assert result.counts.function_evaluations == 1
    [record] = result.history
    assert (record.iteration, record.solution, record.residual_norm) == (0, 2.0, 0.0)
    assert record.step_norm is None
    assert record.error_bound == 0.0


def test_bisection_with_zero_budget_checks_bracket_without_recording_an_iterate() -> None:
    calls: list[float] = []

    def residual(x: float) -> float:
        calls.append(x)
        return x - 1.0

    result: SolverResult = solve(residual, Bisection(0.0, 4.0), max_iter=0)

    assert result.status is SolverStatus.MAX_ITER
    assert result.solution is None
    assert result.iterations == 0
    assert result.history == ()
    assert result.counts.function_evaluations == 2
    assert calls == [0.0, 4.0]


def test_bisection_failed_midpoint_keeps_last_completed_step() -> None:
    def residual(x: float) -> float:
        if x == 3.0:
            raise ValueError("residual undefined at second midpoint")
        return x - 3.5

    result: SolverResult = solve(residual, Bisection(0.0, 4.0))

    assert result.status is SolverStatus.DOMAIN_ERROR
    assert result.solution == 2.0
    assert result.iterations == 1
    assert result.counts.function_evaluations == 4
    [record] = result.history
    assert (record.iteration, record.solution, record.residual_norm) == (1, 2.0, 1.5)
    assert record.step_norm is None
    assert record.error_bound == 2.0


def test_bisection_reports_bound_for_nonroot_midpoint_when_width_overflows() -> None:
    result: SolverResult = solve(lambda x: x - 1.0, Bisection(-1e308, 1e308, x_tol=1e308))

    assert result.status is SolverStatus.CONVERGED
    assert result.history == (IterationRecord(1, 0.0, 1.0, error_bound=1e308),)


def test_fixed_point_requires_residual_tolerance_even_with_small_steps_and_bound():
    result = solve(
        lambda x: x - 1,
        FixedPoint(0.0, lambda x: 0.5 * (x + 1), contraction=0.5),
        residual_tol=0.01,
        max_iter=2,
    )

    assert result.status is SolverStatus.MAX_ITER
    assert result.solution == 0.75
    assert result.counts.map_evaluations == result.iterations == 2
    assert result.counts.function_evaluations == 3
    assert [r.error_bound for r in result.history] == [None, 0.5, 0.25]

    # A tiny step / claimed bound does not certify that the supplied residual is small.
    result = solve(lambda x: x - 1, FixedPoint(0, lambda _: 1e-12, 0.0), max_iter=1)
    assert result.status is SolverStatus.MAX_ITER
    assert result.history[-1].error_bound == 0.0


@pytest.mark.parametrize("method_type", [Newton, ModifiedNewton])
def test_vector_newton_uses_tuple_callbacks_and_tracks_lu_cost(method_type):
    calls = {"residual": 0, "derivative": 0}

    def residual(x):
        assert isinstance(x, tuple) and all(type(value) is float for value in x)
        calls["residual"] += 1
        return np.array([x[1] ** 2 - 4, x[0] - 1])

    def derivative(x):
        assert isinstance(x, tuple) and all(type(value) is float for value in x)
        calls["derivative"] += 1
        return np.array([[0, 2 * x[1]], [1, 0]])

    method = method_type((0, 3), derivative)
    result = solve(residual, method)

    assert result.status is SolverStatus.CONVERGED
    assert isinstance(result.solution, tuple)
    assert result.solution == pytest.approx((1, 2), abs=1e-10)
    assert result.iterations > 1
    assert [r.iteration for r in result.history] == list(range(result.iterations + 1))
    assert result.history[0].residual_norm == 5
    assert result.history[1].step_norm == 1
    assert result.counts.linear_solves == result.iterations
    assert result.counts.function_evaluations == calls["residual"] == result.iterations + 1
    linearizations = result.iterations if method_type is Newton else 1
    assert result.counts.derivative_evaluations == calls["derivative"] == linearizations
    assert result.counts.factorizations == linearizations


def test_bisection_uses_bracket_radius_instead_of_residual_magnitude():
    result = solve(lambda x: 1000 * (x - 0.3), Bisection(0, 1, x_tol=0.125))

    assert result.status is SolverStatus.CONVERGED
    assert result.solution == 0.375
    assert result.iterations == 3
    assert result.history[-1].error_bound == 0.125
    assert result.history[-1].residual_norm == pytest.approx(75)
    assert result.counts.function_evaluations == 5


@pytest.mark.parametrize("side", [1, -1])
def test_bisection_does_not_converge_when_endpoint_distance_rounds_down(side):
    root = -side * 2.0**-55
    a, b = sorted((-side * 2.0**-54, side * 2.0))

    result = solve(lambda x: x - root, Bisection(a, b, x_tol=1.0))

    assert result.status is SolverStatus.CONVERGED
    assert abs(Fraction(result.solution) - Fraction(root)) <= 1
    assert result.history[0].solution == float(side)
    assert result.history[0].error_bound == math.nextafter(1.0, math.inf)
    assert result.iterations == 2


def test_bisection_rejects_same_sign_even_when_product_would_underflow():
    result = solve(lambda x: 1e-300 * x, Bisection(1, 2))

    assert result.status is SolverStatus.INVALID_BRACKET
    assert result.solution is None
    assert result.history == ()
    assert result.counts.function_evaluations == 2


def test_bisection_handles_overflowing_width_and_adjacent_floats():
    wide = solve(lambda x: x, Bisection(-1.7e308, 1.7e308))
    assert wide.status is SolverStatus.CONVERGED
    assert wide.solution == 0.0
    assert wide.history[-1].error_bound == 0.0

    a, b = 1.0, math.nextafter(1.0, math.inf)
    adjacent = solve(lambda x: -1 if x == a else 1, Bisection(a, b, x_tol=0.0))
    assert adjacent.status is SolverStatus.STAGNATED
    assert adjacent.history[-1].error_bound == b - a
    assert adjacent.counts.function_evaluations == 2


@pytest.mark.parametrize("method_type", [Newton, ModifiedNewton])
def test_scalar_newton_uses_no_lu_and_freezes_derivative_only_for_modified(method_type):
    expected_second_iterate = 17 / 12 if method_type is Newton else 23 / 16
    result = solve(lambda x: x * x - 2, method_type(2.0, lambda x: 2 * x), max_iter=2)

    assert result.status is SolverStatus.MAX_ITER
    assert type(result.solution) is float
    assert result.solution == pytest.approx(expected_second_iterate)
    assert result.history[1].solution == 1.5
    assert result.counts.function_evaluations == 3
    assert result.counts.derivative_evaluations == (2 if method_type is Newton else 1)
    assert result.counts.factorizations == result.counts.linear_solves == 0


def test_scalar_newton_rejects_nonfinite_candidate_before_residual() -> None:
    def residual(x: float) -> float:
        assert x == 0.0, "must not evaluate residual at the nonfinite candidate"
        return 1e308

    result: SolverResult = solve(residual, Newton(0.0, lambda _: 0.5))

    assert result.status is SolverStatus.NONFINITE
    assert result.history == (IterationRecord(0, 0.0, 1e308),)
    assert result.counts == SolverCounts(function_evaluations=1, derivative_evaluations=1)


def test_scalar_newton_failed_candidate_residual_keeps_last_completed_step() -> None:
    def residual(x: float) -> float:
        if x < 1.5:
            raise ValueError("residual undefined below 1.5")
        return x * x - 2.0

    result: SolverResult = solve(residual, Newton(2.0, lambda x: 2.0 * x))

    assert result.status is SolverStatus.DOMAIN_ERROR
    assert result.solution == 1.5
    assert result.iterations == 1
    assert result.history == (
        IterationRecord(0, 2.0, 2.0),
        IterationRecord(1, 1.5, 0.25, step_norm=0.5),
    )
    assert result.counts == SolverCounts(function_evaluations=3, derivative_evaluations=2)


@pytest.mark.parametrize(
    ("candidate_residual", "status"),
    [(0.0, SolverStatus.CONVERGED), (1.0, SolverStatus.STAGNATED)],
)
def test_scalar_newton_rechecks_residual_on_unchanged_final_step(
    candidate_residual: float, status: SolverStatus
) -> None:
    evaluations: Iterator[float] = iter((1.0, candidate_residual))
    residual: Callable[[float], float] = lambda _: next(evaluations)
    # Subtracting 1.0 at this scale rounds back to the same point.
    result: SolverResult = solve(residual, Newton(1e20, lambda _: 1.0), max_iter=1)

    assert result.status is status
    assert result.history[-1] == IterationRecord(1, 1e20, candidate_residual, step_norm=0.0)
    assert result.counts == SolverCounts(function_evaluations=2, derivative_evaluations=1)


def test_open_driver_records_distance_only_bound_without_stopping_on_it() -> None:
    def residual(x: tuple[float, ...]) -> tuple[float, ...]:
        return (x[0] - 4.0,)

    run: Run = Run(residual)
    outcome: Outcome = _iterate_open(
        run,
        (0.0,),
        0.1,
        2,
        step=lambda x, fx: (x[0] - fx[0] / 2.0,),
        residual=lambda x: run.function_array(x, (1,)),
        residual_norm=lambda fx: float(np.max(np.abs(fx))),
        step_distance=lambda x, candidate: abs(candidate[0] - x[0]),
        contraction_bound=lambda distance: distance / 100.0,
    )
    result: SolverResult = run.finish(*outcome)

    assert result.status is SolverStatus.MAX_ITER
    assert result.history == (
        IterationRecord(0, (0.0,), 4.0),
        IterationRecord(1, (2.0,), 2.0, step_norm=2.0, error_bound=0.02),
        IterationRecord(2, (3.0,), 1.0, step_norm=1.0, error_bound=0.01),
    )


@pytest.mark.parametrize("derivative", [0.0, 1e-18])
def test_scalar_newton_breaks_down_on_zero_or_near_zero_derivative(derivative):
    result = solve(lambda x: x + 1, Newton(0.0, lambda _: derivative))

    assert result.status is SolverStatus.BREAKDOWN
    assert result.solution == 0.0
    assert result.iterations == 0
    assert "derivative" in result.reason
    assert result.counts.function_evaluations == result.counts.derivative_evaluations == 1


def test_singular_jacobian_counts_failed_factorization_without_fallback():
    result = solve(lambda _: (1, 2), ModifiedNewton((0, 0), lambda _: ((1, 1), (2, 2))))

    assert result.status is SolverStatus.BREAKDOWN
    assert result.solution == (0.0, 0.0)
    assert result.iterations == 0
    assert result.counts.factorizations == result.counts.derivative_evaluations == 1
    assert result.counts.linear_solves == 0


@pytest.mark.parametrize(
    ("initial_residual", "max_iter", "status"),
    [
        pytest.param(0.0, 1, SolverStatus.CONVERGED, id="initial-root"),
        pytest.param(1.0, 0, SolverStatus.MAX_ITER, id="zero-budget"),
    ],
)
def test_modified_newton_does_not_linearize_without_a_step(
    initial_residual: float, max_iter: int, status: SolverStatus
) -> None:
    method: ModifiedNewton = ModifiedNewton(
        (0.0, 0.0), lambda _: pytest.fail("must not evaluate Jacobian")
    )

    result: SolverResult = solve(lambda _: (initial_residual, 0.0), method, max_iter=max_iter)

    assert result.status is status
    assert result.solution == (0.0, 0.0)
    assert result.iterations == 0
    assert result.counts.function_evaluations == 1
    assert result.counts.derivative_evaluations == result.counts.factorizations == 0
    assert result.counts.linear_solves == 0


def test_modified_newton_rebuilds_factors_when_reusing_method_in_a_new_solve() -> None:
    scale: float = 1.0

    def residual(x: tuple[float, ...]) -> tuple[float, float]:
        return (scale * (x[0] - 1.0), x[1] - 1.0)

    def jacobian(_: tuple[float, ...]) -> tuple[tuple[float, float], tuple[float, float]]:
        return ((scale, 0.0), (0.0, 1.0))

    method: ModifiedNewton = ModifiedNewton((0.0, 0.0), jacobian)

    # Each linear system converges in one step only with its own Jacobian.
    for scale in (1.0, 2.0):
        result: SolverResult = solve(residual, method, max_iter=1)

        assert result.status is SolverStatus.CONVERGED
        assert result.solution == (1.0, 1.0)
        assert result.iterations == result.counts.linear_solves == 1
        assert result.counts.derivative_evaluations == result.counts.factorizations == 1


def test_vector_newton_failed_candidate_residual_keeps_last_completed_step() -> None:
    def residual(x: tuple[float, ...]) -> tuple[float, float]:
        if x[0] < 1.5:
            raise ValueError("residual undefined below 1.5")
        return (x[0] ** 2 - 2.0, x[1] - 1.0)

    method: Newton = Newton((2.0, 0.0), lambda x: ((2.0 * x[0], 0.0), (0.0, 1.0)))
    result: SolverResult = solve(residual, method)

    assert result.status is SolverStatus.DOMAIN_ERROR
    assert result.solution == (1.5, 1.0)
    assert result.iterations == 1
    assert result.counts == SolverCounts(
        function_evaluations=3, derivative_evaluations=2, factorizations=2, linear_solves=2
    )
    assert result.history == (
        IterationRecord(0, (2.0, 0.0), 2.0),
        IterationRecord(1, (1.5, 1.0), 0.25, step_norm=1.0),
    )


def test_open_method_checks_initial_residual_even_with_no_iteration_budget():
    method = Newton(1.0, lambda _: pytest.fail("must not evaluate derivative"))

    for residual, status in [(0.0, SolverStatus.CONVERGED), (1.0, SolverStatus.MAX_ITER)]:
        result = solve(lambda _: residual, method, max_iter=0)
        assert result.status is status
        assert result.solution == 1.0
        assert result.counts.function_evaluations == 1
        assert result.history[0].step_norm is None
        assert result.iterations == 0


@pytest.mark.parametrize(
    ("residual", "method", "label"),
    [
        (lambda _: (1.0,), FixedPoint((0.0, 0.0), lambda x: x), "residual"),
        (lambda _: (1.0, 2.0), FixedPoint((0.0, 0.0), lambda _: (1.0,)), "mapping"),
        (lambda _: (1.0, 2.0), Newton((0.0, 0.0), lambda _: (1.0, 0.0, 0.0, 1.0)), "derivative"),
    ],
    ids=["residual", "mapping", "jacobian"],
)
def test_open_methods_raise_value_error_for_callback_shape_mismatch(
    residual: Callable[[tuple[float, ...]], tuple[float, ...]],
    method: FixedPoint | Newton,
    label: str,
) -> None:
    with pytest.raises(ValueError, match=rf"{label} must return shape"):
        solve(residual, method)


def test_failed_residual_evaluation_keeps_last_completed_point():
    result = solve(math.log, FixedPoint(2.0, lambda _: -1.0))

    assert result.status is SolverStatus.DOMAIN_ERROR
    assert result.solution == 2.0
    assert len(result.history) == 1
    assert result.iterations == 0
    assert result.counts.function_evaluations == 2
    assert result.counts.map_evaluations == 1


@pytest.mark.parametrize("nonfinite", [math.nan, math.inf])
def test_nonfinite_derivative_stops_before_a_new_residual(nonfinite):
    result = solve(lambda x: x - 1, Newton(0, lambda _: nonfinite))

    assert result.status is SolverStatus.NONFINITE
    assert result.solution == 0.0
    assert result.counts.function_evaluations == result.counts.derivative_evaluations == 1


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(float).max,
    reason="longdouble has no wider range than float",
)
def test_finite_callback_output_outside_float_range_reports_nonfinite():
    wide_value = np.longdouble(np.finfo(float).max) * np.longdouble(2)
    result = solve(lambda _: np.array([wide_value]), FixedPoint((1.0,), lambda x: x))

    assert result.status is SolverStatus.NONFINITE
    assert result.solution is None
    assert result.counts.function_evaluations == 1


def test_nonfinite_initial_point_has_no_completed_iterate():
    result = solve(lambda _: pytest.fail("must not evaluate residual"), FixedPoint((1, math.nan), abs))

    assert result.status is SolverStatus.NONFINITE
    assert result.solution is None
    assert result.history == ()
    assert result.counts.function_evaluations == 0


def test_vector_fixed_point_accepts_array_outputs_and_records_stagnation():
    def mapping(x):
        assert isinstance(x, tuple)
        return np.array([4.0, -2.0])

    result = solve(lambda x: np.array(x), FixedPoint((0.5, 1.0), mapping))

    assert result.status is SolverStatus.STAGNATED
    assert result.solution == (4.0, -2.0)
    assert result.iterations == 2
    assert [r.step_norm for r in result.history] == [None, 3.5, 0.0]
    assert result.history[-1].residual_norm == 4.0
    assert result.counts.derivative_evaluations == 0
