import math
from fractions import Fraction

import numpy as np
import pytest

from NonLinearEq import Bisection, FixedPoint, ModifiedNewton, Newton, SolverStatus, solve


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
    assert result.counts.derivative_evaluations == (2 if method_type is Newton else 1)
    assert result.counts.factorizations == result.counts.linear_solves == 0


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


def test_open_method_checks_initial_residual_even_with_no_iteration_budget():
    method = Newton(1.0, lambda _: pytest.fail("must not evaluate derivative"))

    for residual, status in [(0.0, SolverStatus.CONVERGED), (1.0, SolverStatus.MAX_ITER)]:
        result = solve(lambda _: residual, method, max_iter=0)
        assert result.status is status
        assert result.solution == 1.0
        assert result.counts.function_evaluations == 1
        assert result.history[0].step_norm is None
        assert result.iterations == 0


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
