from dataclasses import FrozenInstanceError
from math import e, pi

import numpy as np
import pytest

from Integration.quadrature import Rule, integrate, integrate_table
from Integration.runge import refine, richardson


@pytest.mark.parametrize(
    ('rule', 'expected', 'evaluations'),
    [
        (Rule.LEFT, 0.25, 2),
        (Rule.RIGHT, 0.75, 2),
        (Rule.MIDPOINT, 0.5, 2),
        (Rule.TRAPEZOID, 0.5, 3),
        (Rule.SIMPSON, 0.5, 3),
        (Rule.GAUSS2, 0.5, 4),
        (Rule.GAUSS3, 0.5, 6),
        (Rule.GAUSS4, 0.5, 8),
    ],
)
def test_linear_rule_values_and_point_counts(rule, expected, evaluations):
    points = []

    def linear(x):
        points.extend(x)
        return x

    result = integrate(linear, 0, 1, 2, rule)
    assert result.value == pytest.approx(expected)
    assert result.evaluations == len(points) == evaluations


@pytest.mark.parametrize('rule', list(Rule))
def test_scalar_constant_over_reversed_interval(rule):
    assert integrate(lambda x: 2, 3, 1, 4, rule.value).value == pytest.approx(-4)


def test_reversed_left_rule_uses_the_start_of_each_directed_panel():
    assert integrate(lambda x: x, 1, 0, 2, 'left').value == pytest.approx(-0.75)


def test_scalar_constant_is_scaled_without_underflowing_intermediate_weights():
    tiny = float.fromhex('0x0.0000000000001p-1022')
    assert integrate(lambda x: tiny, 0, 1e308, 4, 'simpson').value == tiny * 1e308


@pytest.mark.parametrize('n', [2, 4])
def test_vectorized_simpson_preserves_smallest_subnormal_samples(n):
    tiny = float.fromhex('0x0.0000000000001p-1022')
    scalar = integrate(lambda x: tiny, 0, 1e308, n, 'simpson')
    vector = integrate(lambda x: np.full_like(x, tiny), 0, 1e308, n, 'simpson')
    assert vector.evaluations == scalar.evaluations == n + 1
    assert vector.value == pytest.approx(scalar.value, rel=1e-15, abs=0)


def test_zero_width_skips_callback_and_result_is_frozen():
    def unexpected(x):
        pytest.fail('A zero-width interval must not sample the integrand')

    result = integrate(unexpected, 1, 1, 2, Rule.SIMPSON)
    assert (result.value, result.evaluations) == (0.0, 0)
    with pytest.raises(FrozenInstanceError):
        result.value = 1.0


@pytest.mark.parametrize(
    ('rule', 'n', 'degree'),
    [(Rule.SIMPSON, 4, 3), (Rule.GAUSS2, 1, 3),
     (Rule.GAUSS3, 1, 5), (Rule.GAUSS4, 1, 7)],
)
def test_polynomial_exactness_on_shifted_interval(rule, n, degree):
    for k in range(degree + 1):
        result = integrate(lambda x: (x - 3) ** k, 1, 5, n, rule)
        exact = 0 if k % 2 else 2 ** (k + 2) / (k + 1)
        assert result.value == pytest.approx(exact, rel=1e-13, abs=1e-13)


def test_composite_gauss_on_sine_and_simpson_on_exponential():
    assert integrate(np.sin, 0, pi, 8, 'gauss4').value == pytest.approx(2, abs=1e-12)
    assert integrate(np.exp, 0, 1, 32, 'simpson').value == pytest.approx(e - 1, abs=1e-8)


@pytest.mark.parametrize(('rule', 'expected'), [('left', 0.25), ('right', 0.75),
                                                ('trapezoid', 0.5), ('simpson', 0.5)])
def test_table_rules_and_orientation(rule, expected):
    x = [0, 0.5, 1]
    forward = integrate_table(x, x, rule)
    reverse = integrate_table(x[::-1], x[::-1], rule)
    assert forward.value == pytest.approx(expected)
    assert reverse.value == pytest.approx(expected - 1)
    assert forward.evaluations == reverse.evaluations == 0


def test_uniform_table_can_be_translated_far_from_zero():
    x = np.linspace(1e8, 1e8 + 1, 11)
    assert integrate_table(x, x - x[0], 'trapezoid').value == pytest.approx(0.5)
    assert integrate_table(x[::-1], (x - x[0])[::-1], 'trapezoid').value == pytest.approx(-0.5)


@pytest.mark.parametrize('reverse', [False, True])
def test_table_rejects_materially_uneven_rounded_steps(reverse):
    a = 2**53
    x = [a, a + 4, a + 6]
    if reverse:
        x.reverse()
    with pytest.raises(ValueError, match='equally spaced'):
        integrate_table(x, [0, 1, 2], 'trapezoid')


@pytest.mark.parametrize(('rule', 'width'), [('simpson', 6), ('midpoint', 12), ('gauss2', 12)])
@pytest.mark.parametrize('reverse', [False, True])
def test_analytic_rule_rejects_materially_distorted_geometry(rule, width, reverse):
    # Width 6 distorts the panel boundaries. Width 12 gives exact boundaries,
    # but rounds distinct, strictly interior nodes away from their fractions.
    a = 2**53
    b = a + width
    if reverse:
        a, b = b, a
    with pytest.raises(ValueError, match='distorted'):
        integrate(lambda x: pytest.fail('must not sample'), a, b, 2, rule)


@pytest.mark.parametrize('rule', ['trapezoid', 'midpoint', 'gauss4'])
def test_analytic_grid_can_be_translated_far_from_zero(rule):
    a = 1e8
    assert integrate(lambda x: x - a, a, a + 1, 10, rule).value == pytest.approx(0.5)


@pytest.mark.parametrize(
    ('x', 'y', 'rule'),
    [
        ([0], [1], 'trapezoid'),
        ([0, 1], [1], 'trapezoid'),
        ([[0, 1]], [[0, 1]], 'trapezoid'),
        ([0, 0, 1], [1, 2, 3], 'left'),
        ([0, 1, 0], [1, 2, 3], 'right'),
        ([0, 0.5, 2], [1, 2, 3], 'trapezoid'),
        ([0, 1, np.inf], [1, 2, 3], 'trapezoid'),
        ([0, 1], [1, np.nan], 'trapezoid'),
        ([0, 1], [1, 2], 'simpson'),
        *[([0, 1, 2], [1, 2, 3], rule)
          for rule in ('midpoint', 'gauss2', 'gauss3', 'gauss4')],
    ],
)
def test_invalid_table_inputs(x, y, rule):
    with pytest.raises(ValueError):
        integrate_table(x, y, rule)


@pytest.mark.parametrize(
    ('a', 'b', 'n', 'rule'),
    [(0, 1, 0, 'left'), (0, 1, True, 'right'), (0, 1, 2.0, 'midpoint'),
     (0, 1, 3, 'simpson'), (0, np.inf, 2, 'left'), (0, 1, 2, 'unknown')],
)
def test_invalid_analytic_parameters(a, b, n, rule):
    with pytest.raises(ValueError):
        integrate(lambda x: x, a, b, n, rule)


@pytest.mark.parametrize('bad_output', [[1], [[1], [2]], [1j, 1j]])
def test_invalid_callback_output(bad_output):
    with pytest.raises(ValueError):
        integrate(lambda x: bad_output, 0, 1, 2, 'left')


def test_richardson_trapezoid_matches_simpson_on_lab_table():
    x = np.arange(9) / 4
    y = np.array([1.000000, 0.989616, 0.958851, 0.908852, 0.841471,
                  0.759188, 0.664997, 0.562278, 0.454649])
    coarse = integrate_table(x[::2], y[::2], 'trapezoid').value
    fine = integrate_table(x, y, 'trapezoid').value
    estimate = richardson(coarse, fine, 'trapezoid')
    simpson = integrate_table(x, y, 'simpson').value
    assert coarse == pytest.approx(1.59632175, abs=1e-14, rel=0)
    assert fine == pytest.approx(1.603144375, abs=1e-14, rel=0)
    assert estimate.refined == pytest.approx(simpson, abs=2e-15, rel=0)


@pytest.mark.parametrize(
    ('rule', 'denominator'),
    [(Rule.LEFT, 1), (Rule.RIGHT, 1), (Rule.MIDPOINT, 3), (Rule.TRAPEZOID, 3),
     (Rule.SIMPSON, 15), (Rule.GAUSS2, 15), (Rule.GAUSS3, 63), (Rule.GAUSS4, 255)],
)
def test_richardson_uses_the_rules_order_and_preserves_correction_sign(rule, denominator):
    estimate = richardson(2, 1, rule)
    assert estimate.correction == pytest.approx(-1 / denominator)
    assert estimate.refined == pytest.approx(1 - 1 / denominator)
    assert estimate.estimated_error == pytest.approx(1 / denominator)


def test_refine_doubles_until_the_fine_error_estimate_meets_tolerance():
    points = []

    def square(x):
        points.extend(x)
        return x**2

    result = refine(square, 0, 1, Rule.TRAPEZOID, 0.011)
    assert (result.status, result.n, result.evaluations) == ('accepted', 4, len(points))
    assert result.evaluations == 10
    assert result.value == pytest.approx(0.34375)
    assert result.correction == pytest.approx(-1 / 96)
    assert result.refined == pytest.approx(1 / 3)
    assert result.estimated_error == pytest.approx(1 / 96)


def test_simpson_refinement_starts_at_two_and_returns_last_pair_on_budget_exhaustion():
    result = refine(np.exp, 0, 1, 'simpson', 1e-15, max_refinements=1)
    assert (result.status, result.n, result.evaluations) == ('budget_exhausted', 4, 8)
    assert result.value == integrate(np.exp, 0, 1, 4, 'simpson').value
    assert result.estimated_error > 1e-15


def test_zero_refinement_budget_has_no_fine_result():
    result = refine(np.exp, 0, 1, 'simpson', 1e-6, max_refinements=0)
    assert (result.status, result.n, result.evaluations) == ('budget_exhausted', 2, 3)
    assert result.value is result.correction is result.refined is result.estimated_error is None


def test_refine_zero_width_skips_callback():
    result = refine(lambda x: pytest.fail('must not sample'), 1, 1, 'simpson', 1e-6)
    assert (result.status, result.n, result.evaluations) == ('accepted', 2, 0)
    assert result.value == result.correction == result.refined == result.estimated_error == 0


@pytest.mark.parametrize('bad_grid', ['coarse', 'fine'])
def test_refine_counts_nonfinite_samples_and_exits(bad_grid):
    def integrand(x):
        return np.divide(1, x if bad_grid == 'coarse' else x - 0.5)

    result = refine(integrand, 0, 1, 'trapezoid', 1e-6)
    assert result.status == 'nonfinite'
    assert (result.n, result.evaluations) == ((1, 2) if bad_grid == 'coarse' else (2, 5))
    assert result.value is result.estimated_error is None


def test_initial_grid_exhaustion_does_not_evaluate_rounded_interior_nodes():
    result = refine(lambda x: pytest.fail('must not sample'), 1, np.nextafter(1., 2.),
                    'gauss2', 1e-20)
    assert (result.status, result.n, result.evaluations) == ('grid_exhausted', 1, 0)
    assert result.value is None


def test_grid_exhaustion_preserves_last_usable_pair():
    b = 1 + 2 * np.spacing(1.)
    result = refine(lambda x: x == 1, 1, b, 'trapezoid', 1e-20)
    assert (result.status, result.n, result.evaluations) == ('grid_exhausted', 2, 5)
    assert result.value == pytest.approx((b - 1) / 4, abs=0)
    assert result.estimated_error > 1e-20


@pytest.mark.parametrize(('tolerance', 'budget'), [(0, 1), (-1, 1), (np.inf, 1),
                                                  (np.nan, 1), (1e-6, -1), (1e-6, 1.5)])
def test_refine_rejects_invalid_tolerance_and_budget(tolerance, budget):
    with pytest.raises(ValueError):
        refine(np.exp, 0, 1, 'simpson', tolerance, max_refinements=budget)
