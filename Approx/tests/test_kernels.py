import unittest
import warnings

import numpy as np

from Approx.src import least_squares, newton, spline, tridiagonal


class NewtonTests(unittest.TestCase):
    def test_recovers_cubic_at_nodes_and_inside_and_outside_interval(self):
        def cubic(x):
            return 2.0 - 3.0 * x + 0.5 * x**2 + x**3

        for nodes in ([-2, -1, 0, 1], [1.5, -2, 0, 0.25]):
            with self.subTest(nodes=nodes):
                x = np.array(nodes)
                model = newton.fit(x, cubic(x))
                np.testing.assert_allclose(model.evaluate(x), cubic(x), atol=1e-12)
                query = np.array([[-3.0, -0.5], [0.5, 2.0]])
                np.testing.assert_allclose(model.evaluate(query), cubic(query), atol=1e-12)
                self.assertAlmostEqual(model.evaluate(3.0), cubic(3.0))

    def test_one_node_gives_a_constant(self):
        model = newton.fit([2], [4])
        np.testing.assert_allclose(model.evaluate([-10, 2, 20]), [4, 4, 4])


class TridiagonalTests(unittest.TestCase):
    def test_solves_known_nonsymmetric_system_without_mutating_inputs(self):
        inputs = tuple(np.array(v) for v in ([-1, 3], [4, 5, 6], [2, -2], [0, -17, 12]))
        original = tuple(v.copy() for v in inputs)
        np.testing.assert_allclose(tridiagonal.solve(*inputs), [1, -2, 3], atol=1e-12)
        for current, before in zip(inputs, original):
            np.testing.assert_array_equal(current, before)

    def test_random_diagonally_dominant_systems_match_numpy_and_have_small_residuals(self):
        rng = np.random.default_rng(42)
        for n in (2, 5, 30):
            with self.subTest(n=n):
                lower, upper = rng.uniform(-2, 2, size=(2, n - 1))
                diagonal = 1 + np.r_[0, np.abs(lower)] + np.r_[np.abs(upper), 0]
                rhs = rng.normal(size=n)
                matrix = np.diag(diagonal) + np.diag(lower, -1) + np.diag(upper, 1)
                solution = tridiagonal.solve(lower, diagonal, upper, rhs)
                np.testing.assert_allclose(solution, np.linalg.solve(matrix, rhs), atol=1e-12)
                np.testing.assert_allclose(matrix @ solution - rhs, 0, atol=1e-12)

    def test_single_equation_accepts_empty_off_diagonals_and_a_small_nonzero_pivot(self):
        np.testing.assert_allclose(tridiagonal.solve([], [1e-30], [], [4e-30]), [4])

    def test_rejects_bad_dimensions_nonreal_and_nonfinite_data(self):
        for args in (
            ([], [], [], []),
            ([], [1, 2], [1], [1, 2]),
            ([1], [1, 2], [1, 2], [1, 2]),
            ([1], [1, 2], [1], [1]),
            ([], [[1]], [], [1]),
            ([], [1], [], ["2"]),
            ([np.inf], [1, 2], [1], [1, 2]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                tridiagonal.solve(*args)

    def test_rejects_zero_pivots_at_start_or_after_elimination(self):
        for diagonal in ([0, 2], [1, 1]):
            with self.subTest(diagonal=diagonal), self.assertRaises(ValueError):
                tridiagonal.solve([1], diagonal, [1], [1, 2])


class SplineTests(unittest.TestCase):
    def test_rejects_overflow_in_adjacent_secant_data_without_warning(self):
        for nodes, values, message in (
            ([-1e308, 1e308], [0, 1], "node spacing"),
            ([0, 4], [-1e308, 1e308], "value differences"),
            ([0, 0.25], [0, 1e308], "secant slopes"),
        ):
            with self.subTest(nodes=nodes, values=values), warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                with self.assertRaisesRegex(ValueError, message):
                    spline.fit(nodes, values)

    def test_large_finite_two_node_spacing_still_gives_a_line(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            model = spline.fit([0, 1e308], [0, 1])
            for continuation in ("cubic", "tangent"):
                np.testing.assert_allclose(
                    model.evaluate([5e307, 1e308, 1.5e308], continuation=continuation),
                    [0.5, 1, 1.5],
                    atol=1e-12,
                )

    def test_right_continuations_for_natural_and_clamped_boundaries(self):
        for boundary, cubic_at_3, tangent_at_3 in (
            ("natural", -1.0, -1.5),
            ("clamped", 1.0, -1.0),
        ):
            with self.subTest(boundary=boundary):
                model = spline.fit([0, 1, 2], [0, 1, 0], boundary=boundary)
                self.assertAlmostEqual(model.evaluate(3), cubic_at_3)
                np.testing.assert_allclose(
                    model.evaluate([[0, 1], [2, 3]], continuation="tangent"),
                    [[0, 1], [0, tangent_at_3]],
                    atol=1e-12,
                )

    def test_recovers_line_with_two_or_more_nodes_for_both_boundaries(self):
        for nodes in (np.array([-2, 4]), np.array([-2, -0.5, 0.25, 4])):
            for boundary in ("natural", "clamped"):
                with self.subTest(nodes=nodes, boundary=boundary):
                    model = spline.fit(nodes, 1.5 * nodes - 3, boundary=boundary)
                    query = np.array([-2, -1.5, 0, 3, 4, 8])
                    for continuation in ("cubic", "tangent"):
                        np.testing.assert_allclose(
                            model.evaluate(query, continuation=continuation),
                            1.5 * query - 3,
                            atol=1e-12,
                        )

    def test_joins_with_two_continuous_derivatives_and_meets_boundary_conditions(self):
        nodes = np.array([-2, -0.5, 0.25, 2.5, 4])
        values = np.array([3, -1, 2, 1, 5])
        for boundary in ("natural", "clamped"):
            with self.subTest(boundary=boundary):
                model = spline.fit(nodes, values, boundary=boundary)

                def one_sided_limits(knot, direction):
                    # Sample strictly in one segment and recover its value, slope,
                    # and curvature at the knot without accessing spline state.
                    offsets = direction * np.arange(1, 5) / 8
                    coeffs = np.polynomial.polynomial.polyfit(
                        offsets, model.evaluate(knot + offsets), 3
                    )
                    return coeffs[:3] * [1, 1, 2]

                np.testing.assert_allclose(model.evaluate(nodes), values, atol=1e-12)
                for knot in nodes[1:-1]:
                    np.testing.assert_allclose(
                        one_sided_limits(knot, -1), one_sided_limits(knot, 1), atol=1e-10
                    )
                left = one_sided_limits(nodes[0], 1)
                right = one_sided_limits(nodes[-1], -1)
                if boundary == "natural":
                    np.testing.assert_allclose([left[2], right[2]], [0, 0], atol=1e-10)
                else:
                    secants = np.diff(values) / np.diff(nodes)
                    np.testing.assert_allclose([left[1], right[1]], secants[[0, -1]], atol=1e-10)

    def test_natural_spline_matches_scipy_inside_and_to_the_right(self):
        try:
            from scipy.interpolate import CubicSpline
        except ImportError:
            self.skipTest("SciPy is not installed")
        nodes = [-2, 0, 0.25, 1, 4.5]
        values = [1, 4, 2, 3, 5]
        model = spline.fit(nodes, values)
        reference = CubicSpline(nodes, values, bc_type="natural")
        query = np.linspace(-2, 6, 100)
        np.testing.assert_allclose(model.evaluate(query), reference(query), atol=1e-12)

    def test_rejects_unsorted_nodes_unknown_options_and_left_continuation(self):
        with self.assertRaises(ValueError):
            spline.fit([1, 0], [1, 0])
        with self.assertRaises(ValueError):
            spline.fit([0, 1], [0, 1], boundary="periodic")
        model = spline.fit([0, 1], [0, 1])
        with self.assertRaises(ValueError):
            model.evaluate(2, continuation="constant")
        for continuation in ("cubic", "tangent"):
            with self.subTest(continuation=continuation), self.assertRaises(ValueError):
                model.evaluate([0, -0.1, 2], continuation=continuation)


class LeastSquaresTests(unittest.TestCase):
    def test_recovers_polynomial_from_overdetermined_data(self):
        def polynomial(x):
            return 2.0 + 0.75 * x - 1.5 * x**2

        nodes = np.array([3.5, 0, -2, 0.25, 2, -1])
        model = least_squares.fit(nodes, polynomial(nodes), degree=2)
        np.testing.assert_allclose(model.coefficients, [2, 0.75, -1.5], atol=1e-12)
        query = np.array([[-3, 0], [1, 4]])
        np.testing.assert_allclose(model.evaluate(query), polynomial(query), atol=1e-12)
        self.assertAlmostEqual(model.evaluate(1.0), polynomial(1.0))

    def test_noisy_fit_matches_numpy_lstsq_in_coefficients_and_predictions(self):
        rng = np.random.default_rng(185)
        nodes = np.linspace(-2.0, 1.0, 18)
        values = 0.2 - nodes + nodes**2 + rng.normal(0, 0.1, size=nodes.size)
        degree = 3
        design = np.vander(nodes, degree + 1, increasing=True)
        expected, *_ = np.linalg.lstsq(design, values, rcond=None)
        model = least_squares.fit(nodes, values, degree)
        np.testing.assert_allclose(model.coefficients, expected, atol=1e-12)
        query = np.linspace(-3, 2, 14)
        np.testing.assert_allclose(
            model.evaluate(query), np.vander(query, degree + 1, increasing=True) @ expected,
            atol=1e-12,
        )

    def test_degree_zero_fits_the_mean_and_diagnostics_do_not_expose_state(self):
        model = least_squares.fit([1, 5, 8], [2, 3, 10], degree=np.int64(0))
        model.coefficients[0] = 100
        np.testing.assert_allclose(model.evaluate([-2, 1, 8]), [5, 5, 5], atol=1e-12)

    def test_requires_an_integer_degree_and_a_strictly_overdetermined_system(self):
        for degree in (-1, 1.0, True, "1", 2, 3):
            with self.subTest(degree=degree), self.assertRaises(ValueError):
                least_squares.fit([0, 1, 2], [2, 4, 9], degree=degree)

    def test_rejects_numerically_rank_deficient_monomial_design(self):
        with self.assertRaises(ValueError):
            least_squares.fit([0, 1e-20, 2e-20, 3e-20], [1, 2, 3, 4], degree=2)


class FittedModelContractTests(unittest.TestCase):
    @staticmethod
    def fit_functions():
        return (newton.fit, spline.fit, lambda x, y: least_squares.fit(x, y, degree=1))

    def test_rejects_invalid_training_data(self):
        for fit in self.fit_functions():
            for x, y in (
                ([0, 1, 2], [1, 2]),
                ([[0, 1, 2]], [1, 2, 3]),
                ([0, 1, 2], [[1], [2], [3]]),
                ([0, 1, 1], [1, 2, 3]),
                ([0, 1, np.inf], [1, 2, 3]),
                ([0, 1, 2], [1, np.nan, 3]),
                (["0", "1", "2"], [1, 2, 3]),
                ([0, 1, 2], [1, 2, 3j]),
                ([], []),
            ):
                with self.subTest(fit=fit, x=x, y=y), self.assertRaises(ValueError):
                    fit(x, y)
        with self.assertRaises(ValueError):
            spline.fit([0], [1])

    def test_rejects_nonreal_and_nonfinite_queries(self):
        for fit in self.fit_functions():
            model = fit([0, 1, 2], [1, 2, 3])
            for query in ("1", [1j], np.nan, [0, np.inf]):
                with self.subTest(fit=fit, query=query), self.assertRaises(ValueError):
                    model.evaluate(query)

    def test_training_array_mutation_does_not_change_fitted_predictions(self):
        for fit in self.fit_functions():
            with self.subTest(fit=fit):
                x, y = np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0, 3.0])
                model = fit(x, y)
                x[:] = 100
                y[:] = -100
                np.testing.assert_allclose(model.evaluate([0.5, 3]), [1.5, 4], atol=1e-12)
