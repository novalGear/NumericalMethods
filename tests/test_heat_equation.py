import csv
import json
import tempfile
import unittest
from dataclasses import replace
from math import log2
from pathlib import Path

import numpy as np

from HeatEquation import solve_bicgstab, solve_cg, solve_pcg
from HeatEquation.convergence import (
    restrict_to_coarse,
    run_grid_convergence,
    run_smooth_harmonic_verification,
)
from HeatEquation.discrete_problem import (
    DiscreteHeatSystem,
    apply_boundary_conditions,
    apply_interior_operator,
    interior_residual,
    residual_l2,
    residual_max,
)
from HeatEquation.experiments import (
    CG_PCG_CONDITION_MAX_UNKNOWNS,
    compare_methods,
    run_cg_pcg_study,
    run_solver_scaling,
    scan_sor,
)
from HeatEquation.main import _parse_grid
from HeatEquation.model import (
    BoundaryConditions,
    HeatProblem,
    SolverStatus,
    StoppingCriteria,
    StoppingRule,
)
from HeatEquation.plotting import save_experiment_plots
from HeatEquation.serialization import write_experiment
from HeatEquation.solvers import solve_gauss_seidel, solve_jacobi, solve_sor


class HeatEquationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.problem = HeatProblem(
            lx=2.0,
            ly=1.0,
            nx=9,
            ny=7,
            boundaries=BoundaryConditions(left=0, right=100, bottom=20, top=60),
        )
        self.criteria = StoppingCriteria(tolerance=1e-8, max_iterations=50_000)

    def test_problem_criteria_and_boundary_field_are_validated(self) -> None:
        field = apply_boundary_conditions(self.problem)
        self.assertEqual(field.shape, (7, 9))
        self.assertAlmostEqual(self.problem.hx, 0.25)
        self.assertNotEqual(self.problem.hx, self.problem.hy)
        self.assertEqual(field[0, 0], 10.0)
        self.assertEqual(field[-1, -1], 80.0)
        self.assertFalse(field.flags.writeable)
        with self.assertRaises(ValueError):
            HeatProblem(1, 1, 2, 5, self.problem.boundaries)
        with self.assertRaises(ValueError):
            HeatProblem(1e-200, 1, 3, 3, self.problem.boundaries)
        with self.assertRaises(ValueError):
            StoppingCriteria(tolerance=0)
        with self.assertRaises(TypeError):
            StoppingCriteria(max_iterations=True)

    def test_coordinate_boundaries_and_corner_overflow_are_checked(self) -> None:
        exact = lambda x, y: np.exp(x) * np.cos(y)
        problem = HeatProblem(
            1.0,
            0.5,
            6,
            5,
            BoundaryConditions(
                left=lambda y: exact(0, y),
                right=lambda y: exact(1, y),
                bottom=lambda x: exact(x, 0),
                top=lambda x: exact(x, 0.5),
            ),
        )
        field = apply_boundary_conditions(problem)
        self.assertAlmostEqual(field[2, 0], exact(0, problem.y[2]))
        self.assertAlmostEqual(field[0, 3], exact(problem.x[3], 0))
        bad = HeatProblem(
            1,
            1,
            3,
            3,
            BoundaryConditions(lambda _: 1e308, 0, lambda _: 1e308, 0),
        )
        # A mathematically finite average is computed without overflowing.
        self.assertEqual(apply_boundary_conditions(bad)[0, 0], 1e308)
        invalid = HeatProblem(
            1,
            1,
            3,
            3,
            BoundaryConditions(lambda _: float("inf"), 0, 0, 0),
        )
        with self.assertRaisesRegex(ValueError, "left boundary"):
            apply_boundary_conditions(invalid)

    def test_anisotropic_stencil_has_hand_computed_residual_and_update(self) -> None:
        problem = HeatProblem(
            2,
            1,
            3,
            3,
            BoundaryConditions(left=2, right=4, bottom=6, top=8),
        )
        initial = np.array(apply_boundary_conditions(problem), copy=True)
        initial[1, 1] = 0
        self.assertEqual(residual_max(problem, initial), 62.0)
        result = solve_jacobi(problem, StoppingCriteria(1e-30, 1), initial)
        self.assertAlmostEqual(result.field[1, 1], 6.2)
        self.assertEqual(result.status, SolverStatus.MAX_ITER)

    def test_relative_residual_l2_uses_true_interior_pde_residual(self) -> None:
        problem = HeatProblem(
            3,
            1,
            4,
            3,
            BoundaryConditions(left=10, right=0, bottom=0, top=0),
        )
        initial = np.array(apply_boundary_conditions(problem), copy=True)
        initial[1, 1:-1] = [1.0, 2.0]

        self.assertAlmostEqual(residual_l2(problem, initial), np.sqrt(365.0))
        result = solve_jacobi(problem, StoppingCriteria(1e-30, 1), initial)
        self.assertEqual(result.history[0].relative_residual_l2, 1.0)
        self.assertAlmostEqual(result.history[1].relative_residual_l2, 0.1)

    def test_stopping_rule_is_validated_and_selects_the_requested_residual(self) -> None:
        with self.assertRaises(TypeError):
            StoppingCriteria(rule="relative_l2_residual")

        problem = HeatProblem(
            3,
            1,
            4,
            3,
            BoundaryConditions(left=10, right=0, bottom=0, top=0),
        )
        initial = np.array(apply_boundary_conditions(problem), copy=True)
        initial[1, 1:-1] = [1.0, 2.0]
        absolute = solve_jacobi(problem, StoppingCriteria(0.15, 1), initial)
        relative = solve_jacobi(
            problem,
            StoppingCriteria(0.15, 1, StoppingRule.RELATIVE_L2),
            initial,
        )

        self.assertEqual(absolute.status, SolverStatus.MAX_ITER)
        self.assertEqual(relative.status, SolverStatus.CONVERGED)
        self.assertAlmostEqual(relative.history[-1].relative_residual_l2, 0.1)

    def test_all_solver_histories_normalize_the_initial_l2_residual(self) -> None:
        results = (
            solve_jacobi(self.problem, self.criteria),
            solve_gauss_seidel(self.problem, self.criteria),
            solve_sor(self.problem, 1.5, self.criteria),
            solve_cg(self.problem, self.criteria),
            solve_bicgstab(self.problem, self.criteria),
        )
        self.assertTrue(
            all(result.history[0].relative_residual_l2 == 1.0 for result in results)
        )

        exact_problem = HeatProblem(
            1, 1, 4, 4, BoundaryConditions(left=7, right=7, bottom=7, top=7)
        )
        exact_results = (
            solve_jacobi(exact_problem, self.criteria),
            solve_gauss_seidel(exact_problem, self.criteria),
            solve_sor(exact_problem, 1.5, self.criteria),
            solve_cg(exact_problem, self.criteria),
            solve_bicgstab(exact_problem, self.criteria),
        )
        self.assertTrue(
            all(
                result.history[0].relative_residual_l2 == 0.0
                for result in exact_results
            )
        )

    def test_anisotropic_interior_operator_has_hand_computed_shape_and_values(self) -> None:
        problem = HeatProblem(
            3,
            1,
            5,
            4,
            BoundaryConditions(left=0, right=0, bottom=0, top=0),
        )
        interior = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

        applied = apply_interior_operator(problem, interior)

        self.assertEqual(applied.shape, (2, 3))
        np.testing.assert_allclose(
            applied,
            [[-18.0, -9.0, 64.0 / 9.0], [205.0 / 3.0, 72.0, 841.0 / 9.0]],
        )
        np.testing.assert_array_equal(interior, [[1, 2, 3], [4, 5, 6]])
        with self.assertRaisesRegex(ValueError, "interior must have shape"):
            apply_interior_operator(problem, np.zeros((3, 2)))

    def test_public_interior_operator_does_not_evaluate_boundary_callables(self) -> None:
        def unavailable_boundary(_coordinate: float) -> float:
            raise RuntimeError("boundary data are unavailable")

        problem = HeatProblem(
            2,
            1,
            4,
            3,
            BoundaryConditions(
                unavailable_boundary,
                unavailable_boundary,
                unavailable_boundary,
                unavailable_boundary,
            ),
            conductivity=lambda x, _y: 1.0 + x,
        )

        applied = apply_interior_operator(problem, np.ones((1, 2)))

        self.assertEqual(applied.shape, (1, 2))
        self.assertTrue(np.all(np.isfinite(applied)))
        with self.assertRaises(RuntimeError):
            interior_residual(problem, np.zeros((3, 4)))

    def test_default_conductivity_is_one_and_constant_conductivity_scales_operator(self) -> None:
        boundaries = BoundaryConditions(left=1, right=2, bottom=3, top=4)
        default = HeatProblem(3, 1, 5, 4, boundaries)
        scaled = HeatProblem(3, 1, 5, 4, boundaries, conductivity=7.5)
        interior = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

        self.assertEqual(default.conductivity, 1.0)
        np.testing.assert_allclose(
            apply_interior_operator(scaled, interior),
            7.5 * apply_interior_operator(default, interior),
        )
        field = np.array(apply_boundary_conditions(default), copy=True)
        field[1:-1, 1:-1] = interior
        np.testing.assert_allclose(
            interior_residual(scaled, field),
            7.5 * interior_residual(default, field),
        )

    def test_constant_conductivity_scale_does_not_change_temperature_solution(self) -> None:
        boundaries = BoundaryConditions(left=3, right=91, bottom=17, top=64)
        unit = HeatProblem(2, 1, 9, 7, boundaries, conductivity=1.0)
        scaled = HeatProblem(2, 1, 9, 7, boundaries, conductivity=37.0)
        criteria = StoppingCriteria(1e-11, 2_000, StoppingRule.RELATIVE_L2)

        unit_result = solve_cg(unit, criteria)
        scaled_result = solve_cg(scaled, criteria)

        self.assertEqual(unit_result.status, SolverStatus.CONVERGED)
        self.assertEqual(scaled_result.status, SolverStatus.CONVERGED)
        np.testing.assert_allclose(unit_result.field, scaled_result.field, atol=1e-9)

    def test_conductivity_is_sampled_at_all_nodes_and_invalid_values_are_rejected(self) -> None:
        boundaries = BoundaryConditions(left=0, right=0, bottom=0, top=0)
        sampled = []

        def conductivity(x: float, y: float) -> float:
            sampled.append((x, y))
            return 1.0 + x + y

        problem = HeatProblem(2, 1, 4, 3, boundaries, conductivity)
        self.assertEqual(len(sampled), problem.nx * problem.ny)
        self.assertIn((0.0, 0.0), sampled)
        self.assertIn((2.0, 1.0), sampled)
        self.assertEqual(problem.conductivity_values.shape, (problem.ny, problem.nx))
        self.assertFalse(problem.conductivity_values.flags.writeable)
        with self.assertRaises(ValueError):
            problem.conductivity_values[0, 0] = 10.0
        apply_interior_operator(problem, np.ones((problem.ny - 2, problem.nx - 2)))
        self.assertEqual(len(sampled), problem.nx * problem.ny)

        for invalid in (0.0, -1.0, np.nan, np.inf, True, [1.0]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                HeatProblem(1, 1, 3, 3, boundaries, invalid)
        with self.assertRaisesRegex(ValueError, "conductivity"):
            HeatProblem(1, 1, 3, 3, boundaries, lambda _x, _y: 0.0)

        def evaluation_error(_x: float, _y: float) -> float:
            raise RuntimeError("material lookup failed")

        with self.assertRaisesRegex(ValueError, "conductivity"):
            HeatProblem(1, 1, 3, 3, boundaries, evaluation_error)

    def test_material_interface_uses_one_harmonic_shared_face_weight(self) -> None:
        problem = HeatProblem(
            3,
            2,
            4,
            3,
            BoundaryConditions(left=0, right=0, bottom=0, top=0),
            conductivity=lambda x, _y: 1.0 if x <= 1.0 else 9.0,
        )
        basis_left = np.array([[1.0, 0.0]])
        basis_right = np.array([[0.0, 1.0]])

        matrix = np.column_stack(
            (
                apply_interior_operator(problem, basis_left).ravel(),
                apply_interior_operator(problem, basis_right).ravel(),
            )
        )

        np.testing.assert_allclose(matrix, [[4.8, -1.8], [-1.8, 28.8]])
        shared_weight = 2.0 * 1.0 * 9.0 / (1.0 + 9.0)
        self.assertAlmostEqual(-matrix[0, 1], shared_weight)
        left_temperature, right_temperature = 2.0, 5.0
        left_face_flux = -matrix[0, 1] * (left_temperature - right_temperature)
        right_face_flux = -matrix[1, 0] * (right_temperature - left_temperature)
        self.assertAlmostEqual(left_face_flux + right_face_flux, 0.0)

    def test_discrete_system_exposes_reusable_solver_calculations(self) -> None:
        boundary_samples = []

        def boundary(value: float):
            def evaluate(coordinate: float) -> float:
                boundary_samples.append(coordinate)
                return value

            return evaluate

        problem = HeatProblem(
            2,
            1,
            3,
            3,
            BoundaryConditions(
                left=boundary(2),
                right=boundary(4),
                bottom=boundary(6),
                top=boundary(8),
            ),
        )
        system = DiscreteHeatSystem(problem)
        field = system.prepare_field(np.zeros((3, 3)))
        self.assertEqual(len(boundary_samples), 12)

        self.assertEqual(system.apply(np.array([[1.0]])).item(), 10.0)
        self.assertEqual(system.residual(field).item(), 62.0)
        self.assertEqual(system.residual_max(field), 62.0)
        self.assertEqual(system.residual_l2(field), 62.0)
        self.assertAlmostEqual(system.jacobi_target(field).item(), 6.2)
        self.assertAlmostEqual(system.local_equilibrium(field, 1, 1), 6.2)
        self.assertEqual(system.jacobi_precondition(np.array([[20.0]])).item(), 2.0)
        self.assertEqual(len(boundary_samples), 12)

    def test_system_residual_uses_supplied_boundaries_without_resampling(self) -> None:
        boundary_samples = []

        def boundary(coordinate: float) -> float:
            boundary_samples.append(coordinate)
            return 100.0

        problem = HeatProblem(
            2,
            1,
            3,
            3,
            BoundaryConditions(boundary, boundary, boundary, boundary),
        )
        system = DiscreteHeatSystem(problem)
        samples_after_construction = len(boundary_samples)
        field = np.zeros((3, 3))
        field[1, 0] = 1.0
        field[1, 2] = 2.0
        field[0, 1] = 3.0
        field[2, 1] = 4.0

        np.testing.assert_array_equal(system.residual(field), [[31.0]])
        self.assertEqual(len(boundary_samples), samples_after_construction)

    def test_heterogeneous_conductivity_has_zero_residual_for_a_constant_field(self) -> None:
        problem = HeatProblem(
            2.5,
            1.0,
            6,
            4,
            BoundaryConditions(left=37, right=37, bottom=37, top=37),
            conductivity=lambda x, y: 0.25 + (x + 0.2) ** 2 + 3.0 * y,
        )
        field = np.full((problem.ny, problem.nx), 37.0)

        np.testing.assert_array_equal(interior_residual(problem, field), 0.0)

    def test_extreme_constant_field_cancels_before_weighted_products(self) -> None:
        temperature = 1e308
        problem = HeatProblem(
            1,
            1,
            3,
            3,
            BoundaryConditions(
                left=temperature,
                right=temperature,
                bottom=temperature,
                top=temperature,
            ),
        )
        system = DiscreteHeatSystem(problem)
        field = np.full((problem.ny, problem.nx), temperature)

        np.testing.assert_array_equal(system.residual(field), 0.0)
        np.testing.assert_array_equal(system.jacobi_target(field), temperature)
        self.assertEqual(system.local_equilibrium(field, 1, 1), temperature)

    def test_discrete_system_rejects_underflowed_directional_coefficients(self) -> None:
        problem = HeatProblem(
            1e200,
            1,
            3,
            3,
            BoundaryConditions(left=0, right=0, bottom=0, top=0),
        )

        with self.assertRaisesRegex(ValueError, "positive finite stencil"):
            DiscreteHeatSystem(problem)

    def test_public_operator_is_symmetric_positive_definite_on_rectangular_grid(self) -> None:
        for nx, ny, conductivity in (
            (5, 4, lambda x, y: 1.0 + x + 2.0 * y),
            (6, 5, lambda x, _y: 0.5 if x < 1.0 else 8.0),
            (4, 6, lambda x, y: 0.25 + x * x + y),
        ):
            with self.subTest(nx=nx, ny=ny):
                problem = HeatProblem(
                    3.0,
                    1.0,
                    nx,
                    ny,
                    BoundaryConditions(left=0, right=0, bottom=0, top=0),
                    conductivity=conductivity,
                )
                unknowns = (problem.ny - 2) * (problem.nx - 2)
                identity = np.eye(unknowns)
                matrix = np.column_stack(
                    [
                        apply_interior_operator(
                            problem,
                            identity[:, index].reshape(problem.ny - 2, problem.nx - 2),
                        ).ravel()
                        for index in range(unknowns)
                    ]
                )

                np.testing.assert_allclose(matrix, matrix.T, atol=1e-14)
                self.assertGreater(np.min(np.linalg.eigvalsh(matrix)), 0.0)
                self.assertNotEqual(problem.hx, problem.hy)

    def test_harmonic_mean_remains_finite_for_large_conductivities(self) -> None:
        problem = HeatProblem(
            3,
            3,
            3,
            3,
            BoundaryConditions(left=0, right=0, bottom=0, top=0),
            conductivity=lambda x, _y: 1e308 if x < 1.0 else 5e307,
        )

        self.assertTrue(
            np.all(np.isfinite(apply_interior_operator(problem, np.ones((1, 1)))))
        )

    def test_one_sweep_distinguishes_jacobi_and_gauss_seidel(self) -> None:
        problem = HeatProblem(
            3,
            1,
            4,
            3,
            BoundaryConditions(left=10, right=0, bottom=0, top=0),
        )
        initial = np.array(apply_boundary_conditions(problem), copy=True)
        criteria = StoppingCriteria(tolerance=1e-30, max_iterations=1)
        jacobi = solve_jacobi(problem, criteria, initial)
        seidel = solve_gauss_seidel(problem, criteria, initial)
        np.testing.assert_allclose(jacobi.field[1, 1:-1], [1.0, 0.0])
        np.testing.assert_allclose(seidel.field[1, 1:-1], [1.0, 0.1])

    def test_relax_in_place_matches_one_row_major_gs_and_sor_sweep(self) -> None:
        problem = HeatProblem(
            3,
            1,
            4,
            3,
            BoundaryConditions(left=10, right=0, bottom=0, top=0),
        )
        system = DiscreteHeatSystem(problem)

        for omega, expected in ((1.0, [1.0, 0.1]), (1.5, [1.5, 0.225])):
            with self.subTest(omega=omega):
                field = system.prepare_field(np.zeros((3, 4)))
                boundary = field.copy()

                self.assertTrue(system.relax_in_place(field, omega))

                np.testing.assert_allclose(field[1, 1:-1], expected)
                np.testing.assert_array_equal(field[[0, -1]], boundary[[0, -1]])
                np.testing.assert_array_equal(field[:, [0, -1]], boundary[:, [0, -1]])

    def test_relax_in_place_rolls_back_a_nonfinite_candidate(self) -> None:
        problem = HeatProblem(
            1,
            1,
            3,
            3,
            BoundaryConditions(-1e308, -1e308, -1e308, -1e308),
        )
        system = DiscreteHeatSystem(problem)
        field = system.prepare_field(np.full((3, 3), 1e308))
        before = field.copy()

        self.assertFalse(system.relax_in_place(field, 1.5))
        np.testing.assert_array_equal(field, before)

        result = solve_sor(problem, 1.5, self.criteria, before)
        self.assertEqual(result.status, SolverStatus.NONFINITE)
        self.assertEqual(result.iterations, 0)
        np.testing.assert_array_equal(result.field, before)

    def test_heterogeneous_stationary_methods_agree(self) -> None:
        problem = HeatProblem(
            2.0,
            1.0,
            7,
            6,
            BoundaryConditions(left=10, right=90, bottom=25, top=60),
            conductivity=lambda x, y: 0.5 + x * x + 2.0 * y,
        )
        criteria = StoppingCriteria(1e-7, 2_000)

        jacobi = solve_jacobi(problem, criteria)
        seidel = solve_gauss_seidel(problem, criteria)
        sor = solve_sor(problem, 1.4, criteria)

        self.assertTrue(
            all(
                result.status is SolverStatus.CONVERGED
                for result in (jacobi, seidel, sor)
            )
        )
        np.testing.assert_allclose(jacobi.field, seidel.field, atol=2e-7, rtol=0)
        np.testing.assert_allclose(jacobi.field, sor.field, atol=2e-7, rtol=0)

    def test_each_solver_samples_boundaries_once(self) -> None:
        for solve in (
            solve_jacobi,
            solve_gauss_seidel,
            lambda problem, criteria: solve_sor(problem, 1.4, criteria),
            solve_cg,
            solve_bicgstab,
            solve_pcg,
        ):
            with self.subTest(solve=solve):
                boundary_samples = []
                conductivity_samples = []

                def boundary(coordinate: float) -> float:
                    boundary_samples.append(coordinate)
                    return 10.0 + coordinate

                def conductivity(x: float, y: float) -> float:
                    conductivity_samples.append((x, y))
                    return 1.0 + x + y

                problem = HeatProblem(
                    2.0,
                    1.0,
                    6,
                    4,
                    BoundaryConditions(boundary, boundary, boundary, boundary),
                    conductivity,
                )
                conductivity_count = len(conductivity_samples)

                solve(problem, StoppingCriteria(1e-30, 2))

                self.assertEqual(len(boundary_samples), 2 * problem.ny + 2 * problem.nx)
                self.assertEqual(len(conductivity_samples), conductivity_count)

    def test_cg_and_pcg_agree_for_heterogeneous_conductivity(self) -> None:
        problem = HeatProblem(
            2.0,
            1.0,
            9,
            6,
            BoundaryConditions(left=10, right=90, bottom=25, top=60),
            conductivity=lambda x, y: 0.25 + (x + 0.1) ** 2 + 4.0 * y,
        )
        criteria = StoppingCriteria(1e-10, 10_000, StoppingRule.RELATIVE_L2)
        boundary = apply_boundary_conditions(problem)

        cg = solve_cg(problem, criteria)
        pcg = solve_pcg(problem, criteria)

        self.assertEqual(cg.status, SolverStatus.CONVERGED)
        self.assertEqual(pcg.status, SolverStatus.CONVERGED)
        self.assertEqual(pcg.method, "pcg")
        self.assertFalse(pcg.field.flags.writeable)
        np.testing.assert_array_equal(pcg.field[[0, -1]], boundary[[0, -1]])
        np.testing.assert_array_equal(pcg.field[:, [0, -1]], boundary[:, [0, -1]])
        np.testing.assert_allclose(cg.field, pcg.field, atol=1e-8, rtol=0)
        self.assertAlmostEqual(
            pcg.final_residual,
            residual_max(problem, pcg.field),
        )
        self.assertNotEqual(
            np.ptp(
                DiscreteHeatSystem(problem).jacobi_precondition(
                    np.ones((problem.ny - 2, problem.nx - 2))
                )
            ),
            0.0,
        )

    def test_all_solvers_preserve_boundaries_and_report_true_final_residual(self) -> None:
        problem = HeatProblem(
            2.0,
            1.0,
            7,
            5,
            BoundaryConditions(left=10, right=90, bottom=25, top=60),
            conductivity=lambda x, y: 0.5 + x * x + 2.0 * y,
        )
        boundary = apply_boundary_conditions(problem)
        initial = np.arange(problem.nx * problem.ny, dtype=float).reshape(
            problem.ny, problem.nx
        )
        criteria = StoppingCriteria(1e-30, 1)
        results = (
            solve_jacobi(problem, criteria, initial),
            solve_gauss_seidel(problem, criteria, initial),
            solve_sor(problem, 1.4, criteria, initial),
            solve_cg(problem, criteria, initial),
            solve_bicgstab(problem, criteria, initial),
            solve_pcg(problem, criteria, initial),
        )

        self.assertNotEqual(problem.hx, problem.hy)
        for result in results:
            np.testing.assert_array_equal(result.field[[0, -1]], boundary[[0, -1]])
            np.testing.assert_array_equal(result.field[:, [0, -1]], boundary[:, [0, -1]])
            self.assertEqual(
                result.history[-1].residual,
                residual_max(problem, result.field),
            )

    def test_pcg_matches_cg_iterations_for_constant_conductivity(self) -> None:
        problem = HeatProblem(
            2.0,
            1.0,
            9,
            6,
            BoundaryConditions(left=10, right=90, bottom=25, top=60),
        )
        criteria = StoppingCriteria(1e-10, 10_000, StoppingRule.RELATIVE_L2)

        cg = solve_cg(problem, criteria)
        pcg = solve_pcg(problem, criteria)

        self.assertEqual(pcg.status, cg.status)
        self.assertEqual(pcg.iterations, cg.iterations)
        np.testing.assert_allclose(pcg.field, cg.field, atol=2e-12, rtol=0)
        np.testing.assert_allclose(
            [point.residual for point in pcg.history],
            [point.residual for point in cg.history],
            rtol=2e-12,
            atol=2e-12,
        )

    def test_pcg_exact_initial_zero_budget_and_numerical_failure(self) -> None:
        exact_problem = HeatProblem(
            1, 2, 6, 8, BoundaryConditions(left=42, right=42, bottom=42, top=42)
        )
        exact = solve_pcg(exact_problem, self.criteria)
        self.assertEqual(exact.status, SolverStatus.CONVERGED)
        self.assertEqual(exact.iterations, 0)
        self.assertEqual(exact.history[0].relative_residual_l2, 0.0)

        zero_budget = solve_pcg(
            self.problem,
            StoppingCriteria(1e-8, 0),
        )
        self.assertEqual(zero_budget.status, SolverStatus.MAX_ITER)
        self.assertEqual(zero_budget.iterations, 0)
        self.assertEqual(len(zero_budget.history), 1)

        initial = np.full((3, 3), 1e308)
        nonfinite_problem = HeatProblem(
            1,
            1,
            3,
            3,
            BoundaryConditions(-1e308, -1e308, -1e308, -1e308),
        )
        initial[[0, -1], :] = -1e308
        initial[:, [0, -1]] = -1e308
        nonfinite = solve_pcg(nonfinite_problem, self.criteria, initial)
        self.assertEqual(nonfinite.status, SolverStatus.NONFINITE)
        self.assertFalse(any(np.isnan(point.residual) for point in nonfinite.history))

        breakdown = solve_pcg(
            self.problem,
            StoppingCriteria(tolerance=1e-30, max_iterations=1_000),
        )
        self.assertEqual(breakdown.status, SolverStatus.BREAKDOWN)
        self.assertTrue(all(np.isfinite(point.residual) for point in breakdown.history))

    def test_all_solvers_reject_finite_max_with_nonfinite_initial_l2(self) -> None:
        problem = HeatProblem(
            1,
            1,
            5,
            5,
            BoundaryConditions(left=0, right=0, bottom=0, top=0),
        )
        initial = np.zeros((problem.ny, problem.nx))
        initial[1:-1, 1:-1] = 3e306
        system = DiscreteHeatSystem(problem)
        self.assertTrue(np.isfinite(system.residual_max(initial)))
        self.assertEqual(system.residual_l2(initial), float("inf"))
        criteria = StoppingCriteria(2.0, 2, StoppingRule.RELATIVE_L2)

        results = (
            solve_jacobi(problem, criteria, initial),
            solve_gauss_seidel(problem, criteria, initial),
            solve_sor(problem, 1.2, criteria, initial),
            solve_cg(problem, criteria, initial),
            solve_bicgstab(problem, criteria, initial),
            solve_pcg(problem, criteria, initial),
        )

        self.assertTrue(
            all(result.status is SolverStatus.NONFINITE for result in results)
        )
        self.assertTrue(all(result.iterations == 0 for result in results))
        self.assertTrue(
            all(
                result.history[0].relative_residual_l2 == float("inf")
                for result in results
            )
        )

    def test_pcg_accepts_positive_rho_for_high_contrast_conductivity(self) -> None:
        problem = HeatProblem(
            1,
            1,
            5,
            5,
            BoundaryConditions(left=0, right=0, bottom=0, top=0),
            conductivity=lambda x, _y: 1.0 if x < 0.5 else 1e40,
        )
        system = DiscreteHeatSystem(problem)
        unknowns = (problem.ny - 2) * (problem.nx - 2)
        identity = np.eye(unknowns)
        matrix = np.column_stack(
            [
                system.apply(direction.reshape(system.interior_shape)).ravel()
                for direction in identity
            ]
        )
        inverse_diagonal = system.jacobi_precondition(
            np.ones(system.interior_shape)
        )
        target_residual = np.sqrt(1.0 / inverse_diagonal).ravel()
        initial = np.zeros((problem.ny, problem.nx))
        initial[1:-1, 1:-1] = np.linalg.solve(
            matrix,
            -target_residual,
        ).reshape(system.interior_shape)

        result = solve_pcg(
            problem,
            StoppingCriteria(1e-8, 0, StoppingRule.RELATIVE_L2),
            initial,
        )

        self.assertEqual(result.status, SolverStatus.MAX_ITER)
        self.assertEqual(result.iterations, 0)

    def test_exact_initial_field_stops_at_iteration_zero(self) -> None:
        problem = HeatProblem(
            1,
            2,
            6,
            8,
            BoundaryConditions(left=42, right=42, bottom=42, top=42),
        )
        result = solve_jacobi(problem, self.criteria)
        self.assertEqual(result.status, SolverStatus.CONVERGED)
        self.assertEqual(result.iterations, 0)
        self.assertEqual(len(result.history), 1)
        self.assertEqual(result.history[0].iteration, 0)
        self.assertIsNone(result.history[0].delta)
        self.assertIsNone(result.history[0].relative_delta)
        self.assertEqual(result.final_residual, residual_max(problem, result.field))

        zero_budget = StoppingCriteria(tolerance=1e-8, max_iterations=0)
        converged = solve_jacobi(problem, zero_budget)
        self.assertEqual(converged.status, SolverStatus.CONVERGED)
        unconverged = solve_jacobi(self.problem, zero_budget)
        self.assertEqual(unconverged.status, SolverStatus.MAX_ITER)
        self.assertEqual(unconverged.iterations, 0)
        self.assertEqual(len(unconverged.history), 1)
        self.assertIsNone(unconverged.history[0].delta)

    def test_solvers_converge_preserve_boundaries_and_maximum_principle(self) -> None:
        boundary = apply_boundary_conditions(self.problem)
        results = (
            solve_jacobi(self.problem, self.criteria),
            solve_gauss_seidel(self.problem, self.criteria),
            solve_sor(self.problem, 1.5, self.criteria),
        )
        for result in results:
            self.assertEqual(result.status, SolverStatus.CONVERGED)
            self.assertFalse(hasattr(result, "elapsed_seconds"))
            self.assertLess(result.final_residual, self.criteria.tolerance)
            self.assertFalse(result.field.flags.writeable)
            np.testing.assert_array_equal(result.field[[0, -1]], boundary[[0, -1]])
            np.testing.assert_array_equal(result.field[:, [0, -1]], boundary[:, [0, -1]])
            self.assertTrue(all(not hasattr(point, "field") for point in result.history))
            self.assertEqual(result.final_residual, residual_max(self.problem, result.field))
            self.assertGreaterEqual(result.field.min(), boundary.min())
            self.assertLessEqual(result.field.max(), boundary.max())

    def test_cg_converges_on_rectangular_grid_and_agrees_with_sor(self) -> None:
        boundary = apply_boundary_conditions(self.problem)
        initial = np.full((self.problem.ny, self.problem.nx), 37.0)
        cg = solve_cg(self.problem, self.criteria, initial)
        sor = solve_sor(self.problem, 1.5, self.criteria)

        self.assertEqual(cg.status, SolverStatus.CONVERGED)
        self.assertLess(cg.final_residual, self.criteria.tolerance)
        self.assertFalse(cg.field.flags.writeable)
        np.testing.assert_array_equal(cg.field[[0, -1]], boundary[[0, -1]])
        np.testing.assert_array_equal(cg.field[:, [0, -1]], boundary[:, [0, -1]])
        self.assertGreaterEqual(cg.field.min(), boundary.min())
        self.assertLessEqual(cg.field.max(), boundary.max())
        np.testing.assert_allclose(cg.field, sor.field, atol=1e-8, rtol=0)
        self.assertEqual(cg.history[0].iteration, 0)
        self.assertTrue(
            all(
                isinstance(point.residual, float)
                and (point.delta is None or isinstance(point.delta, float))
                and (
                    point.relative_delta is None
                    or isinstance(point.relative_delta, float)
                )
                for point in cg.history
            )
        )

    def test_cg_exact_initial_field_stops_at_iteration_zero(self) -> None:
        problem = HeatProblem(
            1,
            2,
            6,
            8,
            BoundaryConditions(left=42, right=42, bottom=42, top=42),
        )
        exact = np.full((problem.ny, problem.nx), 42.0)

        result = solve_cg(problem, self.criteria, exact)

        self.assertEqual(result.status, SolverStatus.CONVERGED)
        self.assertEqual(result.iterations, 0)
        self.assertEqual(len(result.history), 1)
        self.assertIsNone(result.history[0].delta)
        self.assertIsNone(result.history[0].relative_delta)

    def test_bicgstab_converges_agrees_with_sor_and_preserves_boundaries(self) -> None:
        boundary = apply_boundary_conditions(self.problem)
        initial = np.full((self.problem.ny, self.problem.nx), 37.0)

        result = solve_bicgstab(self.problem, self.criteria, initial)
        sor = solve_sor(self.problem, 1.5, self.criteria)

        self.assertEqual(result.method, "bicgstab")
        self.assertEqual(result.status, SolverStatus.CONVERGED)
        self.assertLess(result.final_residual, self.criteria.tolerance)
        self.assertFalse(result.field.flags.writeable)
        np.testing.assert_array_equal(result.field[[0, -1]], boundary[[0, -1]])
        np.testing.assert_array_equal(result.field[:, [0, -1]], boundary[:, [0, -1]])
        np.testing.assert_allclose(result.field, sor.field, atol=1e-8, rtol=0)
        self.assertEqual(result.history[0].iteration, 0)
        self.assertEqual(result.history[0].relative_residual_l2, 1.0)

    def test_bicgstab_exact_initial_and_numerical_failure_are_reported(self) -> None:
        exact_problem = HeatProblem(
            1, 1, 5, 5, BoundaryConditions(left=12, right=12, bottom=12, top=12)
        )
        exact = solve_bicgstab(exact_problem, self.criteria)
        self.assertEqual(exact.status, SolverStatus.CONVERGED)
        self.assertEqual(exact.iterations, 0)
        self.assertEqual(exact.history[0].relative_residual_l2, 0.0)

        failed = solve_bicgstab(
            self.problem, StoppingCriteria(tolerance=1e-30, max_iterations=1_000)
        )
        self.assertEqual(failed.status, SolverStatus.BREAKDOWN)
        self.assertFalse(
            any(
                np.isnan(value)
                for point in failed.history
                for value in (point.residual, point.relative_residual_l2)
            )
        )

    def test_cg_reports_breakdown_without_nan_diagnostics(self) -> None:
        result = solve_cg(
            self.problem, StoppingCriteria(tolerance=1e-30, max_iterations=1_000)
        )

        self.assertEqual(result.status, SolverStatus.BREAKDOWN)
        diagnostics = (
            value
            for point in result.history
            for value in (point.residual, point.delta, point.relative_delta)
            if value is not None
        )
        self.assertTrue(all(np.isfinite(value) for value in diagnostics))

    def test_sor_at_one_matches_gauss_seidel_and_nonfinite_is_status(self) -> None:
        gs = solve_gauss_seidel(self.problem, self.criteria)
        sor = solve_sor(self.problem, 1.0, self.criteria)
        np.testing.assert_array_equal(gs.field, sor.field)
        self.assertEqual(gs.history, sor.history)
        for omega in (0, 2, np.nan):
            with self.assertRaises(ValueError):
                solve_sor(self.problem, omega)

        initial = np.full((3, 3), 1e308)
        problem = HeatProblem(1, 1, 3, 3, BoundaryConditions(-1e308, -1e308, -1e308, -1e308))
        initial[[0, -1], :] = -1e308
        initial[:, [0, -1]] = -1e308
        result = solve_jacobi(problem, self.criteria, initial)
        self.assertEqual(result.status, SolverStatus.NONFINITE)
        self.assertEqual(result.final_residual, residual_max(problem, result.field))
        cg = solve_cg(problem, self.criteria, initial)
        self.assertEqual(cg.status, SolverStatus.NONFINITE)
        self.assertFalse(any(np.isnan(point.residual) for point in cg.history))
        bicgstab = solve_bicgstab(problem, self.criteria, initial)
        self.assertEqual(bicgstab.status, SolverStatus.NONFINITE)
        self.assertFalse(any(np.isnan(point.residual) for point in bicgstab.history))

    def test_comparison_rejects_incomplete_runs_and_scan_marks_them(self) -> None:
        comparison = compare_methods(self.problem, self.criteria, omega=1.5)
        self.assertEqual(
            [run.result.method for run in comparison.runs],
            ["jacobi", "gauss_seidel", "sor", "cg", "bicgstab"],
        )
        self.assertEqual(len(comparison.pairwise_differences), 10)
        self.assertLess(
            max(item.max_difference for item in comparison.pairwise_differences),
            1e-6,
        )
        with self.assertRaises(RuntimeError):
            compare_methods(self.problem, StoppingCriteria(1e-30, 1), omega=1.5)

        scan = scan_sor(
            self.problem,
            (0.01, 1.5),
            StoppingCriteria(tolerance=1e-6, max_iterations=200),
        )
        self.assertEqual(scan.points[0].status, SolverStatus.MAX_ITER)
        self.assertEqual(scan.points[1].status, SolverStatus.CONVERGED)
        self.assertEqual(scan.best_omega, 1.5)
        failed_scan = scan_sor(
            self.problem,
            (0.5, 1.5),
            StoppingCriteria(tolerance=1e-30, max_iterations=1),
        )
        self.assertIsNone(failed_scan.best_omega)
        with self.assertRaises(ValueError):
            scan_sor(self.problem, (1.0, 1.0), self.criteria)

    def test_solver_scaling_covers_five_methods_on_four_nested_grids(self) -> None:
        study = run_solver_scaling()

        self.assertEqual(len(study.points), 20)
        self.assertEqual(study.sor_omega, 1.7)
        self.assertEqual(study.criteria.rule, StoppingRule.RELATIVE_L2)
        self.assertEqual(study.criteria.tolerance, 1e-8)
        self.assertEqual(
            {point.method for point in study.points},
            {"jacobi", "gauss_seidel", "sor", "cg", "bicgstab"},
        )
        self.assertTrue(
            all(point.status is SolverStatus.CONVERGED for point in study.points)
        )
        grids = tuple(dict.fromkeys(point.grid for point in study.points))
        unknowns = tuple(dict.fromkeys(point.unknowns for point in study.points))
        self.assertEqual(grids, ((5, 5), (9, 9), (17, 17), (33, 33)))
        self.assertEqual(unknowns, (9, 49, 225, 961))
        self.assertTrue(all(a < b for a, b in zip(unknowns, unknowns[1:])))

    def test_cg_pcg_study_validates_inputs_and_shares_the_initial_field(self) -> None:
        criteria = StoppingCriteria(1e-8, 500, StoppingRule.RELATIVE_L2)
        study = run_cg_pcg_study(grids=((7, 5),), gammas=(1, 10), criteria=criteria)

        self.assertEqual(study.scenario, "two_material_vertical_interface")
        self.assertEqual(study.grids, ((7, 5),))
        self.assertEqual(study.gammas, (1.0, 10.0))
        self.assertEqual(study.criteria, criteria)
        self.assertIn("assembly", study.timing_policy)
        for case in study.cases:
            self.assertFalse(case.initial.flags.writeable)
            self.assertEqual(case.cg.result.history[0].iteration, 0)
            self.assertEqual(
                case.cg.result.history[0].residual,
                case.pcg.result.history[0].residual,
            )
            self.assertEqual(case.cg.result.status, SolverStatus.CONVERGED)
            self.assertEqual(case.pcg.result.status, SolverStatus.CONVERGED)
            self.assertIsNotNone(case.max_field_difference)
            self.assertAlmostEqual(case.effective_interface_x, 5.0 / 6.0)
            self.assertLessEqual(
                abs(case.effective_interface_x - study.interface_x),
                case.problem.hx / 2.0 + np.finfo(float).eps,
            )

        for grids, gammas in (
            ((), (1,)),
            (((5, 5),), ()),
            (((5, 5), (5, 5)), (1,)),
            (((2, 5),), (1,)),
            (((5, 5),), (1, 1)),
            (((5, 5),), (0,)),
            (((5, 5),), (float("nan"),)),
        ):
            with self.subTest(grids=grids, gammas=gammas), self.assertRaises(ValueError):
                run_cg_pcg_study(grids=grids, gammas=gammas)

    def test_cg_pcg_study_gamma_one_and_small_grid_condition_estimates(self) -> None:
        study = run_cg_pcg_study(grids=((6, 5),), gammas=(1,))
        case = study.cases[0]

        self.assertEqual(case.cg.result.iterations, case.pcg.result.iterations)
        np.testing.assert_allclose(case.cg.result.field, case.pcg.result.field, atol=1e-10)
        self.assertIsNotNone(case.condition_number)
        self.assertIsNotNone(case.preconditioned_condition_number)
        self.assertGreaterEqual(case.condition_number, 1.0)
        self.assertGreaterEqual(case.preconditioned_condition_number, 1.0)

        side = CG_PCG_CONDITION_MAX_UNKNOWNS + 3
        large = run_cg_pcg_study(grids=((side, 3),), gammas=(1,))
        self.assertIsNone(large.cases[0].condition_number)
        self.assertIsNone(large.cases[0].preconditioned_condition_number)

    def test_cg_pcg_extreme_contrast_keeps_runs_when_spectrum_is_unresolved(self) -> None:
        study = run_cg_pcg_study(
            grids=((5, 5),),
            gammas=(1e40,),
            criteria=StoppingCriteria(1e-8, 0, StoppingRule.RELATIVE_L2),
        )

        case = study.cases[0]
        self.assertEqual(case.gamma, 1e40)
        self.assertEqual(case.cg.result.status, SolverStatus.MAX_ITER)
        self.assertEqual(case.pcg.result.status, SolverStatus.MAX_ITER)
        self.assertEqual(
            (case.condition_number, case.preconditioned_condition_number),
            (None, None),
        )

    def test_cg_pcg_study_retains_failed_status_without_field_comparison(self) -> None:
        study = run_cg_pcg_study(
            grids=((7, 5),),
            gammas=(10,),
            criteria=StoppingCriteria(1e-30, 0, StoppingRule.RELATIVE_L2),
        )
        case = study.cases[0]
        self.assertEqual(case.cg.result.status, SolverStatus.MAX_ITER)
        self.assertEqual(case.pcg.result.status, SolverStatus.MAX_ITER)
        self.assertIsNone(case.max_field_difference)

    def test_cli_grid_parser_uses_nx_by_ny_notation(self) -> None:
        self.assertEqual(_parse_grid("17x9"), (17, 9))
        self.assertEqual(_parse_grid("17X9"), (17, 9))
        for value in ("17", "2x9", "9x2", "axb"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _parse_grid(value)

    def test_rectangular_harmonic_solution_has_correct_orientation(self) -> None:
        exact = lambda x, y: np.exp(x) * np.cos(y)
        problem = HeatProblem(
            1,
            0.5,
            9,
            7,
            BoundaryConditions(
                left=lambda y: exact(0, y),
                right=lambda y: exact(1, y),
                bottom=lambda x: exact(x, 0),
                top=lambda x: exact(x, 0.5),
            ),
        )
        result = solve_sor(problem, 1.6, StoppingCriteria(1e-11, 100_000))
        expected = np.array([[exact(x, y) for x in problem.x] for y in problem.y])
        self.assertEqual(result.field.shape, (problem.ny, problem.nx))
        self.assertLess(np.max(np.abs(result.field - expected)), 2e-3)
        self.assertGreater(result.field[3, -1], result.field[3, 0])

    def test_nested_convergence_decreases_and_order_is_independent(self) -> None:
        coarse = np.zeros((5, 4))
        fine = np.arange(9 * 7, dtype=float).reshape(9, 7)
        np.testing.assert_array_equal(restrict_to_coarse(fine, coarse.shape), fine[::2, ::2])
        with self.assertRaises(ValueError):
            restrict_to_coarse(np.zeros((8, 7)), coarse.shape)
        with self.assertRaises(TypeError):
            run_grid_convergence(self.problem, self.criteria, levels=True)

        zero_problem = HeatProblem(
            1, 1, 3, 3, BoundaryConditions(left=0, right=0, bottom=0, top=0)
        )
        zero_study = run_grid_convergence(
            zero_problem,
            self.criteria,
            levels=2,
            exact_solution=lambda _x, _y: 0.0,
        )
        self.assertIsNone(zero_study.points[0].observed_order)
        self.assertIsNone(zero_study.points[0].exact_order)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            run_grid_convergence(
                zero_problem,
                self.criteria,
                levels=2,
                exact_solution=lambda _x, _y: float("inf"),
            )
        extreme_problem = HeatProblem(
            1,
            1,
            3,
            3,
            BoundaryConditions(1e308, 1e308, 1e308, 1e308),
        )
        with self.assertRaisesRegex(ValueError, "exact error"):
            run_grid_convergence(
                extreme_problem,
                self.criteria,
                levels=2,
                exact_solution=lambda _x, _y: -1e308,
            )

        verification = run_smooth_harmonic_verification()
        self.assertEqual(verification.method, "cg")
        self.assertEqual(len(verification.points), 5)
        exact_errors = [point.exact_error for point in verification.points]
        self.assertTrue(all(error is not None for error in exact_errors))
        self.assertTrue(all(a > b for a, b in zip(exact_errors, exact_errors[1:])))
        errors = [point.grid_difference for point in verification.points[:-1]]
        self.assertTrue(all(a > b for a, b in zip(errors, errors[1:])))
        independent_order = log2(errors[-2] / errors[-1])
        self.assertAlmostEqual(verification.points[-3].observed_order, independent_order)
        self.assertGreater(independent_order, 1.8)
        self.assertLess(independent_order, 2.2)
        exact_orders = [point.exact_order for point in verification.points if point.exact_order is not None]
        self.assertGreater(exact_orders[-1], 1.8)
        self.assertLess(exact_orders[-1], 2.2)

        tightened = run_smooth_harmonic_verification(
            levels=4, criteria=StoppingCriteria(1e-10, 100_000)
        )
        self.assertAlmostEqual(
            verification.points[3].exact_error,
            tightened.points[-1].exact_error,
            delta=1e-10,
        )

    def test_grid_convergence_can_retain_immutable_field_snapshots(self) -> None:
        study = run_grid_convergence(
            self.problem,
            StoppingCriteria(1e-9, 100_000),
            levels=3,
            retain_fields=True,
        )

        self.assertEqual(
            tuple((snapshot.problem.ny, snapshot.problem.nx) for snapshot in study.snapshots),
            ((7, 9), (13, 17), (25, 33)),
        )
        for snapshot in study.snapshots:
            self.assertEqual(
                snapshot.field.shape,
                (snapshot.problem.ny, snapshot.problem.nx),
            )
            self.assertFalse(snapshot.field.flags.writeable)

        scalar_only = run_grid_convergence(
            self.problem,
            StoppingCriteria(1e-9, 100_000),
            levels=2,
        )
        self.assertEqual(scalar_only.snapshots, ())

    def test_grid_convergence_retains_base_conductivity(self) -> None:
        conductivity = lambda x, y: 1.0 + x + 2.0 * y
        problem = HeatProblem(
            2.0,
            1.0,
            4,
            3,
            BoundaryConditions(left=7, right=7, bottom=7, top=7),
            conductivity,
        )

        study = run_grid_convergence(
            problem,
            StoppingCriteria(1e-10, 100),
            levels=3,
            retain_fields=True,
        )

        self.assertTrue(
            all(snapshot.problem.conductivity is conductivity for snapshot in study.snapshots)
        )
        for snapshot in study.snapshots:
            expected = np.array(
                [
                    [conductivity(float(x), float(y)) for x in snapshot.problem.x]
                    for y in snapshot.problem.y
                ]
            )
            np.testing.assert_array_equal(
                snapshot.problem.conductivity_values,
                expected,
            )

    def test_serialization_and_plots_cover_both_convergence_studies(self) -> None:
        comparison = compare_methods(self.problem, self.criteria, omega=1.5)
        scan = scan_sor(
            self.problem,
            (0.01, 1.5),
            StoppingCriteria(tolerance=1e-6, max_iterations=200),
        )
        ordinary = run_grid_convergence(
            self.problem,
            StoppingCriteria(1e-9, 100_000),
            levels=3,
            omega=1.7,
            retain_fields=True,
        )
        verification = run_smooth_harmonic_verification(levels=3)
        scaling = run_solver_scaling(
            levels=2,
            criteria=StoppingCriteria(
                tolerance=1e-8,
                max_iterations=100_000,
                rule=StoppingRule.RELATIVE_L2,
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            paths = (
                *write_experiment(
                    comparison, scan, directory, ordinary, verification, scaling
                ),
                *save_experiment_plots(
                    comparison, scan, directory, ordinary, verification, scaling
                ),
            )
            self.assertTrue(all(Path(path).is_file() for path in paths))
            names = {path.name for path in paths}
            self.assertIn("heat_grid_convergence.csv", names)
            self.assertIn("heat_smooth_verification.csv", names)
            self.assertIn("heat_delta_all.png", names)
            self.assertIn("heat_relative_delta_all.png", names)
            self.assertIn("heat_residual_cg.png", names)
            self.assertIn("heat_residual_bicgstab.png", names)
            self.assertIn("heat_smooth_exact_error.png", names)
            self.assertIn("heat_smooth_exact_order.png", names)
            self.assertIn("heat_iterations_vs_unknowns.png", names)
            self.assertIn("heat_runtime_vs_unknowns.png", names)
            self.assertIn("heat_solver_scaling.csv", names)
            expected_grid_images = {
                "heat_field_level00_nx9_ny7.png",
                "heat_contours_level00_nx9_ny7.png",
                "heat_field_level01_nx17_ny13.png",
                "heat_contours_level01_nx17_ny13.png",
                "heat_field_level02_nx33_ny25.png",
                "heat_contours_level02_nx33_ny25.png",
            }
            self.assertTrue(expected_grid_images <= names)
            self.assertTrue(
                all(
                    (Path(directory) / "grid_fields" / "ordinary" / name).is_file()
                    for name in expected_grid_images
                )
            )
            with (Path(directory) / "heat_methods.csv").open() as stream:
                method_rows = tuple(csv.DictReader(stream))
            self.assertEqual(
                {row["method"] for row in method_rows},
                {"jacobi", "gauss_seidel", "sor", "cg", "bicgstab"},
            )
            with (Path(directory) / "heat_history.csv").open() as stream:
                history_rows = tuple(csv.DictReader(stream))
            self.assertIn("cg", {row["method"] for row in history_rows})
            self.assertIn("relative_residual_l2", history_rows[0])
            with (Path(directory) / "heat_solver_scaling.csv").open() as stream:
                scaling_rows = tuple(csv.DictReader(stream))
            self.assertEqual(len(scaling_rows), 10)
            self.assertIn("final_relative_residual_l2", scaling_rows[0])
            self.assertIn("final_absolute_max_residual", scaling_rows[0])
            self.assertEqual(
                {row["stopping_rule"] for row in scaling_rows},
                {StoppingRule.RELATIVE_L2.value},
            )
            with (Path(directory) / "heat_sor_scan.csv").open() as stream:
                self.assertIn("status", next(csv.reader(stream)))
            summary = json.loads((Path(directory) / "heat_summary.json").read_text())
            self.assertIn("cg", {item["method"] for item in summary["methods"]})
            self.assertEqual(summary["stopping_criteria"]["rule"], StoppingRule.ABSOLUTE_MAX.value)
            self.assertEqual(len(summary["pairwise_differences"]), 10)
            self.assertIn("ordinary_grid_convergence", summary)
            self.assertIn("smooth_exact_verification", summary)
            self.assertEqual(summary["smooth_exact_verification"]["method"], "cg")
            self.assertEqual(
                summary["solver_scaling"]["stopping_criteria"]["rule"],
                StoppingRule.RELATIVE_L2.value,
            )
            self.assertEqual(len(summary["solver_scaling"]["points"]), 10)
            with np.load(Path(directory) / "heat_fields.npz") as fields:
                self.assertIn("cg", fields.files)
                self.assertIn("bicgstab", fields.files)

            scalar_only = run_grid_convergence(
                self.problem,
                StoppingCriteria(1e-9, 100_000),
                levels=2,
            )
            save_experiment_plots(
                comparison,
                scan,
                directory,
                scalar_only,
                verification,
                scaling,
            )
            series_directory = Path(directory) / "grid_fields" / "ordinary"
            self.assertEqual(tuple(series_directory.glob("heat_*_level*.png")), ())

    def test_cg_pcg_study_adds_dedicated_outputs_without_changing_legacy_files(self) -> None:
        comparison = compare_methods(self.problem, self.criteria, omega=1.5)
        scan = scan_sor(self.problem, (1.5,), self.criteria)
        study = run_cg_pcg_study(grids=((7, 5),), gammas=(1, 10))
        with tempfile.TemporaryDirectory() as directory:
            paths = (
                *write_experiment(comparison, scan, directory, cg_pcg_study=study),
                *save_experiment_plots(
                    comparison, scan, directory, cg_pcg_study=study
                ),
            )
            names = {path.name for path in paths}
            expected = {
                "heat_cg_pcg_metrics.csv",
                "heat_cg_pcg_histories.csv",
                "heat_cg_pcg_fields.npz",
                "heat_cg_pcg_residuals_nx7_ny5.png",
                "heat_cg_pcg_iterations.png",
                "heat_cg_pcg_runtime.png",
                "heat_cg_pcg_maps_nx7_ny5.png",
            }
            self.assertTrue(expected <= names)
            self.assertTrue(all(Path(path).is_file() for path in paths))
            with (Path(directory) / "heat_cg_pcg_metrics.csv").open() as stream:
                rows = tuple(csv.DictReader(stream))
            self.assertEqual({row["method"] for row in rows}, {"cg", "pcg"})
            self.assertEqual({float(row["nominal_interface_x"]) for row in rows}, {1.0})
            for row in rows:
                self.assertAlmostEqual(
                    float(row["effective_transition_face_x"]), 5.0 / 6.0
                )
            with (Path(directory) / "heat_cg_pcg_histories.csv").open() as stream:
                histories = tuple(csv.DictReader(stream))
            self.assertIn("true_relative_residual_l2", histories[0])
            summary = json.loads((Path(directory) / "heat_summary.json").read_text())
            self.assertIn("cg_pcg_study", summary)
            self.assertEqual(
                summary["cg_pcg_study"]["scenario"],
                "two_material_vertical_interface",
            )
            self.assertEqual(summary["cg_pcg_study"]["interface"]["nominal_x"], 1.0)
            effective_faces = summary["cg_pcg_study"]["interface"][
                "effective_faces_by_grid"
            ]
            self.assertEqual(
                [{"nx": item["nx"], "ny": item["ny"]} for item in effective_faces],
                [{"nx": 7, "ny": 5}],
            )
            self.assertAlmostEqual(effective_faces[0]["x"], 5.0 / 6.0)
            with np.load(Path(directory) / "heat_cg_pcg_fields.npz") as archive:
                self.assertEqual(float(archive["case0000_gamma"]), 1.0)
                self.assertIn("case0000_conductivity", archive.files)
                self.assertEqual(float(archive["case0001_gamma"]), 10.0)
                self.assertIn("case0001_cg", archive.files)

            with (Path(directory) / "heat_methods.csv").open() as stream:
                self.assertEqual(
                    next(csv.reader(stream)),
                    [
                        "method",
                        "omega",
                        "iterations",
                        "final_residual",
                        "elapsed_seconds",
                        "status",
                    ],
                )

    def test_nonfinite_cg_pcg_study_serializes_strict_json_with_null_diagnostics(self) -> None:
        comparison = compare_methods(self.problem, self.criteria, omega=1.5)
        scan = scan_sor(self.problem, (1.5,), self.criteria)
        study = run_cg_pcg_study(grids=((7, 5),), gammas=(10,))
        case = study.cases[0]

        def nonfinite(run):
            point = replace(
                run.result.history[0],
                residual=float("inf"),
                relative_residual_l2=float("inf"),
            )
            result = replace(
                run.result,
                status=SolverStatus.NONFINITE,
                final_residual=float("inf"),
                history=(point,),
            )
            return replace(run, result=result)

        failed_case = replace(
            case,
            cg=nonfinite(case.cg),
            pcg=nonfinite(case.pcg),
            max_field_difference=None,
            condition_number=float("inf"),
            preconditioned_condition_number=float("inf"),
        )
        failed_study = replace(study, cases=(failed_case,))

        with tempfile.TemporaryDirectory() as directory:
            write_experiment(
                comparison,
                scan,
                directory,
                cg_pcg_study=failed_study,
            )
            summary = json.loads(
                (Path(directory) / "heat_summary.json").read_text()
            )

        runs = summary["cg_pcg_study"]["runs"]
        self.assertEqual({run["status"] for run in runs}, {"nonfinite"})
        for run in runs:
            self.assertIsNone(run["final_absolute_max_residual"])
            self.assertIsNone(run["final_relative_residual_l2"])
            self.assertIsNone(run["condition_number"])
            self.assertIsNone(run["preconditioned_condition_number"])

    def test_cg_pcg_archive_keeps_near_equal_gamma_cases_distinct(self) -> None:
        comparison = compare_methods(self.problem, self.criteria, omega=1.5)
        scan = scan_sor(self.problem, (1.5,), self.criteria)
        near_one = np.nextafter(1.0, 2.0)
        study = run_cg_pcg_study(
            grids=((5, 3),),
            gammas=(1.0, near_one),
        )

        with tempfile.TemporaryDirectory() as directory:
            write_experiment(
                comparison,
                scan,
                directory,
                cg_pcg_study=study,
            )
            with np.load(Path(directory) / "heat_cg_pcg_fields.npz") as archive:
                gamma_keys = sorted(
                    key for key in archive.files if key.endswith("_gamma")
                )
                archived_gammas = tuple(float(archive[key]) for key in gamma_keys)

        self.assertEqual(gamma_keys, ["case0000_gamma", "case0001_gamma"])
        self.assertEqual(archived_gammas, (1.0, near_one))

    def test_single_gamma_study_writes_one_honest_map_artifact(self) -> None:
        comparison = compare_methods(self.problem, self.criteria, omega=1.5)
        scan = scan_sor(self.problem, (1.5,), self.criteria)
        study = run_cg_pcg_study(grids=((7, 5),), gammas=(10,))
        with tempfile.TemporaryDirectory() as directory:
            paths = save_experiment_plots(
                comparison, scan, directory, cg_pcg_study=study
            )

            map_paths = [path for path in paths if "cg_pcg_maps" in path.name]
            self.assertEqual(len(map_paths), 1)
            self.assertTrue(map_paths[0].is_file())


if __name__ == "__main__":
    unittest.main()
