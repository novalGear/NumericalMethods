import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from HeatEquation.discrete_problem import DiscreteHeatSystem
from HeatEquation.experiments import (
    compare_methods,
    run_all_solver_comparison,
    run_multigrid_study,
    scan_sor,
)
from HeatEquation.model import (
    BoundaryConditions,
    HeatProblem,
    SolverStatus,
    StoppingCriteria,
    StoppingRule,
)
from HeatEquation.multigrid import (
    MultigridCycle,
    _prolong_bilinear,
    _restrict_full_weighting,
)
from HeatEquation.plotting import save_experiment_plots
from HeatEquation.serialization import write_experiment
from HeatEquation.solvers import solve_cg, solve_multigrid


class MultigridTransferTests(unittest.TestCase):
    def test_full_weighting_preserves_constant_interior_values(self) -> None:
        fine = np.full((7, 7), 3.5)

        coarse = _restrict_full_weighting(fine)

        np.testing.assert_array_equal(coarse, np.full((3, 3), 3.5))
        self.assertTrue(np.all(fine == 3.5))

    def test_full_weighting_has_expected_impulse_weights(self) -> None:
        center = np.zeros((7, 7))
        center[3, 3] = 1.0
        axial = np.zeros((7, 7))
        axial[3, 2] = 1.0
        diagonal = np.zeros((7, 7))
        diagonal[2, 2] = 1.0

        self.assertEqual(_restrict_full_weighting(center)[1, 1], 4.0 / 16.0)
        self.assertEqual(_restrict_full_weighting(axial)[1, 1], 2.0 / 16.0)
        self.assertEqual(_restrict_full_weighting(diagonal)[1, 1], 1.0 / 16.0)

    def test_bilinear_prolongation_matches_zero_boundary_interpolation(self) -> None:
        coarse = np.arange(1.0, 10.0).reshape(3, 3)
        prolonged = _prolong_bilinear(coarse)
        coarse_full = np.pad(coarse, 1)

        self.assertEqual(prolonged.shape, (7, 7))
        np.testing.assert_array_equal(prolonged[1::2, 1::2], coarse)
        self.assertEqual(prolonged[2, 3], 0.5 * (coarse_full[1, 2] + coarse_full[2, 2]))
        self.assertEqual(
            prolonged[2, 2],
            0.25
            * (
                coarse_full[1, 1]
                + coarse_full[1, 2]
                + coarse_full[2, 1]
                + coarse_full[2, 2]
            ),
        )
        np.testing.assert_array_equal(coarse, np.arange(1.0, 10.0).reshape(3, 3))

    def test_bilinear_prolongation_reproduces_affine_values_between_nodes(self) -> None:
        coarse_y, coarse_x = np.meshgrid(
            np.arange(1.0, 4.0), np.arange(1.0, 4.0), indexing="ij"
        )
        coarse = 2.0 * coarse_x - 3.0 * coarse_y + 7.0

        prolonged = _prolong_bilinear(coarse)
        fine_coordinates = np.arange(2.0, 7.0) / 2.0
        fine_y, fine_x = np.meshgrid(
            fine_coordinates, fine_coordinates, indexing="ij"
        )

        np.testing.assert_allclose(
            prolonged[1:-1, 1:-1],
            2.0 * fine_x - 3.0 * fine_y + 7.0,
        )


class MultigridSolverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.problem = HeatProblem(
            lx=2.0,
            ly=1.0,
            nx=17,
            ny=17,
            boundaries=BoundaryConditions(left=0.0, right=100.0, bottom=20.0, top=60.0),
        )

    def test_one_cycle_reduces_true_residual_and_preserves_boundaries(self) -> None:
        system = DiscreteHeatSystem(self.problem)
        initial = system.prepare_field()
        initial_residual = system.residual_l2(initial)

        result = solve_multigrid(
            self.problem,
            StoppingCriteria(1e-30, 1, StoppingRule.RELATIVE_L2),
            initial,
        )

        self.assertEqual(result.status, SolverStatus.MAX_ITER)
        self.assertEqual(result.iterations, 1)
        self.assertLess(system.residual_l2(result.field), initial_residual)
        np.testing.assert_array_equal(result.field[0], initial[0])
        np.testing.assert_array_equal(result.field[-1], initial[-1])
        np.testing.assert_array_equal(result.field[:, 0], initial[:, 0])
        np.testing.assert_array_equal(result.field[:, -1], initial[:, -1])

    def test_v_cycle_runs_on_more_than_one_thousand_unknowns(self) -> None:
        problem = HeatProblem(
            2.0,
            1.0,
            65,
            65,
            self.problem.boundaries,
        )

        result = solve_multigrid(
            problem,
            StoppingCriteria(1e-30, 1, StoppingRule.RELATIVE_L2),
        )

        self.assertEqual((problem.nx - 2) * (problem.ny - 2), 3969)
        self.assertEqual(result.iterations, 1)
        self.assertTrue(np.isfinite(result.final_residual))

    def test_matches_cg_on_anisotropic_spacing(self) -> None:
        criteria = StoppingCriteria(1e-9, 100, StoppingRule.RELATIVE_L2)

        multigrid = solve_multigrid(self.problem, criteria)
        cg = solve_cg(self.problem, criteria)

        self.assertEqual(multigrid.status, SolverStatus.CONVERGED)
        self.assertEqual(cg.status, SolverStatus.CONVERGED)
        np.testing.assert_allclose(multigrid.field, cg.field, atol=1e-7, rtol=0.0)

    def test_matches_cg_on_two_nested_grid_sizes(self) -> None:
        for nodes in (9, 17):
            with self.subTest(nodes=nodes):
                problem = HeatProblem(
                    2.0,
                    1.0,
                    nodes,
                    nodes,
                    self.problem.boundaries,
                )
                criteria = StoppingCriteria(1e-8, 100, StoppingRule.RELATIVE_L2)
                multigrid = solve_multigrid(problem, criteria)
                cg = solve_cg(problem, criteria)
                np.testing.assert_allclose(
                    multigrid.field, cg.field, atol=2e-6, rtol=0.0
                )

    def test_v_cycle_reduces_manufactured_low_frequency_error(self) -> None:
        problem = HeatProblem(
            1.0,
            1.0,
            33,
            33,
            BoundaryConditions(0.0, 0.0, 0.0, 0.0),
        )
        system = DiscreteHeatSystem(problem)
        x, y = np.meshgrid(problem.x[1:-1], problem.y[1:-1])
        exact = np.sin(np.pi * x) * np.sin(np.pi * y)
        rhs = system.apply(exact)
        multigrid = np.zeros_like(exact)
        gauss_seidel = np.zeros_like(exact)

        outcome = MultigridCycle(problem).apply(multigrid, rhs)
        for _ in range(4):
            self.assertTrue(system.relax_interior_in_place(gauss_seidel, rhs))

        self.assertTrue(outcome.finite)
        np.testing.assert_allclose(
            system.residual_from_interior(np.zeros_like(exact), rhs), rhs
        )
        mg_error = np.linalg.norm(exact - multigrid)
        gs_error = np.linalg.norm(exact - gauss_seidel)
        self.assertLess(mg_error, gs_error)

    def test_manufactured_rhs_checks_smoother_and_coarse_correction_sign(self) -> None:
        coarsest_problem = HeatProblem(
            1.0,
            1.0,
            3,
            3,
            BoundaryConditions(0.0, 0.0, 0.0, 0.0),
        )
        coarsest_system = DiscreteHeatSystem(coarsest_problem)
        rhs = np.array([[8.0]])
        smoothed = np.zeros((1, 1))
        expected = coarsest_system.jacobi_precondition(rhs)

        self.assertTrue(coarsest_system.relax_interior_in_place(smoothed, rhs))
        np.testing.assert_allclose(smoothed, expected)

        fine_problem = HeatProblem(
            1.0,
            1.0,
            5,
            5,
            BoundaryConditions(0.0, 0.0, 0.0, 0.0),
        )
        fine_system = DiscreteHeatSystem(fine_problem)
        fine_rhs = np.ones((3, 3))
        correction = np.zeros((3, 3))
        initial_norm = np.linalg.norm(fine_rhs)

        outcome = MultigridCycle(
            fine_problem, pre_sweeps=0, post_sweeps=0
        ).apply(correction, fine_rhs)

        self.assertTrue(outcome.finite)
        self.assertGreater(correction[1, 1], 0.0)
        self.assertLess(
            np.linalg.norm(
                fine_system.residual_from_interior(correction, fine_rhs)
            ),
            initial_norm,
        )

    def test_cycle_reports_nonfinite_rhs_and_rejects_rhs_aliasing(self) -> None:
        cycle = MultigridCycle(self.problem)
        interior = np.zeros(cycle.finest_system.interior_shape)
        nonfinite_rhs = np.zeros_like(interior)
        nonfinite_rhs[0, 0] = np.inf

        self.assertFalse(cycle.apply(interior, nonfinite_rhs).finite)
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            cycle.apply(interior, interior)

    def test_coarsest_failure_becomes_breakdown_status(self) -> None:
        with patch.object(
            DiscreteHeatSystem,
            "jacobi_precondition",
            side_effect=FloatingPointError("failed"),
        ):
            result = solve_multigrid(
                self.problem,
                StoppingCriteria(1e-30, 1, StoppingRule.RELATIVE_L2),
            )

        self.assertEqual(result.status, SolverStatus.BREAKDOWN)
        self.assertEqual(result.iterations, 0)

    def test_exact_initial_field_converges_without_a_cycle(self) -> None:
        problem = HeatProblem(
            2.0,
            1.0,
            17,
            17,
            BoundaryConditions(42.0, 42.0, 42.0, 42.0),
        )
        exact = np.full((17, 17), 42.0)

        result = solve_multigrid(
            problem,
            StoppingCriteria(1e-8, 0, StoppingRule.RELATIVE_L2),
            exact,
        )

        self.assertEqual(result.status, SolverStatus.CONVERGED)
        self.assertEqual(result.iterations, 0)
        self.assertEqual(len(result.history), 1)

    def test_rejects_unsupported_grid_and_heterogeneous_conductivity(self) -> None:
        unsupported = HeatProblem(
            2.0,
            1.0,
            17,
            9,
            self.problem.boundaries,
        )
        heterogeneous = HeatProblem(
            2.0,
            1.0,
            17,
            17,
            self.problem.boundaries,
            conductivity=lambda x, _y: 1.0 + x,
        )

        with self.assertRaisesRegex(ValueError, "equal nested dimensions"):
            solve_multigrid(unsupported)
        with self.assertRaisesRegex(ValueError, "constant conductivity"):
            solve_multigrid(heterogeneous)

    def test_study_collects_only_requested_true_residual_snapshots(self) -> None:
        study = run_multigrid_study(
            self.problem,
            StoppingCriteria(1e-6, 100, StoppingRule.RELATIVE_L2),
            snapshot_steps=(1, 3),
            repetitions=1,
        )
        self.assertEqual(len(study.snapshots), 4)
        self.assertEqual(
            {(snapshot.method, snapshot.iteration) for snapshot in study.snapshots},
            {
                ("gauss_seidel", 1),
                ("gauss_seidel", 3),
                ("multigrid", 1),
                ("multigrid", 3),
            },
        )
        self.assertTrue(all(not snapshot.residual.flags.writeable for snapshot in study.snapshots))
        self.assertGreater(study.multigrid.trace[-1].cumulative_work_fge, 0.0)
        self.assertEqual(
            len(study.gauss_seidel.trace),
            study.gauss_seidel.result.iterations + 1,
        )
        self.assertEqual(
            len(study.multigrid.trace),
            study.multigrid.result.iterations + 1,
        )
        self.assertEqual(study.gauss_seidel.trace[0].cumulative_work_fge, 1.0)
        self.assertEqual(study.multigrid.trace[0].cumulative_work_fge, 1.0)
        self.assertEqual(
            study.gauss_seidel.trace[-1].relative_residual_l2,
            study.gauss_seidel.result.history[-1].relative_residual_l2,
        )

    def test_study_outputs_machine_readable_data_and_plots(self) -> None:
        small = HeatProblem(
            1.0,
            1.0,
            5,
            5,
            BoundaryConditions(0.0, 10.0, 2.0, 6.0),
        )
        criteria = StoppingCriteria(1e-4, 5_000)
        comparison = compare_methods(small, criteria, omega=1.5)
        scan = scan_sor(small, (1.0,), criteria)
        study = run_multigrid_study(
            self.problem,
            StoppingCriteria(1e-5, 100, StoppingRule.RELATIVE_L2),
            snapshot_steps=(1, 2),
            repetitions=1,
        )
        all_solver_study = run_all_solver_comparison(
            small,
            StoppingCriteria(1e-4, 5_000, StoppingRule.RELATIVE_L2),
            repetitions=1,
        )

        with tempfile.TemporaryDirectory() as directory:
            paths = (
                *write_experiment(
                    comparison,
                    scan,
                    directory,
                    multigrid_study=study,
                    all_solver_comparison=all_solver_study,
                ),
                *save_experiment_plots(
                    comparison,
                    scan,
                    directory,
                    multigrid_study=study,
                    all_solver_comparison=all_solver_study,
                ),
            )
            names = {path.name for path in paths}
            self.assertIn("heat_multigrid_metrics.csv", names)
            self.assertIn("heat_multigrid_snapshots.npz", names)
            self.assertIn("heat_multigrid_residual_snapshots.png", names)
            self.assertIn("heat_all_solver_metrics.csv", names)
            self.assertIn("heat_all_solver_fields.npz", names)
            self.assertIn("heat_all_solver_residual_histories.png", names)
            self.assertTrue(all(Path(path).is_file() for path in paths))
            with (Path(directory) / "heat_multigrid_metrics.csv").open() as stream:
                rows = tuple(csv.DictReader(stream))
            self.assertEqual(rows[0]["nx"], str(study.problem.nx))
            self.assertEqual(rows[0]["unknowns"], "225")
            self.assertEqual(rows[0]["stopping_rule"], StoppingRule.RELATIVE_L2.value)
            with (Path(directory) / "heat_all_solver_metrics.csv").open() as stream:
                all_solver_rows = tuple(csv.DictReader(stream))
            self.assertEqual(len(all_solver_rows), 7)
            self.assertEqual(
                [row["method"] for row in all_solver_rows],
                [
                    "jacobi",
                    "gauss_seidel",
                    "sor",
                    "cg",
                    "pcg",
                    "bicgstab",
                    "multigrid",
                ],
            )


class AllSolverComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.problem = HeatProblem(
            2.0,
            1.0,
            9,
            9,
            BoundaryConditions(0.0, 100.0, 20.0, 60.0),
        )

    def test_compares_all_methods_with_shared_inputs(self) -> None:
        study = run_all_solver_comparison(
            self.problem,
            StoppingCriteria(1e-6, 10_000, StoppingRule.RELATIVE_L2),
            repetitions=2,
        )

        self.assertEqual(
            [run.result.method for run in study.runs],
            [
                "jacobi",
                "gauss_seidel",
                "sor",
                "cg",
                "pcg",
                "bicgstab",
                "multigrid",
            ],
        )
        self.assertFalse(study.initial.flags.writeable)
        self.assertTrue(all(len(run.durations) == 2 for run in study.runs))
        self.assertTrue(
            all(
                run.median_elapsed_seconds == float(np.median(run.durations))
                for run in study.runs
            )
        )
        initial_residuals = [run.result.history[0].residual for run in study.runs]
        np.testing.assert_allclose(initial_residuals, initial_residuals[0])
        self.assertTrue(all(run.result.converged for run in study.runs))
        self.assertTrue(
            all(
                difference.max_difference is not None
                for difference in study.pairwise_differences
            )
        )

    def test_retains_incomplete_statuses_and_validates_stopping_rule(self) -> None:
        study = run_all_solver_comparison(
            self.problem,
            StoppingCriteria(1e-8, 0, StoppingRule.RELATIVE_L2),
            repetitions=1,
        )

        self.assertTrue(
            all(run.result.status is SolverStatus.MAX_ITER for run in study.runs)
        )
        self.assertTrue(
            all(
                difference.max_difference is None
                for difference in study.pairwise_differences
            )
        )
        with self.assertRaisesRegex(ValueError, "relative-L2"):
            run_all_solver_comparison(
                self.problem,
                StoppingCriteria(1e-8, 10, StoppingRule.ABSOLUTE_MAX),
                repetitions=1,
            )


if __name__ == "__main__":
    unittest.main()
