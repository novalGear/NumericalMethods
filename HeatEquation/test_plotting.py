import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg

from HeatEquation import plotting
from HeatEquation.discrete_problem import apply_boundary_conditions
from HeatEquation.experiments import run_all_solver_comparison, run_multigrid_study
from HeatEquation.model import (
    BoundaryConditions,
    HeatProblem,
    StoppingCriteria,
    StoppingRule,
)


class HeatPlotTests(unittest.TestCase):
    def setUp(self) -> None:
        self.problem = HeatProblem(2.0, 1.0, 9, 9, BoundaryConditions(0, 100, 20, 60))

    def test_rectangular_nodal_field_places_wall_values_on_correct_sides(self):
        problem = HeatProblem(2.0, 1.0, 5, 3, self.problem.boundaries)
        figure, axis = plt.subplots()
        self.addCleanup(plt.close, figure)
        mesh = plotting._plot_nodal_field(axis, problem, apply_boundary_conditions(problem))
        x_edges = mesh.get_coordinates()[0, :, 0]
        y_edges = mesh.get_coordinates()[:, 0, 1]
        np.testing.assert_allclose(x_edges, [0, 0.25, 0.75, 1.25, 1.75, 2])
        np.testing.assert_allclose(y_edges, [0, 0.25, 0.75, 1])
        values = mesh.get_array().reshape(problem.ny, problem.nx)
        np.testing.assert_array_equal(values[0], [10, 20, 20, 20, 60])
        np.testing.assert_array_equal(values[-1], [30, 60, 60, 60, 80])
        np.testing.assert_array_equal(values[1, [0, -1]], [0, 100])

    def test_multigrid_colorbars_do_not_overlap_and_fields_keep_their_sign(self):
        study = run_multigrid_study(
            self.problem,
            StoppingCriteria(1e-5, 500, StoppingRule.RELATIVE_L2),
            snapshot_steps=(1, 4),
            repetitions=1,
        )
        self.assertIsNotNone(study.max_temperature_difference)
        with tempfile.TemporaryDirectory() as directory:
            for save_plot, panel_count in (
                (plotting._save_multigrid_residual_snapshots, 4),
                (plotting._save_multigrid_temperatures, 3),
            ):
                with patch.object(plotting, "_save", wraps=plotting._save) as save:
                    save_plot(study, Path(directory))
                figure = save.call_args.args[0]
                canvas = FigureCanvasAgg(figure)
                canvas.draw()
                renderer = canvas.get_renderer()
                bounds = [axis.get_tightbbox(renderer) for axis in figure.axes]
                for first, second in combinations(bounds, 2):
                    self.assertFalse(first.overlaps(second))
                meshes = [axis.collections[0] for axis in figure.axes[:panel_count]]
                if panel_count == 4:
                    for mesh, snapshot in zip(meshes, study.snapshots):
                        self.assertIs(mesh.norm, meshes[0].norm)
                        np.testing.assert_array_equal(
                            mesh.get_array().reshape(snapshot.residual.shape), snapshot.residual
                        )
                    self.assertAlmostEqual(meshes[0].get_coordinates()[0, 0, 0], self.problem.hx / 2)
                else:
                    self.assertIs(meshes[0].norm, meshes[1].norm)
                    expected = study.multigrid.result.field - study.gauss_seidel.result.field
                    np.testing.assert_array_equal(meshes[2].get_array().reshape(expected.shape), expected)
                self.assertEqual(meshes[-1].norm.vmin, -meshes[-1].norm.vmax)
                self.assertEqual(meshes[-1].norm(0), 0.5)

    def test_all_solver_figures_preserve_initial_residual_and_stopped_runs(self):
        study = run_all_solver_comparison(
            self.problem,
            StoppingCriteria(1e-4, 10, StoppingRule.RELATIVE_L2),
            repetitions=1,
        )
        self.assertEqual({run.result.converged for run in study.runs}, {True, False})
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(plotting, "_save", wraps=plotting._save) as save:
                plotting._save_all_solver_comparison_plots(study, Path(directory))
        history, performance = [call.args[0] for call in save.call_args_list]
        self.assertEqual(history.axes[0].get_xscale(), "symlog")
        self.assertLess(history.axes[0].get_xlim()[0], 0)
        for line in history.axes[0].lines:
            self.assertEqual((line.get_xdata()[0], line.get_ydata()[0]), (0, 1))
        markers = [line.get_marker() for line in performance.axes[0].lines]
        self.assertEqual(markers, ["o" if run.result.converged else "x" for run in study.runs])
