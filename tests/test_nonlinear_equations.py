import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from NonLinearEq import SolverStatus
from NonLinearEq.integration import run_integration, write_integration_metrics
from NonLinearEq.problems import reference_solutions


class NonlinearEquationTests(unittest.TestCase):
    def test_comparison_covers_all_isolations_and_selected_open_targets(self) -> None:
        expected = Counter({
            ("p1", "r1", "bisection"): 1,
            ("p1", "r2", "bisection"): 1,
            ("p1", "r3", "bisection"): 1,
            ("p2", "r1", "bisection"): 1,
            ("p2", "r2", "bisection"): 1,
            ("p2", "r3", "bisection"): 1,
            ("p3", "r1", "reduced_bisection"): 1,
            ("p4", "r1", "reduced_bisection"): 1,
            ("p4", "r2", "reduced_bisection"): 1,
        })
        comparison_targets = (("p1", "r3"), ("p2", "r2"), ("p3", "r1"), ("p4", "r1"), ("p4", "r2"))
        for problem, target in comparison_targets:
            for method in ("fixed_point", "newton", "modified_newton"):
                expected[problem, target, method] = 1

        rows = run_integration()
        self.assertIsInstance(rows, tuple)
        self.assertEqual(Counter((r.problem, r.target, r.method) for r in rows), expected)

    def test_comparison_solutions_meet_original_coordinate_tolerances(self) -> None:
        references = reference_solutions()
        tolerances = {"p1": 1e-8, "p2": 1e-8, "p3": 1e-3, "p4": 1e-5}
        for row in run_integration():
            with self.subTest(problem=row.problem, target=row.target, method=row.method):
                reference = references[row.problem][int(row.target[1:]) - 1]
                if isinstance(reference, tuple):
                    error = max(abs(x - ref) for x, ref in zip(row.solution, reference, strict=True))
                else:
                    error = abs(row.solution - reference)
                self.assertEqual(row.tolerance, tolerances[row.problem])
                self.assertLessEqual(error, row.tolerance)
                self.assertAlmostEqual(row.reference_error, float(error), delta=5e-15)
                self.assertEqual(row.status, SolverStatus.CONVERGED)
                self.assertEqual(row.verdict, "PASS")

    def test_modified_newton_reuses_one_jacobian_and_factorization_per_system(self) -> None:
        rows = [r for r in run_integration() if r.method == "modified_newton"]
        self.assertEqual(len(rows), 5)
        for row in rows:
            with self.subTest(problem=row.problem, target=row.target):
                self.assertEqual(row.derivative_evaluations, 1)
                self.assertGreater(row.iterations, 1)
                if row.problem in {"p3", "p4"}:
                    self.assertEqual(row.factorizations, 1)
                    self.assertEqual(row.linear_solves, row.iterations)
                else:
                    self.assertEqual(row.factorizations, 0)
                    self.assertEqual(row.linear_solves, 0)

    def test_metrics_csv_keeps_lifted_coordinates_and_original_residual(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tables" / "integration_metrics.csv"
            self.assertEqual(write_integration_metrics(run_integration(), path), path)
            with path.open(encoding="utf-8", newline="") as stream:
                metrics = list(csv.DictReader(stream))

        self.assertEqual(len(metrics), 24)
        row = next(
            r for r in metrics
            if (r["problem"], r["target"], r["method"]) == ("p4", "r1", "reduced_bisection")
        )
        x, y = json.loads(row["solution"])
        hyperbola = (x - 1.4) ** 2 - (y - 0.6) ** 2 - 1
        ellipse = 4.2 * x**2 + 8.8 * y**2 - 1.42
        self.assertAlmostEqual(
            float(row["residual_norm"]), max(abs(hyperbola), abs(ellipse)), delta=1e-14
        )
        self.assertEqual(row["verdict"], "PASS")


if __name__ == "__main__":
    unittest.main()
