# Nonlinear Equations and Systems

This Python lab compares bisection, fixed-point iteration, Newton, and modified Newton on two scalar equations and two systems of two equations. It uses nine isolated roots to study convergence, sensitivity to the starting point, and the cost of recomputing a Jacobian versus reusing its factorization.

## Architecture and method comparison

- [`solvers/`](solvers/) implements the iterations. The `solve` interface takes only a residual callback, a method configuration, and stopping options. It handles iteration bookkeeping, operation counts, and numerical failures without knowing about lab problems, reference values, or plots.
- [`problems/`](problems/) supplies analytic derivatives and Jacobians, isolating brackets, starting points, fixed-point maps, and independent high-precision reference solutions. It also supplies each system's scalar residual and the map back to the original coordinates so bisection stays a scalar algorithm.
- `integration.py` checks the curated runs against their intended roots: bisection on all nine brackets and three open methods on five selected roots, for 24 runs. `experiments/` uses solver results for the wider comparison. `main.py` handles arguments, output paths, and process status; integration-only runs do not load the experiment suite.

| Method | Input specific to the method | What the comparison measures |
| --- | --- | --- |
| Bisection | Sign-changing bracket, or an endpoint root | The bracket provides an error bound, even when residual magnitude is not a good proxy for solution error. |
| Fixed-point iteration | Starting point and iteration map | The map determines whether iterates converge. A justified contraction factor provides a diagnostic error bound. |
| Newton | Starting point and analytic derivative or Jacobian | A fresh linearization at each step costs more per system step but can give locally quadratic convergence. |
| Modified Newton | Same inputs as Newton | The initial derivative or Jacobian is reused, including its LU factors for systems. This saves linearizations at the cost of potentially more steps. |

The iterations are implemented here; SciPy supplies the LU factorization and triangular solves, and mpmath is used for independent references. Basin maps show outcomes for sampled starts under finite iteration limits; the root counts come from analytic isolation, not from those samples.

## Public Python API

```python
from NonLinearEq import Newton, SolverStatus, solve

result = solve(lambda x: x * x - 2, Newton(1.0, lambda x: 2 * x))
assert result.status is SolverStatus.CONVERGED
print(result.solution, result.iterations, result.counts)
```

- `solve(residual, method, *, residual_tol=1e-10, max_iter=500)` returns a `SolverResult` with the last fully evaluated point (or `None`), status, reason, completed iteration count, history, and operation counts. History records the iterate, residual norm, step norm when available, and error bound when available. Counts include attempted operations that failed.
- Method configurations are `Bisection(a, b, x_tol=1e-10)`, `FixedPoint(x0, mapping, contraction=None)`, `Newton(x0, derivative)`, and `ModifiedNewton(x0, derivative)`. Scalar callbacks receive a float. System callbacks receive a tuple of floats, and Newton's derivative callback returns the Jacobian for systems. Open methods stop on the residual infinity norm; bisection stops on the bracket bound or an exact zero. Check `status` before treating the returned point as a solution.
- `NonLinearEq.problems.PROBLEMS` holds the lab cases; `reference_solutions(dps=80)` recomputes the references with mpmath, keyed by problem ID and ordered as in each case's `roots`.
- `NonLinearEq.integration` exposes `run_integration()` (returns a tuple of `IntegrationRow` records with `PASS` or `FAIL` verdicts), `format_integration(rows)` (returns a printable table), and `write_integration_metrics(rows, path)` (writes the CSV and returns its `Path`).
- `NonLinearEq.experiments.run_experiments(output_dir, *, grid_size=41)` runs the experiment suite. `grid_size` is the number of starting points per basin axis and must be at least 2.

## Run and reproduce

Use Python 3.12 and run these commands from the repository root in an activated virtual environment:

```bash
python -m pip install -r NonLinearEq/requirements.txt
python -m NonLinearEq.main --integration-only
python -m NonLinearEq.main
```

Both CLI modes print the integration table and write `tables/integration_metrics.csv` beneath the output directory. A failed integration verdict exits nonzero after writing the diagnostics. The full suite then generates isolation, convergence, tolerance, basin, and cost results, with CSV tables and PNG/PDF figures. Use the default grid for the full comparison or override it for a faster exploratory run:

```bash
python -m NonLinearEq.main --output-dir /tmp/nonlinear-preview --grid-size 15
```

The default output directory is `NonLinearEq/results/`. Git ignores generated tables and figures there, with an exception allowing `tables/integration_metrics.csv` to be shared as a compact snapshot. Regenerate figures locally; the [LaTeX report](report/report.tex) looks for them in the default results directory. To compare timings, record the Python version, dependency versions, machine, and grid settings. Timings depend on the environment; use operation counts for the algorithmic comparison.

## Tests

```bash
python -m pytest tests/test_nonlinear_solvers.py tests/test_nonlinear_equations.py
python -m NonLinearEq.main --integration-only
```

The solver tests cover stopping rules, operation counts, factorization reuse, and failure cases such as invalid brackets, singular Jacobians, and nonfinite values. The integration tests check root and method coverage, accuracy against recomputed high-precision references, and CSV serialization of solutions in the original coordinates.
