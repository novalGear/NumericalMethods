"""Reproduce the nonlinear equations lab's tables and figures."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from .. import Bisection, FixedPoint, solve
from ..integration import run_integration, write_integration_metrics
from ..problems import PROBLEMS
from . import _measure as measure, _plots as plots

__all__ = ["run_experiments"]


def _isolation_rows(problem, references):
    # Coordinates not given by a case bracket are the analytic bounds in
    # report/problems.tex (working invariant rectangles, not grid estimates).
    for root, reference in zip(problem.roots, references, strict=True):
        a, b = root.bracket
        x_bounds, y_bounds = (a, b), (None, None)
        if problem.id == "p3":
            y_bounds = (-0.30, -0.20)
        elif problem.id == "p4":
            x_bounds = (-0.04, 0.02) if b < 0 else (0.35, 0.37)
            y_bounds = (a, b)
        point = tuple(map(float, reference)) if isinstance(reference, tuple) else float(reference)
        yield dict(problem=problem.id, root=root.id, **measure.point_fields(point),
                   **measure.point_fields(root.initial, "start_"), a=a, b=b,
                   x_min=x_bounds[0], x_max=x_bounds[1], y_min=y_bounds[0], y_max=y_bounds[1],
                   residual_norm=max(map(abs, measure.coordinates(problem.residual(point)))),
                   comparison=root.comparison, contraction=root.contraction)


def run_experiments(output_dir: Path, *, grid_size: int = 41) -> None:
    """Write CSVs to ``tables/`` and paired PNG/PDF figures to ``figures/``.

    ``grid_size`` is the number of starts per basin axis (minimum 2); all
    other study settings are fixed and recorded with the relevant results.
    The output directory is created if needed. No interactive backend is used.
    """
    if isinstance(grid_size, bool) or not isinstance(grid_size, int) or grid_size < 2:
        raise ValueError("grid_size must be an integer of at least 2")
    tables_dir, figures_dir = Path(output_dir) / "tables", Path(output_dir) / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    references = measure.verified_references()
    write_integration_metrics(run_integration(), tables_dir / "integration_metrics.csv")
    tables = defaultdict(list)
    divergent_traces = {}

    def save(name, fig):
        fig.savefig(figures_dir / f"{name}.png", dpi=160)
        fig.savefig(figures_dir / f"{name}.pdf")
        fig.clear()

    for problem in PROBLEMS:
        refs = references[problem.id]
        isolated = list(_isolation_rows(problem, refs))
        tables["roots"].extend(isolated)
        save(f"isolation_{problem.id}", plots.isolation(problem, isolated))
        traces, sweeps = {}, {}

        for root, reference in zip(problem.roots, refs, strict=True):
            tables["bisection_intervals"].extend(measure.bracket_sensitivity(problem, root, reference))
            if not root.comparison:
                continue
            for name, method in measure.comparison_methods(problem, root).items():
                callback = measure.equation_for(problem, method)
                result = solve(callback, method, residual_tol=measure.TRACE_TOL,
                               max_iter=measure.TRACE_LIMIT)
                rows = measure.history(problem, root, reference, name, method, result)
                case = dict(problem=problem.id, root=root.id, method=name)
                reduced = isinstance(method, Bisection)
                settings = dict(x_tol=method.x_tol if reduced else None,
                                residual_tol=None if reduced else measure.TRACE_TOL,
                                max_iter=measure.TRACE_LIMIT)
                traces[root.id, name] = rows
                tables["convergence_history"].extend(rows)
                # The supplied system maps couple x and y off-diagonally.
                # Keep consecutive samples but summarize the two-step order,
                # which compares like phases when the norm ratios alternate.
                stride = 2 if name == "fixed_point" and len(problem.bounds) == 2 else 1
                orders = measure.observed_orders(rows, reference, reduced)
                if stride == 2:
                    orders.extend(measure.observed_orders(rows, reference, reduced, stride=stride))
                accepted = [row["order"] for row in orders
                            if row["stride"] == stride and row["order"] is not None]
                tables["convergence_order"].extend(dict(**case, **row) for row in orders)
                tables["convergence_order_summary"].append(dict(
                    **case, metric="error_bound" if reduced else "error", stride=stride,
                    accepted=len(accepted),
                    summary_status="estimated" if len(accepted) >= 2 else "insufficient_samples",
                    median_order=median(accepted) if len(accepted) >= 2 else None,
                    min_order=min(accepted, default=None), max_order=max(accepted, default=None)))
                sweep = [dict(**case, **row, **settings, terminal_iterations=result.iterations,
                              terminal_status=result.status, terminal_reason=result.reason)
                         for row in measure.tolerance_sweep(rows)]
                sweeps[root.id, name] = sweep
                tables["tolerance"].extend(sweep)
                tables["benchmark"].append(dict(
                    **case, **measure.benchmark(problem, root, reference, name, method, rows)))

            if problem.divergent_mapping is not None:
                method = FixedPoint(root.initial, problem.divergent_mapping)
                result = solve(problem.residual, method, residual_tol=measure.TRACE_TOL,
                               max_iter=measure.TRACE_LIMIT)
                contracting = traces[root.id, "fixed_point"]
                repulsive = measure.history(problem, root, reference, "repulsive", method, result)
                divergent_traces[problem.id] = (contracting, repulsive)
                tables["divergence"].extend((*contracting, *repulsive))

        save(f"convergence_{problem.id}", plots.convergence(problem, traces))
        if len(problem.bounds) == 2:
            save(f"system_errors_{problem.id}", plots.system_errors(problem, traces))
        save(f"tolerance_{problem.id}", plots.tolerance(problem, sweeps))
        axes = tuple(np.linspace(*bounds, grid_size) for bounds in problem.bounds)
        groups = defaultdict(list)
        for row in measure.basin_rows(problem, refs, axes):
            groups[row["method"], row["map_root"]].append(row)
            tables["basins"].append(row)
        save(f"basins_{problem.id}", plots.basins(problem, axes, groups))

    save("divergence", plots.divergence(divergent_traces))
    for name, fig in plots.summary_figures(tables["convergence_order_summary"],
                                          tables["bisection_intervals"], tables["benchmark"]):
        save(name, fig)
    for name, rows in tables.items():
        with (tables_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
