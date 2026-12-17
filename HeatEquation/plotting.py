from os import PathLike
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import QuadMesh
from matplotlib.colors import LogNorm, Normalize, SymLogNorm

from .convergence import GridConvergenceStudy
from .experiments import (
    AllSolverComparisonStudy,
    CGPCGCase,
    CGPCGStudy,
    MethodComparison,
    MultigridStudy,
    SolverScalingStudy,
    SorScan,
)
from .model import HeatProblem, SolverResult, SolverStatus


def save_experiment_plots(
    comparison: MethodComparison,
    sor_scan: SorScan,
    output_dir: str | PathLike[str],
    grid_convergence: GridConvergenceStudy | None = None,
    smooth_verification: GridConvergenceStudy | None = None,
    solver_scaling: SolverScalingStudy | None = None,
    cg_pcg_study: CGPCGStudy | None = None,
    multigrid_study: MultigridStudy | None = None,
    all_solver_comparison: AllSolverComparisonStudy | None = None,
) -> tuple[Path, ...]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    for run in comparison.runs:
        result = run.result
        figure, axis = plt.subplots(figsize=(7, 4.5))
        _plot_positive_history(axis, result, "relative_residual_l2")
        axis.set(
            title=f"{result.method} relative L2 residual convergence",
            xlabel="Iteration",
            ylabel=r"Relative L2 residual $||r_k||_2 / ||r_0||_2$",
        )
        axis.grid(True, which="both", alpha=0.3)
        paths.append(
            _save(figure, directory / f"heat_residual_{result.method}.png")
        )

    paths.append(
        _save_history_comparison(
            comparison,
            directory / "heat_residual_all.png",
            "relative_residual_l2",
            "Iterative-method relative L2 residual convergence",
            r"Relative L2 residual $||r_k||_2 / ||r_0||_2$",
        )
    )
    paths.append(
        _save_history_comparison(
            comparison,
            directory / "heat_delta_all.png",
            "delta",
            "Absolute update histories",
            "Maximum absolute update",
        )
    )
    paths.append(
        _save_history_comparison(
            comparison,
            directory / "heat_relative_delta_all.png",
            "relative_delta",
            "Relative update histories",
            "Relative maximum update",
        )
    )

    result = next(
        run.result for run in comparison.runs if run.result.method == "sor"
    )
    figure, axis = plt.subplots(figsize=(7, 5))
    image = _plot_nodal_field(axis, comparison.problem, result.field, cmap="inferno")
    figure.colorbar(image, ax=axis, label="Temperature")
    axis.set(title="Temperature field", xlabel="x", ylabel="y")
    paths.append(_save(figure, directory / "heat_field.png"))

    figure, axis = plt.subplots(figsize=(7, 5))
    contours = axis.contour(
        comparison.problem.x, comparison.problem.y, result.field, levels=12
    )
    axis.clabel(contours, inline=True, fontsize=8)
    axis.set(title="Temperature isotherms", xlabel="x", ylabel="y")
    axis.set_aspect("equal", adjustable="box")
    paths.append(_save(figure, directory / "heat_contours.png"))

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for index in sorted({0, comparison.problem.ny // 2, comparison.problem.ny - 1}):
        axes[0].plot(
            comparison.problem.x,
            result.field[index],
            label=f"y={comparison.problem.y[index]:.3g}",
        )
    for index in sorted({0, comparison.problem.nx // 2, comparison.problem.nx - 1}):
        axes[1].plot(
            comparison.problem.y,
            result.field[:, index],
            label=f"x={comparison.problem.x[index]:.3g}",
        )
    axes[0].set(xlabel="x", ylabel="Temperature", title="Horizontal sections")
    axes[1].set(xlabel="y", ylabel="Temperature", title="Vertical sections")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()
    paths.append(_save(figure, directory / "heat_sections.png"))

    figure, axis = plt.subplots(figsize=(7, 4.5))
    converged = [point for point in sor_scan.points if point.converged]
    failed = [point for point in sor_scan.points if not point.converged]
    if converged:
        axis.plot(
            [point.omega for point in converged],
            [point.iterations for point in converged],
            marker="o",
            label="converged",
        )
    for status in (SolverStatus.MAX_ITER, SolverStatus.NONFINITE):
        points = [point for point in failed if point.status is status]
        if points:
            axis.scatter(
                [point.omega for point in points],
                [point.iterations for point in points],
                marker="x",
                label=status.value,
            )
    if sor_scan.best_omega is not None:
        axis.axvline(
            sor_scan.best_omega,
            color="tab:red",
            linestyle="--",
            label=f"best={sor_scan.best_omega:g}",
        )
    axis.set(title="SOR relaxation scan", xlabel="omega", ylabel="Iterations")
    axis.grid(True, alpha=0.3)
    axis.legend()
    paths.append(_save(figure, directory / "heat_sor_scan.png"))

    if grid_convergence is not None:
        paths.extend(_save_grid_plots(grid_convergence, directory))
    if smooth_verification is not None:
        paths.extend(_save_smooth_plots(smooth_verification, directory))
    if solver_scaling is not None:
        paths.extend(_save_scaling_plots(solver_scaling, directory))
    if cg_pcg_study is not None:
        paths.extend(_save_cg_pcg_plots(cg_pcg_study, directory))
    if multigrid_study is not None:
        paths.extend(_save_multigrid_plots(multigrid_study, directory))
    if all_solver_comparison is not None:
        paths.extend(
            _save_all_solver_comparison_plots(all_solver_comparison, directory)
        )
    return tuple(paths)


def _plot_positive_history(
    axis: plt.Axes, result: SolverResult, attribute: str
) -> None:
    points = result.history
    pairs = [
        (point.iteration, getattr(point, attribute))
        for point in points
        if getattr(point, attribute) is not None
        and np.isfinite(getattr(point, attribute))
        and getattr(point, attribute) > 0.0
    ]
    if pairs:
        axis.semilogy(
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
            label=result.method,
        )


def _plot_nodal_field(
    axis: plt.Axes,
    problem: HeatProblem,
    values: np.ndarray,
    *,
    interior: bool = False,
    **style,
) -> QuadMesh:
    # Rows are y, columns are x. Split adjacent nodes at their midpoint and
    # stop boundary-node cells at the walls, not half a cell outside them.
    def edges(nodes: np.ndarray) -> np.ndarray:
        midpoints = nodes[:-1] + np.diff(nodes) / 2
        return midpoints if interior else np.r_[nodes[0], midpoints, nodes[-1]]

    mesh = axis.pcolormesh(
        edges(problem.x), edges(problem.y), values, shading="flat", **style
    )
    axis.set(xlim=(0, problem.lx), ylim=(0, problem.ly))
    axis.set_aspect("equal", adjustable="box")
    return mesh


def _save_history_comparison(
    comparison: MethodComparison,
    path: Path,
    attribute: str,
    title: str,
    ylabel: str,
) -> Path:
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for run in comparison.runs:
        _plot_positive_history(axis, run.result, attribute)
    axis.set(title=title, xlabel="Iteration", ylabel=ylabel)
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    return _save(figure, path)


def _save_grid_plots(
    study: GridConvergenceStudy, directory: Path
) -> tuple[Path, ...]:
    valid = [
        point
        for point in study.points
        if point.grid_difference is not None and point.grid_difference > 0
    ]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    if valid:
        h = np.array([point.h for point in valid])
        errors = np.array([point.grid_difference for point in valid])
        axis.loglog(h, errors, marker="o", label="E(h)")
        axis.loglog(
            h, errors[0] * (h / h[0]) ** 2, linestyle="--", label="O(h^2)"
        )
    axis.set(title="Ordinary nested-grid convergence", xlabel="h", ylabel="E(h)")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    error_path = _save(figure, directory / "heat_grid_convergence.png")

    ordered = [point for point in study.points if point.observed_order is not None]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.set_title("Ordinary observed grid order")
    if len(ordered) < 2:
        axis.set_axis_off()
        if ordered:
            point = ordered[0]
            table = axis.table(
                colLabels=["Coarser h", "Observed order p"],
                cellText=[[f"{point.h:.4g}", f"{point.observed_order:.5g}"]],
                cellLoc="center",
                bbox=(0.2, 0.48, 0.6, 0.26),
            )
            table.set_fontsize(11)
            note = "One estimate from two grid differences; no trend can be inferred."
        else:
            note = "No usable pair of grid differences for an order estimate."
        axis.text(0.5, 0.33, note, ha="center", transform=axis.transAxes)
    else:
        axis.plot(
            [point.h for point in ordered],
            [point.observed_order for point in ordered],
            marker="o",
        )
        axis.axhline(2.0, color="gray", linestyle="--", label="p = 2 reference")
        axis.set(xlabel="h", ylabel="Order p")
        axis.grid(True, alpha=0.3)
        axis.legend()
    order_path = _save(figure, directory / "heat_grid_order.png")
    return error_path, order_path, *_save_grid_field_plots(study, directory)


def _save_grid_field_plots(
    study: GridConvergenceStudy, directory: Path
) -> tuple[Path, ...]:
    series_directory = directory / "grid_fields" / "ordinary"
    if series_directory.is_dir():
        for pattern in ("heat_field_level*.png", "heat_contours_level*.png"):
            for stale_path in series_directory.glob(pattern):
                stale_path.unlink()
    if not study.snapshots:
        return ()
    series_directory.mkdir(parents=True, exist_ok=True)

    raw_min = min(float(snapshot.field.min()) for snapshot in study.snapshots)
    raw_max = max(float(snapshot.field.max()) for snapshot in study.snapshots)
    if raw_min == raw_max:
        padding = max(1.0, abs(raw_min)) * 1e-6
        vmin, vmax = raw_min - padding, raw_max + padding
        contour_levels = np.array([], dtype=np.float64)
    else:
        vmin, vmax = raw_min, raw_max
        contour_levels = np.linspace(vmin, vmax, 14)[1:-1]

    paths: list[Path] = []
    for level, snapshot in enumerate(study.snapshots):
        problem = snapshot.problem
        suffix = f"level{level:02d}_nx{problem.nx}_ny{problem.ny}.png"
        details = (
            f"level {level}, {problem.nx} x {problem.ny}, "
            f"hx={problem.hx:.3g}, hy={problem.hy:.3g}"
        )
        figure, axis = plt.subplots(figsize=(7, 5))
        image = _plot_nodal_field(
            axis,
            problem,
            snapshot.field,
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
        )
        figure.colorbar(image, ax=axis, label="Temperature")
        axis.set(
            title=f"Temperature field ({details})",
            xlabel="x",
            ylabel="y",
        )
        paths.append(_save(figure, series_directory / f"heat_field_{suffix}"))

        figure, axis = plt.subplots(figsize=(7, 5))
        local_min = float(snapshot.field.min())
        local_max = float(snapshot.field.max())
        local_levels = contour_levels[
            (contour_levels > local_min) & (contour_levels < local_max)
        ]
        if local_levels.size:
            contours = axis.contour(
                problem.x,
                problem.y,
                snapshot.field,
                levels=local_levels,
                vmin=vmin,
                vmax=vmax,
            )
            axis.clabel(contours, inline=True, fontsize=8)
        elif local_min == local_max:
            axis.text(
                0.5,
                0.5,
                f"T = {local_min:g}",
                transform=axis.transAxes,
                ha="center",
                va="center",
            )
        else:
            axis.text(
                0.5,
                0.5,
                "No shared isotherms in this range",
                transform=axis.transAxes,
                ha="center",
                va="center",
            )
        axis.set(
            title=f"Temperature isotherms ({details})",
            xlabel="x",
            ylabel="y",
            xlim=(0, problem.lx),
            ylim=(0, problem.ly),
        )
        axis.set_aspect("equal", adjustable="box")
        paths.append(_save(figure, series_directory / f"heat_contours_{suffix}"))

    return tuple(paths)


def _save_smooth_plots(
    study: GridConvergenceStudy, directory: Path
) -> tuple[Path, ...]:
    valid = [
        point
        for point in study.points
        if point.exact_error is not None and point.exact_error > 0
    ]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    if valid:
        h = np.array([point.h for point in valid])
        errors = np.array([point.exact_error for point in valid])
        axis.loglog(h, errors, marker="o", label="exact error")
        axis.loglog(
            h, errors[0] * (h / h[0]) ** 2, linestyle="--", label="O(h^2)"
        )
    axis.set(title="Smooth harmonic exact error", xlabel="h", ylabel="Exact error")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    error_path = _save(figure, directory / "heat_smooth_exact_error.png")

    ordered = [point for point in study.points if point.exact_order is not None]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(
        [point.h for point in ordered],
        [point.exact_order for point in ordered],
        marker="o",
    )
    axis.axhline(2.0, color="gray", linestyle="--")
    axis.set(title="Smooth harmonic exact order", xlabel="h", ylabel="Order p")
    axis.grid(True, alpha=0.3)
    order_path = _save(figure, directory / "heat_smooth_exact_order.png")
    return error_path, order_path


def _save_scaling_plots(
    study: SolverScalingStudy, directory: Path
) -> tuple[Path, ...]:
    output: list[Path] = []
    criterion = study.criteria.rule.value.replace("_", " ")
    for attribute, filename, title, ylabel in (
        (
            "iterations",
            "heat_iterations_vs_unknowns.png",
            "Solver iterations versus grid size",
            "Iterations",
        ),
        (
            "elapsed_seconds",
            "heat_runtime_vs_unknowns.png",
            "Solver runtime versus grid size",
            "Runtime (seconds)",
        ),
    ):
        figure, axis = plt.subplots(figsize=(7, 4.5))
        methods = tuple(dict.fromkeys(point.method for point in study.points))
        for method in methods:
            points = [point for point in study.points if point.method == method]
            axis.loglog(
                [point.unknowns for point in points],
                [getattr(point, attribute) for point in points],
                marker="o",
                label=method,
            )
        axis.set(
            title=f"{title}\n{criterion}, tolerance={study.criteria.tolerance:g}",
            xlabel="Interior unknowns N",
            ylabel=ylabel,
        )
        axis.grid(True, which="both", alpha=0.3)
        axis.legend()
        output.append(_save(figure, directory / filename))
    return tuple(output)


def _save_cg_pcg_plots(study: CGPCGStudy, directory: Path) -> tuple[Path, ...]:
    paths: list[Path] = []
    for nx, ny in study.grids:
        figure, axis = plt.subplots(figsize=(8, 5))
        for case in (case for case in study.cases if case.grid == (nx, ny)):
            for run in (case.cg, case.pcg):
                result = run.result
                pairs = [
                    (point.iteration, point.relative_residual_l2)
                    for point in result.history
                    if np.isfinite(point.relative_residual_l2)
                    and point.relative_residual_l2 > 0.0
                ]
                if pairs:
                    axis.semilogy(
                        [pair[0] for pair in pairs],
                        [pair[1] for pair in pairs],
                        label=(
                            f"{result.method}, gamma={case.gamma:g}, "
                            f"{result.status.value}"
                        ),
                    )
        axis.set(
            title=f"CG vs PCG true residuals ({nx} x {ny})",
            xlabel="Iteration",
            ylabel=r"True $||r_k||_2 / ||r_0||_2$",
        )
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize=8)
        paths.append(
            _save(
                figure,
                directory / f"heat_cg_pcg_residuals_nx{nx}_ny{ny}.png",
            )
        )

    for attribute, filename, ylabel in (
        ("iterations", "heat_cg_pcg_iterations.png", "Iterations"),
        ("elapsed_seconds", "heat_cg_pcg_runtime.png", "Runtime (seconds)"),
    ):
        figure, axis = plt.subplots(figsize=(7.5, 4.8))
        for grid in study.grids:
            for method in ("cg", "pcg"):
                runs = [
                    (case, case.cg if method == "cg" else case.pcg)
                    for case in study.cases
                    if case.grid == grid
                ]
                converged = [item for item in runs if item[1].result.converged]
                failed = [item for item in runs if not item[1].result.converged]
                label = f"{method}, {grid[0]}x{grid[1]}"
                if converged:
                    axis.plot(
                        [case.gamma for case, _run in converged],
                        [
                            getattr(
                                run.result if attribute == "iterations" else run,
                                attribute,
                            )
                            for _case, run in converged
                        ],
                        marker="o",
                        label=label,
                    )
                if failed:
                    axis.scatter(
                        [case.gamma for case, _run in failed],
                        [
                            getattr(
                                run.result if attribute == "iterations" else run,
                                attribute,
                            )
                            for _case, run in failed
                        ],
                        marker="x",
                        label=f"{label}, failed",
                    )
        axis.set_xscale("log")
        axis.set(
            title=f"CG vs PCG {ylabel.lower()} by conductivity contrast",
            xlabel="gamma",
            ylabel=ylabel,
        )
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize=8)
        paths.append(_save(figure, directory / filename))

    representative = max(
        study.grids, key=lambda grid: (grid[0] - 2) * (grid[1] - 2)
    )
    cases = [case for case in study.cases if case.grid == representative]
    if len(cases) == 1:
        paths.append(_save_cg_pcg_single_maps(cases[0], directory))
    else:
        baseline = next(
            (case for case in cases if case.gamma == 1.0),
            min(cases, key=lambda case: case.gamma),
        )
        contrast = max(cases, key=lambda case: case.gamma)
        paths.append(_save_cg_pcg_maps(baseline, contrast, directory))
    return tuple(paths)


def _case_display_field(case: CGPCGCase) -> tuple[np.ndarray, str]:
    if case.pcg.result.converged:
        return case.pcg.result.field, "pcg"
    if case.cg.result.converged:
        return case.cg.result.field, "cg"
    return case.pcg.result.field, f"pcg ({case.pcg.result.status.value})"


def _temperature_scale(*fields: np.ndarray) -> Normalize:
    vmin = min(float(field.min()) for field in fields)
    vmax = max(float(field.max()) for field in fields)
    return Normalize(vmin, vmax)


def _signed_scale(values: np.ndarray) -> Normalize:
    bound = float(np.max(np.abs(values))) or 1.0
    return Normalize(-bound, bound)


def _save_cg_pcg_maps(
    baseline: CGPCGCase, contrast: CGPCGCase, directory: Path
) -> Path:
    baseline_field, baseline_method = _case_display_field(baseline)
    contrast_field, contrast_method = _case_display_field(contrast)
    temperature_scale = _temperature_scale(baseline_field, contrast_field)
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for axis, field, case, method in (
        (axes[0, 0], baseline_field, baseline, baseline_method),
        (axes[0, 1], contrast_field, contrast, contrast_method),
    ):
        temperature = _plot_nodal_field(
            axis, case.problem, field, cmap="inferno", norm=temperature_scale
        )
        axis.set(title=f"T, gamma={case.gamma:g}, {method}", xlabel="x", ylabel="y")
    figure.colorbar(temperature, ax=axes[0, :2], label="Temperature")
    axes[0, 2].axis("off")
    conductivities = [case.problem.conductivity_values for case in (baseline, contrast)]
    material_scale = LogNorm(
        min(float(values.min()) for values in conductivities),
        max(float(values.max()) for values in conductivities),
    )
    for axis, case, values in zip(axes[1, :2], (baseline, contrast), conductivities):
        material = _plot_nodal_field(
            axis, case.problem, values, cmap="viridis", norm=material_scale
        )
        axis.set(title=f"Material, gamma={case.gamma:g}", xlabel="x", ylabel="y")
    figure.colorbar(material, ax=axes[1, :2], label="Conductivity (log scale)")
    difference = contrast_field - baseline_field
    difference_image = _plot_nodal_field(
        axes[1, 2], baseline.problem, difference,
        cmap="coolwarm", norm=_signed_scale(difference),
    )
    figure.colorbar(difference_image, ax=axes[1, 2], label="Temperature difference")
    axes[1, 2].set(
        title=f"T(gamma={contrast.gamma:g}) - T(gamma={baseline.gamma:g})",
        xlabel="x",
        ylabel="y",
    )
    nx, ny = baseline.grid
    return _save(figure, directory / f"heat_cg_pcg_maps_nx{nx}_ny{ny}.png")


def _save_cg_pcg_single_maps(case: CGPCGCase, directory: Path) -> Path:
    field, method = _case_display_field(case)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    temperature = _plot_nodal_field(
        axes[0], case.problem, field, cmap="inferno"
    )
    figure.colorbar(temperature, ax=axes[0], label="Temperature")
    axes[0].set(
        title=f"T, gamma={case.gamma:g}, {method}", xlabel="x", ylabel="y"
    )
    material = _plot_nodal_field(
        axes[1], case.problem, case.problem.conductivity_values, cmap="viridis"
    )
    figure.colorbar(material, ax=axes[1], label="Conductivity")
    axes[1].set(title=f"Material, gamma={case.gamma:g}", xlabel="x", ylabel="y")
    nx, ny = case.grid
    return _save(figure, directory / f"heat_cg_pcg_maps_nx{nx}_ny{ny}.png")


def _save_multigrid_plots(
    study: MultigridStudy, directory: Path
) -> tuple[Path, ...]:
    return (
        _save_multigrid_residual_snapshots(study, directory),
        _save_multigrid_convergence(study, directory),
        _save_multigrid_temperatures(study, directory),
    )


def _save_multigrid_residual_snapshots(
    study: MultigridStudy, directory: Path
) -> Path:
    snapshots = {
        (snapshot.method, snapshot.iteration): snapshot
        for snapshot in study.snapshots
    }
    magnitudes = np.abs([snapshot.residual for snapshot in study.snapshots])
    bound = float(magnitudes.max(initial=0.0)) or 1.0
    smallest = float(magnitudes[magnitudes > 0].min(initial=bound))
    if smallest < bound / 1e4:
        scale = SymLogNorm(max(smallest, bound * 1e-12), vmin=-bound, vmax=bound)
        scale_label = "Signed residual b − A T (symlog)"
    else:
        scale = Normalize(-bound, bound)
        scale_label = "Signed residual b − A T"
    figure, axes = plt.subplots(
        2,
        len(study.snapshot_steps),
        figsize=(4.0 * len(study.snapshot_steps), 7.0),
        squeeze=False,
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    image = None
    for row, (method, method_label) in enumerate(
        (("gauss_seidel", "GS sweep"), ("multigrid", "V-cycle"))
    ):
        for column, iteration in enumerate(study.snapshot_steps):
            axis = axes[row, column]
            snapshot = snapshots.get((method, iteration))
            if snapshot is None:
                axis.set_axis_off()
                continue
            image = _plot_nodal_field(
                axis,
                study.problem,
                snapshot.residual,
                interior=True,
                cmap="coolwarm",
                norm=scale,
            )
            axis.set(
                title=f"{method_label} {iteration}",
                xlabel="x",
                ylabel="y",
            )
    if image is not None:
        figure.colorbar(
            image,
            ax=axes.ravel().tolist(),
            label=scale_label,
            shrink=0.9,
        )
    figure.suptitle("Algebraic residual snapshots")
    return _save(figure, directory / "heat_multigrid_residual_snapshots.png")


def _save_multigrid_convergence(
    study: MultigridStudy, directory: Path
) -> Path:
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    series = (
        ("cumulative_work_fge", "Work (fine-grid equivalents)"),
        ("elapsed_seconds", "Elapsed time (s, first timed solve)"),
        ("iteration", "GS sweeps / MG V-cycles"),
    )
    for run, label in (
        (study.gauss_seidel, "Gauss-Seidel (sweeps)"),
        (study.multigrid, "Multigrid (V-cycles)"),
    ):
        for axis, (attribute, _) in zip(axes, series):
            _plot_residual_trace(axis, run.trace, attribute, run.result, label)
    for axis, (_, xlabel) in zip(axes, series):
        axis.set_xlabel(xlabel)
        axis.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel(r"True $\|r_k\|_2 / \|r_0\|_2$")
    axes[0].set_xscale("log")
    _use_time_scale(axes[1])
    _use_nonnegative_symlog(axes[2], linthresh=1)
    axes[0].legend(fontsize=8)
    figure.suptitle(
        "Gauss-Seidel vs multigrid: residual by work, time and step count\n"
        "Open markers: initial residual at step 0; log y omits zero/nonfinite values"
    )
    return _save(figure, directory / "heat_multigrid_convergence.png")


def _save_multigrid_temperatures(
    study: MultigridStudy, directory: Path
) -> Path:
    gs_field = study.gauss_seidel.result.field
    mg_field = study.multigrid.result.field
    temperature_scale = _temperature_scale(gs_field, mg_field)

    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for axis, field, title in (
        (
            axes[0],
            gs_field,
            f"Gauss-Seidel ({study.gauss_seidel.result.status.value})",
        ),
        (
            axes[1],
            mg_field,
            f"Multigrid ({study.multigrid.result.status.value})",
        ),
    ):
        temperature = _plot_nodal_field(
            axis,
            study.problem,
            field,
            cmap="inferno",
            norm=temperature_scale,
        )
        axis.set(title=title, xlabel="x", ylabel="y")
    figure.colorbar(temperature, ax=axes[:2], label="Temperature", shrink=0.85)
    if study.max_temperature_difference is None:
        axes[2].text(
            0.5,
            0.5,
            "Difference unavailable\n(run did not converge)",
            ha="center",
            va="center",
            transform=axes[2].transAxes,
        )
        axes[2].set_axis_off()
    else:
        difference = mg_field - gs_field
        difference_image = _plot_nodal_field(
            axes[2],
            study.problem,
            difference,
            cmap="coolwarm",
            norm=_signed_scale(difference),
        )
        figure.colorbar(
            difference_image,
            ax=axes[2],
            label="Temperature difference",
            shrink=0.85,
        )
        axes[2].set(
            title="Multigrid - Gauss-Seidel", xlabel="x", ylabel="y"
        )
    return _save(figure, directory / "heat_multigrid_temperatures.png")


def _plot_residual_trace(axis, points, attribute, result, label):
    x = np.array([getattr(point, attribute) for point in points])
    residuals = np.array([point.relative_residual_l2 for point in points])
    visible = np.isfinite(x) & np.isfinite(residuals) & (residuals > 0)
    initial = [i for i, point in enumerate(points) if point.iteration == 0]
    if initial and residuals[initial[0]] == 0:
        label += "; exact start (r₀ = 0)"
    # PCG and CG can coincide on the constant-conductivity problem.
    linestyle = ":" if result.method == "pcg" else "-"
    axis.semilogy(
        x,
        np.where(visible, residuals, np.nan),
        linestyle=linestyle if result.converged else "--",
        marker="o",
        markerfacecolor="none",
        markevery=initial,
        label=f"{label} ({result.status.value})",
    )


def _use_nonnegative_symlog(axis: plt.Axes, *, linthresh: float) -> None:
    # Keep zero visible and pad both ends in plot coordinates.
    axis.set_xscale("symlog", linthresh=linthresh)
    scale = axis.xaxis.get_transform()
    right = scale.transform(max(linthresh, axis.dataLim.xmax))
    axis.set_xlim(scale.inverted().transform([-0.04 * right, 1.04 * right]))


def _use_time_scale(axis: plt.Axes) -> None:
    if axis.dataLim.xmin > 0:
        axis.set_xscale("log")
    else:
        _use_nonnegative_symlog(axis, linthresh=1e-4)


def _save_all_solver_comparison_plots(
    study: AllSolverComparisonStudy, directory: Path
) -> tuple[Path, ...]:
    figure, axis = plt.subplots(figsize=(8, 5.5))
    for run in study.runs:
        result = run.result
        _plot_residual_trace(axis, result.history, "iteration", result, result.method)
    _use_nonnegative_symlog(axis, linthresh=1)
    axis.set(
        title="All-solver true relative-L2 histories\n"
        "Open markers: initial residual at step 0; log y omits zero/nonfinite values",
        xlabel="Method-specific steps (sweeps / Krylov iterations / V-cycles)",
        ylabel=r"True $\|r_k\|_2 / \|r_0\|_2$",
    )
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(fontsize=8)
    history_path = _save(
        figure, directory / "heat_all_solver_residual_histories.png"
    )

    labels = []
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for index, run in enumerate(study.runs):
        result = run.result
        method = result.method
        if method == "multigrid":
            unit = "V-cycles"
        elif method in ("cg", "pcg", "bicgstab"):
            unit = "Krylov iterations"
        else:
            unit = "sweeps"
        labels.append(f"{method} ({unit})\n{result.status.value}")
        marker, color = ("o", "tab:blue") if result.converged else ("x", "tab:red")
        axes[0].plot(run.median_elapsed_seconds, index, marker=marker, color=color)
        axes[1].plot(result.iterations, index, marker=marker, color=color)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].invert_yaxis()
    _use_time_scale(axes[0])
    _use_nonnegative_symlog(axes[1], linthresh=1)
    axes[0].set_xlabel("Median wall time to recorded status (s)")
    axes[1].set_xlabel("Step count (units listed at left)")
    for axis in axes:
        axis.grid(True, axis="x", which="both", alpha=0.3)
        axis.margins(y=0.08)
    figure.suptitle(
        "All-solver runtime and step counts\n"
        "Circles: converged · Crosses: stopped without convergence"
    )
    performance_path = _save(
        figure, directory / "heat_all_solver_runtime_iterations.png"
    )
    return history_path, performance_path


def _save(figure: plt.Figure, path: Path) -> Path:
    try:
        if figure.get_layout_engine() is None:
            figure.tight_layout()
        figure.savefig(path, dpi=180)
    finally:
        plt.close(figure)
    return path
