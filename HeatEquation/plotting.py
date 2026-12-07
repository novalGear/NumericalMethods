from os import PathLike
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm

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
from .model import SolverResult, SolverStatus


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
    extent = (0, comparison.problem.lx, 0, comparison.problem.ly)
    figure, axis = plt.subplots(figsize=(7, 5))
    image = axis.imshow(
        result.field, origin="lower", extent=extent, aspect="auto", cmap="inferno"
    )
    figure.colorbar(image, ax=axis, label="Temperature")
    axis.set(title="Temperature field", xlabel="x", ylabel="y")
    paths.append(_save(figure, directory / "heat_field.png"))

    figure, axis = plt.subplots(figsize=(7, 5))
    contours = axis.contour(
        comparison.problem.x, comparison.problem.y, result.field, levels=12
    )
    axis.clabel(contours, inline=True, fontsize=8)
    axis.set(title="Temperature isotherms", xlabel="x", ylabel="y")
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
    axis.plot(
        [point.h for point in ordered],
        [point.observed_order for point in ordered],
        marker="o",
    )
    axis.axhline(2.0, color="gray", linestyle="--")
    axis.set(title="Ordinary observed grid order", xlabel="h", ylabel="Order p")
    axis.grid(True, alpha=0.3)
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
        image = axis.pcolormesh(
            problem.x,
            problem.y,
            snapshot.field,
            shading="nearest",
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
        )
        figure.colorbar(image, ax=axis, label="Temperature")
        axis.set(
            title=f"Temperature field ({details})",
            xlabel="x",
            ylabel="y",
            xlim=(0, problem.lx),
            ylim=(0, problem.ly),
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


def _save_cg_pcg_maps(
    baseline: CGPCGCase, contrast: CGPCGCase, directory: Path
) -> Path:
    baseline_field, baseline_method = _case_display_field(baseline)
    contrast_field, contrast_method = _case_display_field(contrast)
    vmin = min(float(baseline_field.min()), float(contrast_field.min()))
    vmax = max(float(baseline_field.max()), float(contrast_field.max()))
    extent = (0.0, baseline.problem.lx, 0.0, baseline.problem.ly)
    figure, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for axis, field, case, method in (
        (axes[0, 0], baseline_field, baseline, baseline_method),
        (axes[0, 1], contrast_field, contrast, contrast_method),
    ):
        image = axis.imshow(
            field,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
        )
        axis.set(title=f"T, gamma={case.gamma:g}, {method}", xlabel="x", ylabel="y")
    figure.colorbar(image, ax=axes[0, 0], label="Temperature")
    figure.colorbar(image, ax=axes[0, 1], label="Temperature")
    axes[0, 2].axis("off")
    for axis, case in ((axes[1, 0], baseline), (axes[1, 1], contrast)):
        material = axis.imshow(
            case.problem.conductivity_values,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap="viridis",
        )
        figure.colorbar(material, ax=axis, label="Conductivity")
        axis.set(title=f"Material, gamma={case.gamma:g}", xlabel="x", ylabel="y")
    difference = contrast_field - baseline_field
    bound = float(np.max(np.abs(difference)))
    if bound == 0.0:
        bound = 1.0
    difference_image = axes[1, 2].imshow(
        difference,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="coolwarm",
        vmin=-bound,
        vmax=bound,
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
    extent = (0.0, case.problem.lx, 0.0, case.problem.ly)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    temperature = axes[0].imshow(
        field,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="inferno",
    )
    figure.colorbar(temperature, ax=axes[0], label="Temperature")
    axes[0].set(
        title=f"T, gamma={case.gamma:g}, {method}", xlabel="x", ylabel="y"
    )
    material = axes[1].imshow(
        case.problem.conductivity_values,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="viridis",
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
    bound = max(
        (float(np.max(np.abs(snapshot.residual))) for snapshot in study.snapshots),
        default=0.0,
    )
    if bound == 0.0:
        bound = 1.0
    nonzero = [
        float(value)
        for snapshot in study.snapshots
        for value in np.abs(snapshot.residual).ravel()
        if value > 0.0 and np.isfinite(value)
    ]
    smallest = min(nonzero, default=bound)
    if bound / smallest > 1e4:
        color_scale = {
            "norm": SymLogNorm(
                linthresh=max(smallest, bound * 1e-12),
                vmin=-bound,
                vmax=bound,
            )
        }
    else:
        color_scale = {"vmin": -bound, "vmax": bound}
    figure, axes = plt.subplots(
        2,
        len(study.snapshot_steps),
        figsize=(4.0 * len(study.snapshot_steps), 7.0),
        squeeze=False,
        sharex=True,
        sharey=True,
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
            image = axis.pcolormesh(
                study.problem.x[1:-1],
                study.problem.y[1:-1],
                snapshot.residual,
                shading="nearest",
                cmap="coolwarm",
                **color_scale,
            )
            axis.set(
                title=f"{method_label} {iteration}",
                xlabel="x",
                ylabel="y",
                xlim=(0.0, study.problem.lx),
                ylim=(0.0, study.problem.ly),
            )
            axis.set_aspect("equal", adjustable="box")
    if image is not None:
        figure.colorbar(
            image,
            ax=axes.ravel().tolist(),
            label="Signed algebraic residual",
            shrink=0.9,
        )
    figure.suptitle("Algebraic residual snapshots")
    return _save(figure, directory / "heat_multigrid_residual_snapshots.png")


def _save_multigrid_convergence(
    study: MultigridStudy, directory: Path
) -> Path:
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    series = (
        ("iteration", "Algorithmic iteration"),
        ("elapsed_seconds", "Elapsed time (seconds)"),
        ("cumulative_work_fge", "Work (fine-grid equivalents)"),
    )
    for run, label in (
        (study.gauss_seidel, "Gauss-Seidel (sweeps)"),
        (study.multigrid, "Multigrid (V-cycles)"),
    ):
        for axis, (attribute, xlabel) in zip(axes, series):
            points = [
                point
                for point in run.trace
                if np.isfinite(getattr(point, attribute))
                and np.isfinite(point.relative_residual_l2)
                and point.relative_residual_l2 > 0.0
            ]
            if points:
                axis.semilogy(
                    [getattr(point, attribute) for point in points],
                    [point.relative_residual_l2 for point in points],
                    label=label,
                )
            axis.set(
                xlabel=xlabel,
                ylabel=r"Relative residual $||r_k||_2 / ||r_0||_2$",
            )
            axis.grid(True, which="both", alpha=0.3)
    axes[0].legend()
    figure.suptitle(
        "Solve-to-status residual convergence (time from first timed run)"
    )
    return _save(figure, directory / "heat_multigrid_convergence.png")


def _save_multigrid_temperatures(
    study: MultigridStudy, directory: Path
) -> Path:
    gs_field = study.gauss_seidel.result.field
    mg_field = study.multigrid.result.field
    vmin = min(float(np.min(gs_field)), float(np.min(mg_field)))
    vmax = max(float(np.max(gs_field)), float(np.max(mg_field)))
    difference = mg_field - gs_field
    difference_bound = float(np.max(np.abs(difference)))
    if difference_bound == 0.0:
        difference_bound = 1.0

    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    temperature = None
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
        temperature = axis.pcolormesh(
            study.problem.x,
            study.problem.y,
            field,
            shading="nearest",
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
        )
        axis.set(title=title, xlabel="x", ylabel="y")
        axis.set_aspect("equal", adjustable="box")
    if temperature is not None:
        figure.colorbar(
            temperature, ax=axes[:2].tolist(), label="Temperature", shrink=0.85
        )
    if study.max_temperature_difference is None:
        axes[2].text(
            0.5,
            0.5,
            "Difference unavailable\n(run did not converge)",
            ha="center",
            va="center",
            transform=axes[2].transAxes,
        )
        axes[2].set(title="Temperature difference", xlabel="x", ylabel="y")
    else:
        difference_image = axes[2].pcolormesh(
            study.problem.x,
            study.problem.y,
            difference,
            shading="nearest",
            cmap="coolwarm",
            vmin=-difference_bound,
            vmax=difference_bound,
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
    axes[2].set_aspect("equal", adjustable="box")
    return _save(figure, directory / "heat_multigrid_temperatures.png")


def _save_all_solver_comparison_plots(
    study: AllSolverComparisonStudy, directory: Path
) -> tuple[Path, ...]:
    figure, axis = plt.subplots(figsize=(8, 5))
    for run in study.runs:
        result = run.result
        points = [
            point
            for point in result.history
            if np.isfinite(point.relative_residual_l2)
            and point.relative_residual_l2 > 0.0
        ]
        if points:
            axis.semilogy(
                [point.iteration for point in points],
                [point.relative_residual_l2 for point in points],
                linestyle="-" if result.converged else "--",
                label=f"{result.method} ({result.status.value})",
            )
        else:
            axis.plot(
                [],
                [],
                linestyle="-" if result.converged else "--",
                label=f"{result.method} ({result.status.value}; no finite history)",
            )
    axis.set(
        title="All-solver true relative-L2 histories",
        xlabel="Method-specific algorithmic iteration",
        ylabel=r"True $||r_k||_2 / ||r_0||_2$",
    )
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(fontsize=8)
    history_path = _save(
        figure, directory / "heat_all_solver_residual_histories.png"
    )

    methods = [run.result.method for run in study.runs]
    positions = np.arange(len(study.runs))
    colors = [f"C{index % 10}" for index in range(len(study.runs))]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for axis, values, xlabel in (
        (
            axes[0],
            [run.median_elapsed_seconds for run in study.runs],
            "Median elapsed runtime (seconds)",
        ),
        (
            axes[1],
            [run.result.iterations for run in study.runs],
            "Method-specific algorithmic iterations",
        ),
    ):
        bars = axis.barh(positions, values, color=colors, alpha=0.8)
        for bar, run in zip(bars, study.runs):
            if not run.result.converged:
                bar.set_hatch("//")
                bar.set_edgecolor("black")
            axis.annotate(
                run.result.status.value,
                (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )
        axis.set_xlabel(xlabel)
        axis.grid(True, axis="x", alpha=0.3)
        axis.margins(x=0.18)
    axes[0].set_yticks(positions, methods)
    axes[0].invert_yaxis()
    figure.suptitle(
        "Median runtime and method-specific iteration counts\n"
        "Hatched nonconverged bars are stopped runs, not time-to-solution"
    )
    performance_path = _save(
        figure, directory / "heat_all_solver_runtime_iterations.png"
    )
    return history_path, performance_path


def _save(figure: plt.Figure, path: Path) -> Path:
    try:
        figure.tight_layout()
        figure.savefig(path, dpi=180)
    finally:
        plt.close(figure)
    return path
