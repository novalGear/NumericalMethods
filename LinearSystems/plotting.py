import logging
from os import PathLike
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .model import ExperimentResults, SolverStatus, SorScanPoint


LOGGER = logging.getLogger(__name__)

_HISTORY_STYLES = (
    ("o", "-"),
    ("s", "--"),
    ("^", "-."),
    ("D", ":"),
    ("v", "-"),
    ("P", "--"),
    ("X", "-."),
)


def save_experiment_plots(
    results: ExperimentResults,
    output_dir: str | PathLike[str],
) -> tuple[Path, ...]:
    """Save the two required linear-system figures as PNG and PDF files."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    history_results = tuple(
        solver_result
        for solver_result in results.solver_results
        if solver_result.history
    )
    if len(history_results) != 7:
        raise ValueError(
            "expected histories for exactly seven iterative methods, "
            f"got {len(history_results)}"
        )

    output_paths: list[Path] = []

    figure, axis = plt.subplots(figsize=(9, 6))
    try:
        omitted_zero_count = 0
        omitted_invalid_count = 0
        for solver_result, (marker, linestyle) in zip(
            history_results, _HISTORY_STYLES, strict=True
        ):
            iterations = np.fromiter(
                (point.iteration for point in solver_result.history), dtype=np.int64
            )
            residuals = np.fromiter(
                (point.residual_rel for point in solver_result.history),
                dtype=np.float64,
            )
            plottable = np.isfinite(residuals) & (residuals > 0.0)
            zero_count = int(np.count_nonzero(residuals == 0.0))
            invalid_count = int(np.count_nonzero(~np.isfinite(residuals) | (residuals < 0.0)))
            if zero_count:
                omitted_zero_count += zero_count
                LOGGER.warning(
                    "Omitted %d exact zero residual(s) from log plot for %s",
                    zero_count,
                    solver_result.method,
                )
            if invalid_count:
                omitted_invalid_count += invalid_count
                LOGGER.warning(
                    "Omitted %d invalid residual(s) from log plot for %s",
                    invalid_count,
                    solver_result.method,
                )

            label = solver_result.method
            if solver_result.omega is not None:
                label = f"{label} (omega={solver_result.omega:g})"
            axis.semilogy(
                iterations,
                np.where(plottable, residuals, np.nan),
                marker=marker,
                linestyle=linestyle,
                markersize=4,
                label=label,
            )

        if omitted_zero_count or omitted_invalid_count:
            axis.text(
                0.01,
                0.01,
                f"Omitted residuals: {omitted_zero_count} zero, "
                f"{omitted_invalid_count} invalid",
                transform=axis.transAxes,
                fontsize=8,
                verticalalignment="bottom",
            )

        if np.isfinite(results.threshold_relative) and results.threshold_relative > 0.0:
            axis.axhline(
                results.threshold_relative,
                color="black",
                linestyle=":",
                linewidth=1.4,
                label=f"Threshold: {results.threshold_relative:.7g}",
            )
        else:
            LOGGER.warning(
                "Did not plot nonpositive or nonfinite relative threshold %r on log axis",
                results.threshold_relative,
            )

        axis.set_xlabel("Iteration, k")
        axis.set_ylabel("Relative true residual")
        axis.set_title(
            f"Iterative solver residuals (variant {results.system.variant}, "
            f"N={results.system.size})"
        )
        axis.grid(True, which="both", alpha=0.3)
        axis.legend()
        figure.tight_layout()
        output_paths.extend(
            _save_figure(figure, directory / "slau_residual_vs_iteration")
        )
    finally:
        plt.close(figure)

    scan = tuple(sorted(results.sor_scan, key=lambda point: point.omega))
    near_one = tuple(point for point in scan if 0.95 <= point.omega <= 1.05)
    show_detail = 1 < len(near_one) < len(scan)
    figure, axes = plt.subplots(
        ncols=2 if show_detail else 1, figsize=(9, 4.5), squeeze=False,
        layout="constrained",
    )
    try:
        figure.suptitle(
            f"SOR scan (variant {results.system.variant}, N={results.system.size}, "
            f"relative residual threshold {results.threshold_relative:.7g})"
        )
        overall = axes[0, 0]
        _plot_sor_scan(overall, scan, results.best_sor_omegas)
        overall.set_title("All tested values")
        overall.set_ylabel("Sweeps to convergence")
        overall.legend(loc="best")
        if show_detail:
            detail = axes[0, 1]
            _plot_sor_scan(detail, near_one, results.best_sor_omegas)
            detail.set_title(r"Detail: $0.95 \leq \omega \leq 1.05$")
            detail.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        output_paths.extend(
            _save_figure(figure, directory / "slau_sor_iterations_vs_omega")
        )
    finally:
        plt.close(figure)

    return tuple(output_paths)


def _plot_sor_scan(
    axis: plt.Axes, scan: tuple[SorScanPoint, ...], best_omegas: tuple[float, ...],
) -> None:
    omegas = [point.omega for point in scan]
    sweeps = np.full(len(scan), np.nan)
    failed_by_status: dict[str, list[float]] = {}
    for index, point in enumerate(scan):
        if point.status is SolverStatus.CONVERGED and point.iterations is not None:
            sweeps[index] = point.iterations
        else:
            failed_by_status.setdefault(point.status.value, []).append(point.omega)

    axis.plot(omegas, sweeps, "o-", markersize=3, label="Converged")
    if min(omegas) <= 1.0 <= max(omegas):
        axis.axvline(1.0, color="gray", linestyle=":", label=r"Gauss–Seidel ($\omega=1$)")
    best = [index for index, omega in enumerate(omegas) if omega in best_omegas]
    axis.scatter(
        [omegas[index] for index in best], sweeps[best],
        facecolors="none", edgecolors="tab:red", s=65, zorder=3,
        label="Fewest sweeps (ties marked)",
    )
    for status, failed_omegas in failed_by_status.items():
        axis.scatter(
            failed_omegas, np.full(len(failed_omegas), 0.98),
            transform=axis.get_xaxis_transform(), marker="x", s=55,
            label=f"{status} (top edge)",
        )
    axis.set_xlabel(r"Relaxation parameter, $\omega$")
    axis.grid(True, alpha=0.3)


def _save_figure(figure: plt.Figure, path_without_suffix: Path) -> tuple[Path, Path]:
    png_path = path_without_suffix.with_suffix(".png")
    pdf_path = path_without_suffix.with_suffix(".pdf")
    figure.savefig(png_path, dpi=200)
    figure.savefig(pdf_path)
    return png_path, pdf_path
