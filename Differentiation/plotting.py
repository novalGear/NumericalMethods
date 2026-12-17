from collections.abc import Sequence
import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt

from .diff_engine import DifferentiationResult
from .reporting import THEORETICAL_ORDERS


DEFAULT_PLOT_DIR = Path(__file__).resolve().parent / "plots"
logger = logging.getLogger(__name__)


def _plot_reference_slopes(axis) -> None:
    # Normalize the leading-term model at a reference step h_* in the
    # asymptotic regime, where the model error is E_* = C_T (h_*)^p.
    for order, color in zip(sorted(set(THEORETICAL_ORDERS.values())), ("C0", "C2", "C3", "C4")):
        axis.loglog([0.25, 1], [0.25**order, 1], "--", color=color)
        axis.text(0.23, 0.25**order, f"$O(h^{order})$", ha="right", va="center", color=color)
    axis.set(xlim=(0.12, 1.08), ylim=(4e-5, 2), xlabel=r"$h/h_*$", ylabel=r"$E/E_*$",
             title="Asymptotic slopes")
    axis.set_xticks([0.25, 0.5, 1], ["1/4", "1/2", "1"])
    axis.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
    axis.grid(which="major", linestyle=":", alpha=0.5)


def save_error_plots(
    results: Sequence[DifferentiationResult],
    output_dir: Path | str = DEFAULT_PLOT_DIR,
) -> tuple[Path, ...]:
    """Save one log-log error figure per function in PNG and PDF formats."""
    if not results:
        raise ValueError("results must not be empty")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    results_by_function: dict[str, list[DifferentiationResult]] = {}
    for result in results:
        results_by_function.setdefault(result.function_name, []).append(result)

    saved_paths: list[Path] = []
    for function_index, (function_name, function_results) in enumerate(
        results_by_function.items(),
        start=1,
    ):
        x_values = {result.x for result in function_results}
        if len(x_values) != 1:
            raise ValueError(
                f"function [{function_name}] has results for multiple x values"
            )
        x = x_values.pop()

        results_by_method: dict[str, list[DifferentiationResult]] = {}
        for result in function_results:
            results_by_method.setdefault(result.method_name, []).append(result)

        figure, (axis, reference_axis) = plt.subplots(
            ncols=2, figsize=(9, 4.7), width_ratios=(3.5, 1.35), layout="constrained",
        )
        omitted_zero_count = 0
        try:
            markers = ("o", "x", "^", "s", "D")
            for index, (method_name, method_results) in enumerate(results_by_method.items()):
                ordered_results = sorted(method_results, key=lambda result: result.h)
                if any(
                    not math.isfinite(result.abs_error)
                    for result in ordered_results
                ):
                    raise ValueError(
                        f"method [{method_name}] for function [{function_name}] "
                        "contains a non-finite error"
                    )
                # NaNs break the line across omitted samples; retain every x value.
                errors = [row.abs_error if row.abs_error > 0 else math.nan for row in ordered_results]
                omitted_zero_count += sum(row.abs_error == 0 for row in ordered_results)

                axis.plot(
                    [result.h for result in ordered_results],
                    errors,
                    marker=markers[index % len(markers)],
                    markersize=4,
                    markerfacecolor="none",
                    linewidth=1.2,
                    label=f"${method_name}$" if method_name in THEORETICAL_ORDERS else method_name,
                )

            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xlabel(f"Step $h$\nZero-error samples omitted: {omitted_zero_count}")
            axis.set_ylabel(r"Absolute derivative error $E(h)$")
            figure.suptitle(f"Differentiation error for {function_name} at $x_0 = {x}$")
            axis.grid(which="major", linestyle=":", alpha=0.5)
            axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=5, frameon=False)
            _plot_reference_slopes(reference_axis)

            if omitted_zero_count:
                logger.info(
                    "Omitted %d zero-error points from log plot for [%s]",
                    omitted_zero_count,
                    function_name,
                )
            file_stem = f"diff_f{function_index:02d}"
            for suffix in ("png", "pdf"):
                output_path = destination / f"{file_stem}.{suffix}"
                figure.savefig(output_path, dpi=150)
                saved_paths.append(output_path)
        finally:
            plt.close(figure)

    return tuple(saved_paths)
