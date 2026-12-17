"""Export study tables and headless 300 dpi PNG figures."""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, fields
from pathlib import Path
from typing import TypeVar, cast

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .experiments import Configuration, Curve, ForecastRow, HorizonSummaryRow, InterpolationRow, Study
from .population import Observation, PopulationData


_COLORS = ("#0072b2", "#e69f00", "#009e73", "#d55e00", "#cc79a7", "#56b4e9", "#555555", "#826120")
_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<")
_OPTIONAL_MODERN_STEMS = ("modern_forecasts", "modern_horizon_forecasts", "modern_horizon_summary")
_MODERN_FIGURE = "modern_boundary_forecast"
_Row = TypeVar("_Row", bound=Configuration)


def _series(rows: tuple[_Row, ...]) -> dict[str, list[_Row]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.label].append(row)
    return grouped


def _save(figure: Figure, directory: Path, stem: str) -> None:
    FigureCanvasAgg(figure)
    figure.savefig(directory / f"{stem}.png", dpi=300)


def _format_axes(ax: Axes, *, title: str, xlabel: str, ylabel: str) -> None:
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)


def _legend(ax: Axes, **kwargs) -> None:
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9, **kwargs)


def _plot_fits(
    ax: Axes, curves: tuple[Curve, ...], history: tuple[Observation, ...], control: Observation,
    *, start: int, ticks: Sequence[int], title: str, control_label: str = "Control census",
) -> None:
    cutoff = history[-1].year
    for i, curve in enumerate(curves):
        color = _COLORS[i]
        training = [(year, value) for year, value in zip(curve.training_years, curve.training_values_millions)
                    if year >= start]
        years, values = zip(*training)
        ax.plot(years, values, color=color, label=curve.label)
        # Alternate dash lengths to distinguish continuations with almost equal values.
        ax.plot(curve.forecast_years, curve.forecast_values_millions, color=color,
                linestyle=(0, (5, 2)) if i % 2 == 0 else (0, (2, 2)))
    training_nodes = [node for node in history if node.year >= start]
    ax.scatter([node.year for node in training_nodes], [node.population / 1e6 for node in training_nodes],
               marker="o", facecolors="white", edgecolors="black", label="Training census", zorder=4)
    ax.scatter(control.year, control.population / 1e6, marker="*", s=125, color="black",
               label=control_label, zorder=5)
    ax.axvline(cutoff, color="0.45", linestyle=":", label=f"Training cutoff ({cutoff})")
    ax.set_xticks(ticks)
    _format_axes(ax, title=title, xlabel="Calendar year", ylabel="Population (million people)")


def _zoom_forecasts(
    ax: Axes, curves: tuple[Curve, ...], rows: tuple[ForecastRow, ...], last_node: Observation,
) -> None:
    non_newton = {row.label for row in rows if row.method != "newton"}
    values = [last_node.population / 1e6, rows[0].actual_millions]
    values.extend(value for curve in curves if curve.label in non_newton
                  for value in curve.forecast_values_millions)
    low, high = min(values), max(values)
    padding = max((high - low) * 0.05, 0.1)
    ax.set_ylim(low - padding, high + padding)


def _fit_legend(ax: Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    _legend(ax, handles=[*handles, Line2D([], [], color="0.3", linestyle="--")],
            labels=[*labels, "Dashed: forecast"])


def _fitted_curves(study: Study, data: PopulationData, *, zoom: bool) -> Figure:
    figure = Figure(figsize=(13.5 if zoom else 10.5, 5), layout="constrained")
    cutoff, target = data.history[-1].year, data.control.year
    fit_args = (study.curves, data.history, data.control)
    if zoom:
        full, detail = figure.subplots(1, 2)
        _plot_fits(full, *fit_args, start=cutoff - 10, ticks=range(cutoff - 10, target + 1, 5),
                   title="Near cutoff: full forecast spread")
        _plot_fits(detail, *fit_args, start=cutoff, ticks=range(cutoff, target + 1, 5),
                   title="Forecast close-up (Newton clipped)")
        _zoom_forecasts(detail, study.curves, cast(tuple[ForecastRow, ...], study.tables["primary_forecasts"]),
                        data.history[-1])
        legend_ax = detail
    else:
        legend_ax = figure.subplots()
        start = data.history[0].year
        _plot_fits(legend_ax, *fit_args, start=start, ticks=range(start, target + 1, 10),
                   title="U.S. census population fits")
    _fit_legend(legend_ax)
    return figure


def _modern_forecast(
    curves: tuple[Curve, ...], history: tuple[Observation, ...], control: Observation,
    rows: tuple[ForecastRow, ...],
) -> Figure:
    start, cutoff, target = history[0].year, history[-1].year, control.year
    figure = Figure(figsize=(13.5, 5), layout="constrained")
    full, detail = figure.subplots(1, 2)
    figure.suptitle(f"U.S. population: {start}–{cutoff} fit and {target} forecast")
    label = f"{target} published control"
    _plot_fits(full, curves, history, control, start=start, ticks=range(start + 10, cutoff + 1, 20),
               title="Full fit and forecast", control_label=label)
    tick_step = max(1, (target - cutoff + 4) // 5)
    _plot_fits(detail, curves, history, control, start=cutoff,
               ticks=(*range(cutoff, target, tick_step), target),
               title="Forecast close-up (Newton clipped)", control_label=label)
    _zoom_forecasts(detail, curves, rows, history[-1])
    _fit_legend(detail)
    return figure


def _interpolation_errors(rows: tuple[InterpolationRow, ...]) -> Figure:
    figure = Figure(figsize=(10.5, 5), layout="constrained")
    ax = figure.subplots()
    for i, (label, points) in enumerate(_series(rows).items()):
        points.sort(key=lambda row: row.target_year)
        ax.plot([row.target_year for row in points], [row.signed_error_millions for row in points],
                color=_COLORS[i], marker=_MARKERS[i], label=label, markersize=5)
    ax.axhline(0, color="0.45", linewidth=0.8)
    ax.set_xticks(sorted({row.target_year for row in rows}))
    _format_axes(ax, title="Interpolation errors at held-out interior census years",
                 xlabel="Held-out census year", ylabel="Signed error (million people)")
    _legend(ax)
    return figure


def _horizon_errors(rows: tuple[HorizonSummaryRow, ...]) -> Figure:
    figure = Figure(figsize=(10.5, 5), layout="constrained")
    ax = figure.subplots()
    ax.set_yscale("log", nonpositive="mask")
    for i, (label, points) in enumerate(_series(rows).items()):
        points.sort(key=lambda row: row.horizon_years)
        ax.plot([row.horizon_years for row in points], [_positive_or_nan(row.mae_millions) for row in points],
                color=_COLORS[i], marker=_MARKERS[i], label=label, markersize=5)
    # Every configuration is evaluated on the same cutoff/target pairs at each horizon.
    horizons, counts = zip(*sorted({(row.horizon_years, row.count) for row in rows}))
    ax.set_xticks(horizons, [f"{horizon}\n(n={count})" for horizon, count in zip(horizons, counts)])
    _format_axes(ax, title="Historical forecast error by horizon (targets through 2000)",
                 xlabel="Forecast horizon (years; n = retrospective forecasts per configuration)",
                 ylabel="MAE (million people, log scale)")
    _legend(ax)
    return figure


def _positive_or_nan(error: float | None) -> float:
    # Keep missing and zero observations as gaps rather than joining across them.
    return error if error is not None and error > 0 else float("nan")


def _node_count_errors(spacing: tuple[ForecastRow, ...], windows: tuple[ForecastRow, ...]) -> Figure:
    figure = Figure(figsize=(11.5, 5), layout="constrained")
    left, right = figure.subplots(1, 2, sharey=True)
    left.set_yscale("log", nonpositive="mask")
    figure.suptitle("2010 forecast error by training node count")
    for ax, rows, title in (
        (left, spacing, "Fixed interval: 1920–2000"),
        (right, windows, "Fixed spacing: 10 years"),
    ):
        for i, (label, series) in enumerate(_series(rows).items()):
            points = sorted(series, key=lambda row: row.training_count)
            ax.plot([row.training_count for row in points],
                    [_positive_or_nan(row.absolute_error_millions) for row in points],
                    color=_COLORS[i], marker=_MARKERS[i], label=label, markersize=5)
        ticks = sorted({row.training_count for row in rows})
        if ax is left:
            steps = {row.training_count: row.training_step_years for row in rows}
            ax.set_xticks(ticks, [f"{n}\n({steps[n]}-year step)" for n in ticks])
        else:
            ax.set_xticks(ticks)
        _format_axes(ax, title=title, xlabel="Training nodes",
                     ylabel="Absolute error (million people, log scale)" if ax is left else "")
    _legend(right)
    return figure


def write_artifacts(study: Study, data: PopulationData, output_dir: Path) -> None:
    """Write study tables and figures, including the modern plot when available."""
    table_dir = output_dir / "tables"
    figure_dir = output_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    for stem, rows in study.tables.items():
        with (table_dir / f"{stem}.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=[field.name for field in fields(rows[0])])
            writer.writeheader()
            writer.writerows(map(asdict, rows))

    _save(_fitted_curves(study, data, zoom=False), figure_dir, "fitted_curves")
    _save(_fitted_curves(study, data, zoom=True), figure_dir, "boundary_forecast")
    _save(_interpolation_errors(cast(tuple[InterpolationRow, ...], study.tables["interpolation_errors"])),
          figure_dir, "interpolation_errors")
    _save(_horizon_errors(cast(tuple[HorizonSummaryRow, ...], study.tables["horizon_summary"])),
          figure_dir, "horizon_errors")
    _save(_node_count_errors(
        cast(tuple[ForecastRow, ...], study.tables["spacing_forecasts"]),
        cast(tuple[ForecastRow, ...], study.tables["window_forecasts"]),
    ), figure_dir, "node_count_errors")
    if data.modern_control is not None and study.modern_curves:
        _save(_modern_forecast(study.modern_curves, data.modern_history, data.modern_control,
                              cast(tuple[ForecastRow, ...], study.tables["modern_forecasts"])),
              figure_dir, _MODERN_FIGURE)
    else:
        (figure_dir / f"{_MODERN_FIGURE}.png").unlink(missing_ok=True)

    # Prune only obsolete outputs we own, and only after all exports have succeeded.
    for stem in _OPTIONAL_MODERN_STEMS:
        if stem not in study.tables:
            (table_dir / f"{stem}.csv").unlink(missing_ok=True)
