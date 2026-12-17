"""Write the integration study tables and figures used by the report."""

import csv
from collections import defaultdict
from dataclasses import fields
from functools import partial
from math import isfinite, nan, tau
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .quadrature import Rule

_METHODS = {
    rule.value: dict(color=color, marker=marker)
    for rule, color, marker in zip(
        Rule,
        ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#9467BD", "#8C564B",
         "#4E7300", "#555555"),
        ("o", "s", "^", "D", "v", "P", "X", "<"),
    )
}
_ERROR = "Absolute error (integral units)"
_COST = "Function evaluations (count)"
_PANELS = "Panels N (count)"
_LOG_NOTE = "Zero and missing values leave gaps on log plots; CSV values are unchanged."


def _write_csv(path, rows):
    names = [field.name for field in fields(rows[0])]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        writer.writerows(tuple(getattr(row, name) for name in names) for row in rows)


def _group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def _method_label(rule):
    return f"Gauss-{rule[-1]}" if rule.startswith("gauss") else rule.capitalize()


def _method_keys(rows, *, linestyle="-"):
    return [Line2D([], [], label=_method_label(rule), linestyle=linestyle, **_METHODS[rule])
            for rule in dict.fromkeys(row.rule for row in rows)]


def _axes(title, nrows, ncols, *, size, sharey=False):
    fig = Figure(figsize=size)
    FigureCanvasAgg(fig)
    fig.suptitle(title, fontweight="bold")
    axes = fig.subplots(nrows, ncols, squeeze=False, sharey=sharey)
    for ax in axes.flat:
        ax.set(xscale="log", yscale="log")
        ax.grid(True, which="major", color="0.88")
        ax.set_axisbelow(True)
    return fig, axes


def _plot(ax, pairs, **style):
    # Studies supply measurements in grid order. Keep invalid samples in
    # that order as path breaks, even when the x coordinate is missing.
    line = []
    points = []
    for pair in pairs:
        if all(v is not None and isfinite(v) and v > 0 for v in pair):
            points.append(pair)
            line.append(pair)
        else:
            line.append((nan, nan))
    if points:
        ax.plot(*zip(*line), markersize=4, linewidth=1.3, **style)
    return points


def _curve(ax, rows, x, y, **style):
    return _plot(ax, ((getattr(row, x), getattr(row, y)) for row in rows), **style)


def _finish(fig, *, note=_LOG_NOTE, keys=(), extra_keys=()):
    bottom = 0.06 + 0.04 * note.count("\n")
    fig.text(0.5, 0.025, note, ha="center", fontsize=9)
    for handles in (keys, extra_keys):
        if handles:
            columns = min(5, len(handles))
            fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, bottom),
                       ncol=columns, frameon=False, fontsize=9)
            bottom += 0.065 * ((len(handles) + columns - 1) // columns)
    fig.tight_layout(rect=(0.01, bottom, 0.99, 0.96))
    return fig


def _smooth(rows):
    fig, ((by_h, by_cost),) = _axes("Smooth sinc on [0, 2]", 1, 2, size=(9.5, 5),
                                    sharey=True)
    by_h.set(xlabel="Panel width h (x units)", ylabel=_ERROR)
    by_cost.set(xlabel=_COST)
    groups = _group(rows, lambda row: row.rule)
    for rule, group in groups.items():
        _curve(by_h, group, "h", "abs_error", **_METHODS[rule])
        _curve(by_cost, group, "evaluations", "abs_error", **_METHODS[rule])

    guides = []
    for rule, p, coarse, fine in (
        (Rule.LEFT, 1, 8, 32), (Rule.TRAPEZOID, 2, 8, 32), (Rule.SIMPSON, 4, 8, 32),
        (Rule.GAUSS3, 6, 4, 16), (Rule.GAUSS4, 8, 2, 4),
    ):
        measured = {row.n: row for row in groups.get(rule.value, ()) if row.abs_error > 0}
        if coarse in measured and fine in measured:
            h0, e0 = measured[fine].h, measured[fine].abs_error
            h1 = measured[coarse].h
            guide, = by_h.plot(
                [h0, h1], [5 * e0, 5 * e0 * (h1 / h0)**p],
                color=_METHODS[rule.value]["color"], linestyle="--", label=rf"$O(h^{p})$",
            )
            guides.append(guide)
    return _finish(fig, keys=_method_keys(rows), extra_keys=guides,
                   note=_LOG_NOTE + "\nDashed guides: scaled to a nearby measurement, then shifted up ×5.")


def _runge(rows):
    fig, ((ax,),) = _axes("Runge estimates for smooth sinc on [0, 2]", 1, 1, size=(8, 4.5))
    ax.set(xlabel="True absolute error (integral units)",
           ylabel="Estimated absolute error (integral units)")
    values = []
    for rule, group in _group(rows, lambda row: row.rule).items():
        points = _curve(ax, group, "abs_error", "estimated_error", linestyle="none",
                        **_METHODS[rule])
        values.extend(value for pair in points for value in pair)
    keys = _method_keys(rows, linestyle="none")
    if values:
        lo, hi = min(values), max(values)
        if lo != hi:
            ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, zorder=1)
            keys.append(Line2D([], [], color="black", linestyle="--", label="Estimate = true"))
    else:
        ax.text(0.5, 0.5, "No positive error pairs", ha="center", transform=ax.transAxes)
    return _finish(fig, keys=keys, note="Zero and missing pairs are omitted; CSV values are unchanged.")


def _singular(rows):
    fig, ((by_n, direct), (by_cost, by_eps)) = _axes(
        r"Endpoint singularity: $x^{-1/2}$ on [0, 1]", 2, 2, size=(9.5, 7.5),
    )
    by_n.set(xlabel=_PANELS, ylabel=_ERROR, title="Total error vs. grid size")
    direct.set(xlabel=_PANELS, ylabel=_ERROR, title="Direct integration only")
    by_cost.set(xlabel=_COST, ylabel=_ERROR, title="Total error vs. cost")
    by_eps.set(xlabel=r"Cutoff $\epsilon$ (x units)", ylabel="Error component (integral units)",
               title="Components at finest grid per rule")
    cases = {("direct", None): "-", ("transformed", None): ":"}
    epsilons = sorted({row.epsilon for row in rows if row.epsilon is not None}, reverse=True)
    cutoff_styles = ("--", "-.", (0, (5, 2, 1, 2, 1, 2)))
    for i, epsilon in enumerate(epsilons):
        cases["cutoff", epsilon] = cutoff_styles[i % len(cutoff_styles)]

    case_keys = {}
    for (case, epsilon, rule), group in _group(
        rows, lambda row: (row.case, row.epsilon, row.rule),
    ).items():
        line = cases[case, epsilon]
        style = dict(linestyle=line, **_METHODS[rule])
        _curve(by_n, group, "n", "abs_error", **style)
        _curve(by_cost, group, "evaluations", "abs_error", **style)
        if case == "direct":
            _curve(direct, group, "n", "abs_error", **style)
            if rule == Rule.GAUSS4.value and len(group) > 1:
                coarse, fine = group[max(0, len(group) - 4)], group[-1]
                # Normalize at the finest direct Gauss-4 result and offset
                # the guide so it doesn't cover the measured curve.
                e0 = fine.abs_error / 1.5
                _plot(direct, [(coarse.n, e0 * (fine.n / coarse.n)**0.5), (fine.n, e0)],
                      color="black", linestyle="--", label=r"$O(N^{-1/2})$")
        label = f"Cutoff {epsilon:g}" if epsilon is not None else case.capitalize()
        case_keys[case, epsilon] = Line2D([], [], color="0.25", linestyle=line, label=label)

    cutoff = [row for row in rows if row.case == "cutoff"]
    for rule, group in _group(cutoff, lambda row: row.rule).items():
        finest = max(row.n for row in group)
        _curve(by_eps, [row for row in group if row.n == finest], "epsilon", "quadrature_error",
               label=f"{_method_label(rule)} quadrature (N={finest})", **_METHODS[rule])
    missing_area = {row.epsilon: row.cutoff_error for row in cutoff}
    _plot(by_eps, missing_area.items(), color="black", linestyle="--", marker="o",
          label="Cutoff error")
    if direct.get_legend_handles_labels()[0]:
        direct.legend(loc="lower left", fontsize=9)
    if by_eps.lines:
        by_eps.legend(fontsize=8)

    return _finish(fig, keys=_method_keys(rows), extra_keys=list(case_keys.values()))


def _oscillatory(rows, *, per_period=False):
    frequencies = sorted(_group(rows, lambda row: row.omega).items())
    x, xlabel = ("steps_per_period", "Panels per period (count)") if per_period else ("n", _PANELS)
    title = "Error vs. panels per period" if per_period else "Error vs. grid size"
    fig, axes = _axes(f"Oscillatory cosine on [0, 1]: {title}", 2, 2,
                      size=(8, 6.8), sharey=True)
    for (omega, group), ax in zip(frequencies, axes.flat):
        frequency = "128π" if omega == tau * 64 else f"{omega:g}"
        ax.set(title=f"ω = {frequency} rad / x unit", xlabel=xlabel)
        for rule, measurements in _group(group, lambda row: row.rule).items():
            _curve(ax, measurements, x, "abs_error", **_METHODS[rule])
        if per_period and any(row.aliasing for row in group):
            ax.axvline(2, color="0.3", linestyle=":", linewidth=1)
    for ax in axes[:, 0]:
        ax.set(ylabel=_ERROR)
    note = _LOG_NOTE
    if per_period and any(row.aliasing for row in rows):
        note += "\nDotted line: 2 panels per period (resolution warning)."
    return _finish(fig, keys=_method_keys(rows), note=note)


def _monte_carlo(rows, comparison):
    fig, ((by_n, by_budget),) = _axes(
        f"Monte Carlo and quadrature for sinc on [0, 2] ({rows[0].repeats} repeats)",
        1, 2, size=(9.5, 4.7),
    )
    by_n.set(xlabel="Samples N per repeat (count)", ylabel="RMSE (integral units)",
             title="Monte Carlo convergence")
    by_budget.set(xlabel="Matched function evaluations (count)",
                  ylabel="Error magnitude (integral units)", title="Equal-budget comparison")
    mc_style = dict(color="black", marker="o", label="Monte Carlo RMSE")
    points = sorted(_curve(by_n, rows, "n", "rmse", **mc_style))
    if points and points[0][0] != points[-1][0]:
        n0, rmse0 = points[0]
        n1 = points[-1][0]
        _plot(by_n, [(n0, rmse0), (n1, rmse0 * (n0 / n1)**0.5)], color="0.35",
               linestyle="--", label=r"$O(N^{-1/2})$ guide")

    mc_rmse = {row.n: row.mc_rmse for row in comparison}
    _plot(by_budget, mc_rmse.items(), **mc_style)
    for rule, group in _group(comparison, lambda row: row.rule).items():
        _curve(by_budget, group, "deterministic_evaluations", "deterministic_abs_error",
               label=f"{_method_label(rule)} abs. error", **_METHODS[rule])
    keys, _ = by_budget.get_legend_handles_labels()
    keys.extend(handle for handle in by_n.get_legend_handles_labels()[0]
                if handle.get_label() != mc_style["label"])
    return _finish(fig, keys=keys)


def write_results(output_dir, *, tabulated, smooth, efficiency, singular, oscillatory,
                  monte_carlo, comparison) -> None:
    """Write tables and figures in separate subdirectories of output_dir.

    Each table is a nonempty tuple of frozen dataclass rows in display order.
    Comparison rows come from the runner and use exactly n evaluations per rule.
    """
    output = Path(output_dir)
    tables, figures = output / "tables", output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("tabulated", tabulated), ("smooth", smooth), ("efficiency", efficiency),
        ("singular", singular), ("oscillatory", oscillatory), ("monte_carlo", monte_carlo),
        ("equal_budget", comparison),
    ):
        _write_csv(tables / f"{name}.csv", rows)

    for name, build, args in (
        ("smooth_convergence", _smooth, (smooth,)), ("runge", _runge, (smooth,)),
        ("singular", _singular, (singular,)), ("oscillatory", _oscillatory, (oscillatory,)),
        ("oscillatory_period", partial(_oscillatory, per_period=True), (oscillatory,)),
        ("monte_carlo", _monte_carlo, (monte_carlo, comparison)),
    ):
        fig = build(*args)
        try:
            fig.savefig(figures / f"{name}.png", dpi=160)
            fig.savefig(figures / f"{name}.pdf")
        finally:
            fig.clear()
