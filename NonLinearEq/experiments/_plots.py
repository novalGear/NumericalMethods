"""Headless rendering of the measured series and the analytic isolations."""

from collections import defaultdict
from math import nan

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from ..model import SolverStatus
from ._measure import BASIN_LIMIT, BENCHMARK_GOAL, BRACKET_TOL, METHOD_LABELS, bracket_budget

COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:red")
METHOD_COLORS = dict(zip(METHOD_LABELS, COLORS))


def figure(title, nrows, ncols, size):
    fig = Figure(figsize=size, layout="constrained")
    fig.suptitle(title)
    return fig, fig.subplots(nrows, ncols, squeeze=False)


def isolation(problem, roots):
    # The system boxes and overview geometry are those proved in problems.tex.
    if len(problem.bounds) == 1:
        ranges = [problem.bounds[0]]
        if problem.id == "p2":
            ranges = [(problem.bounds[0][0], 4.0), problem.bounds[0]]
    else:
        ranges = [problem.bounds]
        if problem.id == "p4":
            ranges.append(((-0.65, 3.2), (-0.55, 0.8)))
    fig, axes = figure(f"{problem.id.upper()} — Root isolation ({problem.title})",
                       1, len(ranges), (5.8 * len(ranges), 4.3))
    for ax, bounds in zip(axes[0], ranges):
        if len(problem.bounds) == 1:
            x = np.linspace(*bounds, 1000)
            ax.plot(x, [problem.residual(float(t)) for t in x], label="$f(x)$")
            ax.axhline(0, color="0.4", lw=0.8)
            for row in roots:
                if not bounds[0] <= row["x"] <= bounds[1]:
                    continue
                ax.axvspan(row["a"], row["b"], color="tab:blue", alpha=0.15,
                           label="Isolating bracket")
                start = row["start_x"]
                ax.plot(start, problem.residual(start), "x", color="tab:red", label="Start")
                ax.plot(row["x"], 0, "o", color="black", ms=4, label="Solution")
                ax.annotate(row["root"], (row["x"], 0), xytext=(3, 10),
                            textcoords="offset points")
            ax.set(xlim=bounds, xlabel="$x$", ylabel="$f(x)$")
        else:
            x, y = (np.linspace(*axis, 350) for axis in bounds)
            values = np.array([[problem.residual((float(i), float(j))) for i in x] for j in y])
            for k, color in enumerate(COLORS[:2]):
                ax.contour(x, y, values[:, :, k], levels=[0], colors=[color])
                ax.plot([], [], color=color, label=f"$F_{k+1}=0$")
            for row in roots:
                x0, x1, y0, y1 = (row[key] for key in ("x_min", "x_max", "y_min", "y_max"))
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="0.8",
                                       edgecolor="0.4", alpha=0.5, label="Localization box"))
                ax.plot(row["start_x"], row["start_y"], "x", color="tab:red", label="Start")
                ax.plot(row["x"], row["y"], "o", color="black", ms=4, label="Intersection")
                ax.annotate(row["root"], (row["x"], row["y"]), xytext=(5, 6),
                            textcoords="offset points")
            ax.set(xlim=bounds[0], ylim=bounds[1], xlabel="$x$", ylabel="$y$")
            ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)
        if len(ranges) > 1:
            ax.set_title("Detail" if ax is axes[0, 0] else "Overview")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axes[0, 0].legend(unique.values(), unique.keys(), fontsize=8)
    return fig


def convergence(problem, traces):
    root_ids = list(dict.fromkeys(root for root, _ in traces))
    fig, axes = figure(f"{problem.id.upper()} — Convergence histories", len(root_ids), 3,
                       (11.4, 3.35 * len(root_ids)))
    metrics = {"error": "True error", "residual_norm": "Original residual",
               "step_norm": "Outgoing step"}
    for root, panels in zip(root_ids, axes):
        for ax, (metric, label) in zip(panels, metrics.items()):
            for (root_id, method), rows in traces.items():
                if root_id == root:
                    ax.semilogy([r["iteration"] for r in rows],
                                [r[metric] if r[metric] and r[metric] > 0 else nan for r in rows],
                                ".-", color=METHOD_COLORS[method], label=METHOD_LABELS[method])
                    if metric == "error" and method == "bisection":
                        ax.semilogy([r["iteration"] for r in rows],
                                    [r["error_bound"] or nan for r in rows], "--",
                                    color=METHOD_COLORS[method], label="Bisection bound")
            ax.set(title=f"{root}: {label}", xlabel="Iteration $k$", ylabel="Infinity norm")
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    return fig


def system_errors(problem, traces):
    root_ids = list(dict.fromkeys(root for root, _ in traces))
    fig = Figure(figsize=(5.4 * len(root_ids), 3.9), layout="constrained")
    fig.suptitle(f"{problem.id.upper()} — Bisection and fixed-point error")
    panels = fig.subplots(1, len(root_ids), sharey=True, squeeze=False)[0]
    for root, ax in zip(root_ids, panels):
        for method in ("bisection", "fixed_point"):
            rows = traces[root, method]
            steps = [row["iteration"] for row in rows]
            color = METHOD_COLORS[method]
            ax.semilogy(steps, [row["error"] or nan for row in rows], ".-",
                        color=color, label=METHOD_LABELS[method])
            if method == "bisection":
                ax.semilogy(steps, [row["error_bound"] or nan for row in rows], "--",
                            color=color, label="Bisection bound")
        ax.set(title=root, xlabel="Iteration $k$")
        ax.grid(alpha=0.2)
    panels[0].set_ylabel(r"Reference error $\|z_k-z_*\|_\infty$")
    panels[0].legend(fontsize=8)
    return fig


def tolerance(problem, sweeps):
    root_ids = list(dict.fromkeys(root for root, _ in sweeps))
    fig, panels = figure(f"{problem.id.upper()} — Iterations to first true error ≤ tolerance",
                          1, len(root_ids), (5.5 * len(root_ids), 3.9))
    for root, ax in zip(root_ids, panels[0]):
        for (root_id, method), rows in sweeps.items():
            if root_id != root:
                continue
            x = [r["digits"] for r in rows]
            color = METHOD_COLORS[method]
            ax.plot(x, [r["iterations"] if r["reached"] else nan for r in rows],
                    ".-", color=color, label=METHOD_LABELS[method])
            misses = [r for r in rows if not r["reached"]]
            if misses:
                ax.scatter([r["digits"] for r in misses], [r["terminal_iterations"] for r in misses],
                           color=color, marker="x", label=f"{METHOD_LABELS[method]}: not reached")
        ax.set(title=root, xlabel=r"$-\log_{10}\varepsilon$", ylabel="Iterations", xticks=x)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    return fig


def basins(problem, axes, groups):
    two_dimensional = len(axes) == 2
    resolution = " × ".join(str(len(axis)) for axis in axes)
    bounds = " × ".join(f"[{a[0]:.4g}, {a[-1]:.4g}]" for a in axes)
    settings = next(iter(groups.values()))[0]
    fig, panels = figure(
        f"{problem.id.upper()} — Starts: {bounds}, {resolution} points\n"
        f"Residual ≤ {settings['residual_tol']:.0e}; identification distance ≤ "
        f"{settings['identify_tol']:.0e}; limit {BASIN_LIMIT} steps",
        len(groups), 2, (10, (2.35 if two_dimensional else 1.65) * len(groups) + 1.15),
    )
    ids = [None, *(root.id for root in problem.roots)]
    colors = ["#515151", *COLORS[:len(problem.roots)]]
    palette = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(len(ids) + 1) - 0.5, palette.N)
    iteration_norm = Normalize(0, BASIN_LIMIT)
    for ((name, branch), points), (ax, steps_ax) in zip(groups.items(), panels):
        title = METHOD_LABELS[name] + (f" · {branch} map" if branch else "")
        classes = [ids.index(row["root"]) for row in points]
        steps = [row["iterations"] for row in points]
        if two_dimensional:
            x, y = axes
            ax.pcolormesh(x, y, np.reshape(classes, (len(y), len(x))),
                          cmap=palette, norm=norm, shading="nearest", rasterized=True)
            image = steps_ax.pcolormesh(x, y, np.reshape(steps, (len(y), len(x))),
                                       norm=iteration_norm, shading="nearest", rasterized=True)
            for panel in (ax, steps_ax):
                panel.set(xlabel="$x_0$", ylabel="$y_0$", xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
        else:
            x = axes[0]
            ax.scatter(x, classes, c=classes, cmap=palette, norm=norm, s=12)
            ax.set(yticks=range(len(ids)), yticklabels=["Failure", *ids[1:]], xlabel="$x_0$")
            steps_ax.scatter(x, steps, c=classes, cmap=palette, norm=norm, s=12)
            steps_ax.set(xlabel="$x_0$", ylabel="Steps")
        ax.set_title(f"{title}: outcome")
        steps_ax.set_title(f"{title}: steps to stop")
    legend = [Line2D([], [], marker="s", color=color, ls="", label=root or "Failure")
              for root, color in zip(ids, colors)]
    fig.legend(handles=legend, loc="outside lower center", ncols=len(ids))
    if two_dimensional:
        fig.colorbar(image, ax=panels[:, 1], label="Steps (including failures)")
    return fig


def divergence(groups):
    fig, panels = figure("Contracting and repulsive maps from the same start", 1, len(groups),
                          (5.5 * len(groups), 3.8))
    for (problem, traces), ax in zip(groups.items(), panels[0]):
        for rows in traces:
            last = rows[-1]
            method = last["method"]
            ax.semilogy([r["iteration"] for r in rows], [r["error"] or nan for r in rows],
                        ".-", color=METHOD_COLORS[method],
                        label=f"{METHOD_LABELS[method]} ({last['status']})")
        ax.set(title=f"{problem.upper()} · {last['root']}", xlabel="Iteration $k$", ylabel="True error")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    return fig


def _convergence_order(order):
    fig, panels = figure("Filtered order: median and sample range, or individual sample ($n=1$)",
                         1, 1, (8.5, 4.1))
    ax = panels[0, 0]
    cases = list(dict.fromkeys(f"{r['problem'].upper()}/{r['root']}" for r in order))
    styles = dict(zip(list(METHOD_LABELS)[:4], zip((-.3, -.1, .1, .3), ("o", "s", "D", "^"))))
    for row in order:
        method = row["method"]
        offset, marker = styles[method]
        x = cases.index(f"{row['problem'].upper()}/{row['root']}") + offset
        color = METHOD_COLORS[method]
        value = row["median_order"]
        if value is not None:
            ax.errorbar(x, value, yerr=[[value - row["min_order"]], [row["max_order"] - value]],
                        color=color, fmt=marker, capsize=3)
        elif row["accepted"] == 1:
            # With one accepted sample, min_order is its value, not a median.
            value = row["min_order"]
            ax.plot(x, value, marker, color=color, mfc="white")
            ax.annotate("$n=1$", (x, value), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8)
        else:
            ax.text(x, 0.03, "$n=0$", transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
    ax.set_xticks(range(len(cases)), cases)
    ax.axhline(1, ls=":", color="0.5")
    ax.axhline(2, ls=":", color="0.5")
    ax.set(ylabel="Observed order")
    ax.margins(y=0.15)
    handles = [Line2D([], [], marker=marker, color=METHOD_COLORS[method], ls="",
                      markerfacecolor="white" if method == "newton" else METHOD_COLORS[method],
                      label=METHOD_LABELS[method] + (" (systems: stride 2)" if method == "fixed_point" else ""))
               for method, (_, marker) in styles.items()]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, fontsize=9)
    return fig


def _bisection_intervals(brackets):
    exponent = int(np.log10(BRACKET_TOL))
    fig, panels = figure(rf"Bisection — bracket width and steps to stop ($\varepsilon=10^{{{exponent}}}$)",
                         1, 1, (7, 4.4))
    ax = panels[0, 0]
    outcomes = defaultdict(list)
    widths = []
    for r in brackets:
        width = r["b"] - r["a"]
        widths.append(width)
        if r["status"] == SolverStatus.INVALID_BRACKET:
            outcome = "Rejected bracket", "x", "tab:red"
        elif r["status"] != SolverStatus.CONVERGED:
            outcome = "Other non-success", "+", "tab:purple"
        elif r["final_bound"] == 0:
            outcome = "Exact zero of float residual", "D", "tab:green"
        elif r["scenario"] == "wide":
            outcome = "Wide bracket", "s", "tab:orange"
        else:
            outcome = "Working bracket", "o", "tab:blue"
        outcomes[outcome].append((width, r["iterations"]))

    # The integer budget increases at widths eps * 2**k, starting at k=1.
    lo, hi = min(widths) / 1.1, max(widths) * 1.1
    thresholds = (BRACKET_TOL * 2**k for k in range(1, bracket_budget(0, hi, BRACKET_TOL)))
    edges = [lo, *(w for w in thresholds if lo < w < hi), hi]
    budgets = [bracket_budget(0, (a + b) / 2, BRACKET_TOL) for a, b in zip(edges, edges[1:])]
    ax.stairs(budgets, edges, baseline=None, color="0.25", ls="--",
              label=r"Theory: $\max(1,\lceil\log_2((b-a)/\varepsilon)\rceil)$")
    for (label, marker, color), points in outcomes.items():
        x, y = zip(*points)
        ax.scatter(x, y, label=label, marker=marker, color=color, zorder=3)
    ax.set(xscale="log", xlabel="Starting width $b-a$", ylabel="Midpoint evaluations (steps)")
    ax.grid(alpha=0.2)
    ax.legend(loc="center right", fontsize=8)
    return fig


def summary_figures(order, brackets, benchmark):
    """Plots for the three aggregate comparisons across problems."""
    yield "convergence_order", _convergence_order(order)
    yield "bisection_intervals", _bisection_intervals(brackets)

    fig, panels = figure(f"Solver timing to first error ≤ {BENCHMARK_GOAL:.0e} — median and IQR",
                          1, 1, (8, 4.4))
    ax = panels[0, 0]
    cases = list(dict.fromkeys(f"{r['problem']}/{r['root']}" for r in benchmark))
    for j, (method, label) in enumerate(list(METHOD_LABELS.items())[:4]):
        rows = [r for r in benchmark if r["method"] == method]
        ax.errorbar(np.arange(len(cases)) + (j - 1.5) * 0.15,
                    [r["median_ns"] / 1000 for r in rows],
                    yerr=[[(r["median_ns"] - r["q1_ns"]) / 1000 for r in rows],
                          [(r["q3_ns"] - r["median_ns"]) / 1000 for r in rows]],
                    fmt="o", capsize=3, color=METHOD_COLORS[method], label=label)
    ax.set(xticks=range(len(cases)), xticklabels=cases, ylabel="Solve time (µs)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    yield "benchmark", fig
