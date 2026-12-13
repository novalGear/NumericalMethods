"""Numerical protocol shared by the experiment tables and plots."""

import platform
from dataclasses import asdict
from itertools import product
from math import ceil, inf, log, log2, nextafter, pi
from statistics import median, quantiles
from sys import float_info
from time import perf_counter_ns

import numpy as np
import scipy

from .. import Bisection, FixedPoint, ModifiedNewton, Newton, SolverStatus, solve
from ..problems import PROBLEMS, reference_solutions

TRACE_TOL = 1e-14
TRACE_LIMIT = 200
BENCHMARK_GOAL = 1e-12
BENCHMARK_REPEATS = 31
BRACKET_TOL = 1e-8
BASIN_TOL = 1e-10
BASIN_LIMIT = 100

METHOD_LABELS = {
    "bisection": "Bisection", "fixed_point": "Fixed point", "newton": "Newton",
    "modified_newton": "Modified Newton", "repulsive": "Repulsive map",
}


def coordinates(point):
    return point if isinstance(point, tuple) else (point,)


def point_fields(point, prefix=""):
    x, y = (*coordinates(point), None)[:2] if point is not None else (None, None)
    return {f"{prefix}x": x, f"{prefix}y": y}


def distance(point, reference):
    """Difference at reference precision, before converting to a CSV number."""
    return float(max(abs(a - b) for a, b in zip(coordinates(reference), coordinates(point))))


def parameter(problem, point):
    return coordinates(point)[int(problem.id == "p4")]


def verified_references():
    coarse, fine = reference_solutions(60), reference_solutions(80)
    for problem in PROBLEMS:
        for root, low, high in zip(problem.roots, coarse[problem.id], fine[problem.id], strict=True):
            rounded = tuple(map(float, high)) if isinstance(high, tuple) else float(high)
            if not (distance(low, high) < 1e-50
                    and distance(root.reference, high) < 1e-13
                    and root.bracket[0] < parameter(problem, high) < root.bracket[1]
                    and max(map(abs, coordinates(problem.residual(rounded)))) < 1e-11):
                raise RuntimeError(f"Reference validation failed for {problem.id}/{root.id}")
    return fine


def comparison_methods(problem, root):
    return {
        "bisection": Bisection(*root.bracket, x_tol=TRACE_TOL),
        "fixed_point": FixedPoint(root.initial, root.mapping, root.contraction),
        "newton": Newton(root.initial, problem.derivative),
        "modified_newton": ModifiedNewton(root.initial, problem.derivative),
    }


def equation_for(problem, method):
    # Bisection's callback and counters concern the reduced scalar equation.
    return problem.reduced_residual if isinstance(method, Bisection) else problem.residual


def history(problem, root, reference, name, method, result):
    reduced = isinstance(method, Bisection)
    points = [problem.lift(row.solution) if reduced else row.solution for row in result.history]
    # The core stores incoming steps in solver coordinates. Use the actual
    # original-coordinate points to compute outgoing steps, including lifts.
    return [dict(
        problem=problem.id, root=root.id, method=name, iteration=row.iteration,
        **point_fields(point), error=distance(point, reference),
        residual_norm=(max(map(abs, coordinates(problem.residual(point))))
                       if reduced and len(problem.bounds) == 2 else row.residual_norm),
        step_norm=distance(point, points[i + 1]) if i + 1 < len(points) else None,
        solver_residual_norm=row.residual_norm, error_bound=row.error_bound,
        status=result.status, reason=result.reason,
    ) for i, (row, point) in enumerate(zip(result.history, points))]


def outcome(result, rows):
    last = rows[-1] if rows else {}
    return dict(x=last.get("x"), y=last.get("y"), error=last.get("error"),
                residual_norm=last.get("residual_norm"), iterations=result.iterations,
                status=result.status, reason=result.reason)


def observed_orders(rows, reference, bisection, *, stride=1):
    # Bisection guarantees contraction of its radius, not of midpoint error.
    metric = "error_bound" if bisection else "error"
    scale = max(1.0, *map(lambda x: abs(float(x)), coordinates(reference)))
    floor = 64 * float_info.epsilon * scale
    local_ceiling = None if bisection or not rows else min(0.01 * scale, 0.1 * rows[0][metric])
    samples = []
    for a, b, c in zip(rows, rows[stride:], rows[2 * stride:]):
        previous, current, following = (row[metric] for row in (a, b, c))
        order = None
        if min(previous, current, following) <= floor:
            reason = "roundoff_or_exact_zero"
        elif not previous > current > following:
            reason = "not_strictly_decreasing"
        elif local_ceiling is not None and previous > local_ceiling:
            reason = "transient"
        elif abs(log(current / previous)) < 0.1:
            reason = "small_log_denominator"
        else:
            reason = "accepted"
            order = log(following / current) / log(current / previous)
        samples.append(dict(iteration=b["iteration"], stride=stride, metric=metric, previous=previous,
                            current=current, following=following, roundoff_floor=floor,
                            local_ceiling=local_ceiling, filter=reason, order=order))
    return samples


def first_hit(rows, tolerance):
    return next((row for row in rows if row["error"] <= tolerance), None)


def tolerance_sweep(rows):
    for digits in range(2, 13):
        tolerance = 10.0 ** -digits
        hit = first_hit(rows, tolerance)
        yield dict(digits=digits, tolerance=tolerance, reached=hit is not None,
                   iterations=hit["iteration"] if hit else None,
                   error_at_hit=hit["error"] if hit else None)


def benchmark(problem, root, reference, name, method, trace):
    # Calibrate once from the full trace; timed solves never see the reference.
    case = f"{problem.id}/{root.id}/{name}"
    hit = first_hit(trace, BENCHMARK_GOAL)
    if hit is None:
        raise RuntimeError(f"Benchmark goal not reached in calibration: {case}")
    cap = hit["iteration"]
    callback = equation_for(problem, method)
    result = solve(callback, method, residual_tol=TRACE_TOL, max_iter=cap)  # warm-up
    final = outcome(result, history(problem, root, reference, name, method, result))
    reached = final["error"] is not None and final["error"] <= BENCHMARK_GOAL
    if not reached or result.iterations != cap:
        raise RuntimeError(f"Benchmark replay did not reach the goal at step {cap}: {case}")

    samples = []
    for _ in range(BENCHMARK_REPEATS):
        start = perf_counter_ns()
        solve(callback, method, residual_tol=TRACE_TOL, max_iter=cap)
        samples.append(perf_counter_ns() - start)
    q1, _, q3 = quantiles(samples, n=4, method="inclusive")
    reduced = callback is not problem.residual
    effective_residuals = 0 if reduced else result.counts.function_evaluations
    # All P1 fixed-point maps are residual relaxations: each map calls f once.
    if problem.id == "p1" and isinstance(method, FixedPoint):
        effective_residuals += result.counts.map_evaluations
    return dict(**final, **asdict(result.counts),
                residual_kind="reduced_scalar" if reduced else "original",
                effective_original_residual_evaluations=effective_residuals,
                x_tol=method.x_tol if isinstance(method, Bisection) else None,
                residual_tol=None if isinstance(method, Bisection) else TRACE_TOL,
                max_iter=cap, common_error_goal=BENCHMARK_GOAL, reached_goal=reached,
                repeats=len(samples), median_ns=median(samples), q1_ns=q1, q3_ns=q3,
                iqr_ns=q3 - q1, python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, platform=platform.platform())


def bracket_budget(a, b, tolerance):
    # The first midpoint in the core is iteration 1, with radius (b-a)/2.
    return max(1, ceil(log2((b - a) / tolerance)))


def bracket_sensitivity(problem, root, reference):
    wider = {
        "p1": ((-3 * pi / 2, -pi), (-pi, -pi / 2), (3 * pi / 2, 2 * pi)),
        "p2": ((-1, 0), (1, 2), (20, 40)),
        "p3": ((0.5, 1.5),),
        "p4": ((-0.41, 0), (0, 0.41)),
    }[problem.id][problem.roots.index(root)]
    a, b = root.bracket
    t = float(parameter(problem, reference))
    brackets = {"working": (a, b), "wide": wider, "same_sign": (a, a + (t - a) / 2)}
    # An analytic root need not be representable. Exercise the solver's exact
    # endpoint check only when its float callback really evaluates to zero.
    checked = (t, nextafter(t, -inf), nextafter(t, inf))
    endpoint = next((x for x in checked if problem.reduced_residual(x) == 0.0), None)
    brackets["root_endpoint" if endpoint is not None else "rounded_root_endpoint"] = (
        endpoint if endpoint is not None else t, b
    )
    if problem.id == "p1" and root is problem.roots[0]:
        brackets["same_sign_contains_two_roots"] = (-3 * pi / 2, -pi / 2)

    for scenario, (left, right) in brackets.items():
        method = Bisection(left, right, x_tol=BRACKET_TOL)
        result = solve(problem.reduced_residual, method, max_iter=TRACE_LIMIT)
        rows = history(problem, root, reference, "bisection", method, result)
        fa, fb = map(problem.reduced_residual, (left, right))
        budget = (0 if fa == 0 or fb == 0 else bracket_budget(left, right, BRACKET_TOL)
                  if (fa < 0) != (fb < 0) else None)
        within_bounds = all(row["error"] <= row["error_bound"] +
                            8 * float_info.epsilon * max(1.0, *map(abs, coordinates(reference)))
                            for row in rows)
        yield dict(problem=problem.id, root=root.id, scenario=scenario, a=left, b=right,
                   parameter="y" if problem.id == "p4" else "x", f_a=fa, f_b=fb,
                   x_tol=BRACKET_TOL, max_iter=TRACE_LIMIT, apriori_iterations=budget,
                   within_apriori=(result.iterations <= budget if budget is not None else None),
                   bounds_verified=within_bounds if rows else None,
                   final_bound=rows[-1]["error_bound"] if rows else None,
                   function_evaluations=result.counts.function_evaluations,
                   **outcome(result, rows))


def basin_rows(problem, references, axes):
    methods = [("newton", "", Newton), ("modified_newton", "", ModifiedNewton)]
    methods.extend(("fixed_point", root.id, root.mapping) for root in problem.roots)
    # Much smaller than half the minimum inter-root separation for every case.
    identify_tol = 1e-6
    axes = tuple(tuple(map(float, axis)) for axis in axes)
    ordinates = enumerate(axes[1]) if len(axes) == 2 else [(None, None)]
    starts = [(i, j, x if j is None else (x, y))
              for (j, y), (i, x) in product(ordinates, enumerate(axes[0]))]
    for name, branch, method_or_map in methods:
        for i, j, start in starts:
            method = (FixedPoint(start, method_or_map) if branch else
                      method_or_map(start, problem.derivative))
            result = solve(problem.residual, method, residual_tol=BASIN_TOL, max_iter=BASIN_LIMIT)
            point = result.solution
            nearest, error = None, None
            if point is not None:
                index_root, error = min(enumerate(distance(point, ref) for ref in references),
                                        key=lambda pair: pair[1])
                nearest = problem.roots[index_root].id
            found = None
            if result.status != SolverStatus.CONVERGED:
                classification = result.status.value
            elif problem.id == "p1" and not problem.bounds[0][0] <= point <= problem.bounds[0][1]:
                classification = "outside_domain"
            elif error <= identify_tol:
                found, classification = nearest, "identified"
            else:
                classification = "unidentified_root"
            yield dict(problem=problem.id, method=name, map_root=branch, i=i, j=j,
                       **point_fields(start, "start_"), **point_fields(point),
                       root=found, nearest_root=nearest, error_to_nearest=error,
                       classification=classification, status=result.status, reason=result.reason,
                       iterations=result.iterations, max_iter=BASIN_LIMIT, residual_tol=BASIN_TOL,
                       identify_tol=identify_tol, grid_size=len(axes[0]),
                       residual_norm=result.history[-1].residual_norm if result.history else None)
