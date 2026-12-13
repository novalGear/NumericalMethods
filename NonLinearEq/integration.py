"""Run the lab's baseline comparison and report its original-coordinate metrics."""

import csv
import json
from dataclasses import asdict, dataclass, fields
from math import isfinite
from pathlib import Path
from typing import Literal

from . import Bisection, FixedPoint, ModifiedNewton, Newton, SolverStatus, solve
from .model import Point, SolverResult
from .problems import PROBLEMS, Problem, Root


@dataclass(frozen=True)
class IntegrationRow:
    problem: str
    target: str
    method: str
    verdict: Literal["PASS", "FAIL"]
    status: SolverStatus
    reason: str
    solution: Point | None
    reference_error: float | None
    tolerance: float
    residual_norm: float | None
    iterations: int
    function_evaluations: int
    map_evaluations: int
    derivative_evaluations: int
    factorizations: int
    linear_solves: int


def run_integration() -> tuple[IntegrationRow, ...]:
    """Run bisection at every isolation and all three open methods at comparison roots.

    Bisection uses the problem's solution tolerance as its bracket error bound
    (the lifts are 1-Lipschitz). The open solvers use their default residual
    tolerance. A run passes only if the solver converged and its original-space
    infinity-norm error meets the problem's solution tolerance, with a finite
    original residual norm.
    """
    rows = []
    for problem in PROBLEMS:
        for root in problem.roots:
            bisection = "reduced_bisection" if isinstance(root.reference, tuple) else "bisection"
            result = solve(
                problem.reduced_residual, Bisection(*root.bracket, x_tol=problem.tolerance)
            )
            solution = None if result.solution is None else problem.lift(result.solution)
            rows.append(_row(problem, root, bisection, result, solution))
            if root.comparison:
                for name, method in (
                    ("fixed_point", FixedPoint(root.initial, root.mapping, root.contraction)),
                    ("newton", Newton(root.initial, problem.derivative)),
                    ("modified_newton", ModifiedNewton(root.initial, problem.derivative)),
                ):
                    result = solve(problem.residual, method)
                    rows.append(_row(problem, root, name, result, result.solution))
    return tuple(rows)


def write_integration_metrics(rows: tuple[IntegrationRow, ...], path: str | Path) -> Path:
    """Write UTF-8 CSV using row field names, with JSON solutions and blank missing values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[field.name for field in fields(IntegrationRow)])
        writer.writeheader()
        for row in rows:
            record = asdict(row)
            if row.solution is not None:
                record["solution"] = json.dumps(row.solution)
            writer.writerow(record)
    return path


def format_integration(rows: tuple[IntegrationRow, ...]) -> str:
    """Return a console table; the CSV retains full numeric precision."""
    lines = [
        f"{'Problem':7} {'Target':6} {'Method':17} {'Verdict':7} {'Status':13} "
        f"{'Error':>10} {'Tolerance':>10} {'Residual':>10} {'Iter':>4} "
        f"{'F':>4} {'Map':>4} {'D/J':>4} {'LU':>4} {'Solve':>5}  Solution; reason"
    ]
    for row in rows:
        solution = "-" if row.solution is None else ", ".join(
            f"{x:.12g}" for x in _coordinates(row.solution)
        )
        if isinstance(row.solution, tuple):
            solution = f"({solution})"
        error = "-" if row.reference_error is None else f"{row.reference_error:.3e}"
        residual = "-" if row.residual_norm is None else f"{row.residual_norm:.3e}"
        lines.append(
            f"{row.problem:7} {row.target:6} {row.method:17} {row.verdict:7} {row.status:13} "
            f"{error:>10} {row.tolerance:10.3e} {residual:>10} {row.iterations:4} "
            f"{row.function_evaluations:4} {row.map_evaluations:4} "
            f"{row.derivative_evaluations:4} {row.factorizations:4} {row.linear_solves:5}  "
            f"{solution}; {row.reason}"
        )
    return "\n".join(lines)


def _coordinates(point: Point) -> tuple[float, ...]:
    return point if isinstance(point, tuple) else (point,)


def _row(
    problem: Problem, root: Root, method: str, result: SolverResult, solution: Point | None
) -> IntegrationRow:
    error = residual = None
    if solution is not None:
        coordinates = zip(_coordinates(solution), _coordinates(root.reference), strict=True)
        error = max(abs(x - ref) for x, ref in coordinates)
        # Evaluate the original equations, especially after lifting a reduced root.
        # This reporting evaluation does not change the solver's counters.
        residual = max(map(abs, _coordinates(problem.residual(solution))))
    passed = (
        result.status is SolverStatus.CONVERGED
        and error is not None
        and error <= problem.tolerance
        and residual is not None
        and isfinite(residual)
    )
    return IntegrationRow(
        problem=problem.id,
        target=root.id,
        method=method,
        verdict="PASS" if passed else "FAIL",
        status=result.status,
        reason=result.reason,
        solution=solution,
        reference_error=error,
        tolerance=problem.tolerance,
        residual_norm=residual,
        iterations=result.iterations,
        **asdict(result.counts),
    )
