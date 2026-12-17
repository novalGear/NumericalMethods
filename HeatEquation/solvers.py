from collections.abc import Callable
from time import perf_counter

import numpy as np

from .discrete_problem import DiscreteHeatSystem
from .model import (
    FloatArray,
    HeatProblem,
    IterationPoint,
    SolverResult,
    SolverStatus,
    StoppingCriteria,
    StoppingRule,
)
from .multigrid import MultigridBreakdownError, MultigridCycle


def solve_jacobi(
    problem: HeatProblem,
    criteria: StoppingCriteria | None = None,
    initial: FloatArray | None = None,
) -> SolverResult:
    return _solve(problem, criteria, initial, "jacobi", jacobi=True, omega=1.0)


def solve_gauss_seidel(
    problem: HeatProblem,
    criteria: StoppingCriteria | None = None,
    initial: FloatArray | None = None,
) -> SolverResult:
    return _solve_gauss_seidel_observed(problem, criteria, initial, None)


def _solve_gauss_seidel_observed(
    problem: HeatProblem,
    criteria: StoppingCriteria | None,
    initial: FloatArray | None,
    observer: Callable[[IterationPoint, float], None] | None,
) -> SolverResult:
    return _solve(
        problem,
        criteria,
        initial,
        "gauss_seidel",
        jacobi=False,
        omega=1.0,
        observer=observer,
    )


def solve_multigrid(
    problem: HeatProblem,
    criteria: StoppingCriteria | None = None,
    initial: FloatArray | None = None,
    *,
    pre_sweeps: int = 2,
    post_sweeps: int = 2,
) -> SolverResult:
    return _solve_multigrid_observed(
        problem,
        criteria,
        initial,
        pre_sweeps=pre_sweeps,
        post_sweeps=post_sweeps,
        observer=None,
    )


def _solve_multigrid_observed(
    problem: HeatProblem,
    criteria: StoppingCriteria | None,
    initial: FloatArray | None,
    *,
    pre_sweeps: int,
    post_sweeps: int,
    observer: Callable[[IterationPoint, float], None] | None,
) -> SolverResult:
    """Solve the constant-conductivity problem with geometric V-cycles."""
    started = perf_counter()
    stopping = StoppingCriteria() if criteria is None else criteria
    if not isinstance(stopping, StoppingCriteria):
        raise TypeError("criteria must be StoppingCriteria")
    cycle = MultigridCycle(
        problem, pre_sweeps=pre_sweeps, post_sweeps=post_sweeps
    )
    system = cycle.finest_system
    field = system.prepare_field(initial)
    _, initial_residual_l2, history = _initial_diagnostics(system, field)
    initial_point = history[0]
    if observer is not None:
        observer(initial_point, perf_counter() - started)
    if not _finite_initial(initial_point):
        return _system_result(
            system, "multigrid", field, SolverStatus.NONFINITE, 0, history, 1.0
        )
    if _converged(
        stopping, initial_point.residual, initial_point.relative_residual_l2
    ):
        return _system_result(
            system, "multigrid", field, SolverStatus.CONVERGED, 0, history, 1.0
        )

    completed_iterations = 0
    status = SolverStatus.MAX_ITER
    for iteration in range(1, stopping.max_iterations + 1):
        previous = field
        candidate = field.copy()
        try:
            outcome = cycle.apply(candidate[1:-1, 1:-1])
        except MultigridBreakdownError:
            status = SolverStatus.BREAKDOWN
            break
        if not outcome.finite:
            status = SolverStatus.NONFINITE
            break

        field = candidate
        completed_iterations = iteration
        point = _iteration_point_from_fields(
            system, field, previous, initial_residual_l2, iteration
        )
        history.append(point)
        if observer is not None:
            observer(point, perf_counter() - started)
        if not _finite_point(point):
            status = SolverStatus.NONFINITE
            break
        if _converged(stopping, point.residual, point.relative_residual_l2):
            status = SolverStatus.CONVERGED
            break

    return _system_result(
        system, "multigrid", field, status, completed_iterations, history, 1.0
    )


def solve_sor(
    problem: HeatProblem,
    omega: float,
    criteria: StoppingCriteria | None = None,
    initial: FloatArray | None = None,
) -> SolverResult:
    if not np.isfinite(omega) or not 0.0 < omega < 2.0:
        raise ValueError("omega must be finite and satisfy 0 < omega < 2")
    return _solve(problem, criteria, initial, "sor", jacobi=False, omega=float(omega))


def solve_cg(
    problem: HeatProblem,
    criteria: StoppingCriteria | None = None,
    initial: FloatArray | None = None,
) -> SolverResult:
    stopping = StoppingCriteria() if criteria is None else criteria
    if not isinstance(stopping, StoppingCriteria):
        raise TypeError("criteria must be StoppingCriteria")
    system = DiscreteHeatSystem(problem)
    field = system.prepare_field(initial)
    residual_vector, initial_residual_l2, history = _initial_diagnostics(system, field)
    initial_point = history[0]
    if not _finite_initial(initial_point):
        return _system_result(
            system, "cg", field, SolverStatus.NONFINITE, 0, history, 1.0
        )
    if _converged(
        stopping, initial_point.residual, initial_point.relative_residual_l2
    ):
        return _system_result(
            system, "cg", field, SolverStatus.CONVERGED, 0, history, 1.0
        )

    direction = residual_vector.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        residual_squared = float(np.vdot(residual_vector, residual_vector))
    if not np.isfinite(residual_squared):
        return _system_result(
            system, "cg", field, SolverStatus.NONFINITE, 0, history, 1.0
        )
    if residual_squared <= 0.0:
        return _system_result(
            system, "cg", field, SolverStatus.BREAKDOWN, 0, history, 1.0
        )

    completed_iterations = 0
    status = SolverStatus.MAX_ITER



    for iteration in range(1, stopping.max_iterations + 1):
        applied = system.apply(direction)
        if not np.all(np.isfinite(applied)):
            status = SolverStatus.NONFINITE
            break

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            denominator = float(np.vdot(direction, applied))
        if not np.isfinite(denominator):
            status = SolverStatus.NONFINITE
            break
        if _invalid_cg_denominator(direction, applied, denominator):
            status = SolverStatus.BREAKDOWN
            break



        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            step = residual_squared / denominator
        if not np.isfinite(step):
            status = SolverStatus.NONFINITE
            break

        previous = field.copy()
        with np.errstate(over="ignore", invalid="ignore"):
            next_residual_vector = residual_vector - step * applied
            candidate = field[1:-1, 1:-1] + step * direction
        if not np.all(np.isfinite(candidate)):
            status = SolverStatus.NONFINITE
            break
        field[1:-1, 1:-1] = candidate
        completed_iterations = iteration

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            delta = float(np.max(np.abs(field - previous)))
            norm = float(np.max(np.abs(field)))
            relative_delta = delta / max(norm, np.finfo(np.float64).eps)
        point = _true_iteration_point(
            system,
            field,
            initial_residual_l2,
            iteration,
            delta,
            relative_delta,
        )
        history.append(point)
        if not _finite_point(point) or not np.all(np.isfinite(next_residual_vector)):
            status = SolverStatus.NONFINITE
            break
        if _converged(stopping, point.residual, point.relative_residual_l2):
            status = SolverStatus.CONVERGED
            break

        with np.errstate(over="ignore", invalid="ignore"):
            next_residual_squared = float(
                np.vdot(next_residual_vector, next_residual_vector)
            )
        if not np.isfinite(next_residual_squared):
            status = SolverStatus.NONFINITE
            break
        if next_residual_squared <= 0.0:
            status = SolverStatus.BREAKDOWN
            break
        beta = next_residual_squared / residual_squared
        if not np.isfinite(beta):
            status = SolverStatus.NONFINITE
            break
        with np.errstate(over="ignore", invalid="ignore"):
            direction = next_residual_vector + beta * direction
        if not np.all(np.isfinite(direction)):
            status = SolverStatus.NONFINITE
            break
        residual_vector = next_residual_vector
        residual_squared = next_residual_squared

    return _system_result(
        system, "cg", field, status, completed_iterations, history, 1.0
    )


def solve_pcg(
    problem: HeatProblem,
    criteria: StoppingCriteria | None = None,
    initial: FloatArray | None = None,
) -> SolverResult:
    """Solve the system with Jacobi PCG, equivalent to CG on M^-1/2 A M^-1/2."""
    stopping = StoppingCriteria() if criteria is None else criteria
    if not isinstance(stopping, StoppingCriteria):
        raise TypeError("criteria must be StoppingCriteria")
    system = DiscreteHeatSystem(problem)
    field = system.prepare_field(initial)
    residual_vector, initial_residual_l2, history = _initial_diagnostics(system, field)
    initial_point = history[0]
    if not _finite_initial(initial_point):
        return _system_result(
            system, "pcg", field, SolverStatus.NONFINITE, 0, history, 1.0
        )
    if _converged(
        stopping, initial_point.residual, initial_point.relative_residual_l2
    ):
        return _system_result(
            system, "pcg", field, SolverStatus.CONVERGED, 0, history, 1.0
        )

    preconditioned = system.jacobi_precondition(residual_vector)
    if not np.all(np.isfinite(preconditioned)):
        return _system_result(
            system, "pcg", field, SolverStatus.NONFINITE, 0, history, 1.0
        )
    rho = _finite_dot(residual_vector, preconditioned)
    if rho is None:
        return _system_result(
            system, "pcg", field, SolverStatus.NONFINITE, 0, history, 1.0
        )
    if rho <= 0.0:
        return _system_result(
            system, "pcg", field, SolverStatus.BREAKDOWN, 0, history, 1.0
        )
    direction = preconditioned.copy()
    completed_iterations = 0
    status = SolverStatus.MAX_ITER

    for iteration in range(1, stopping.max_iterations + 1):
        applied = system.apply(direction)
        if not np.all(np.isfinite(applied)):
            status = SolverStatus.NONFINITE
            break
        denominator = _finite_dot(direction, applied)
        if denominator is None:
            status = SolverStatus.NONFINITE
            break
        if _invalid_cg_denominator(direction, applied, denominator):
            status = SolverStatus.BREAKDOWN
            break

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            step = rho / denominator
            candidate = field[1:-1, 1:-1] + step * direction
            next_residual = residual_vector - step * applied
        if not np.isfinite(step) or not np.all(
            np.isfinite((candidate, next_residual))
        ):
            status = SolverStatus.NONFINITE
            break

        previous = field.copy()
        field[1:-1, 1:-1] = candidate
        completed_iterations = iteration
        point = _iteration_point_from_fields(
            system, field, previous, initial_residual_l2, iteration
        )
        history.append(point)
        if not _finite_point(point):
            status = SolverStatus.NONFINITE
            break
        if _converged(stopping, point.residual, point.relative_residual_l2):
            status = SolverStatus.CONVERGED
            break

        preconditioned = system.jacobi_precondition(next_residual)
        if not np.all(np.isfinite(preconditioned)):
            status = SolverStatus.NONFINITE
            break
        next_rho = _finite_dot(next_residual, preconditioned)
        if next_rho is None:
            status = SolverStatus.NONFINITE
            break
        if next_rho <= 0.0:
            status = SolverStatus.BREAKDOWN
            break
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            beta = next_rho / rho
            direction = preconditioned + beta * direction
        if not np.isfinite(beta) or not np.all(np.isfinite(direction)):
            status = SolverStatus.NONFINITE
            break
        residual_vector = next_residual
        rho = next_rho

    return _system_result(
        system, "pcg", field, status, completed_iterations, history, 1.0
    )


def solve_bicgstab(
    problem: HeatProblem,
    criteria: StoppingCriteria | None = None,
    initial: FloatArray | None = None,
) -> SolverResult:
    """Solve the interior Dirichlet system with matrix-free BiCGSTAB."""
    stopping = StoppingCriteria() if criteria is None else criteria
    if not isinstance(stopping, StoppingCriteria):
        raise TypeError("criteria must be StoppingCriteria")
    system = DiscreteHeatSystem(problem)
    field = system.prepare_field(initial)
    residual_vector, initial_residual_l2, history = _initial_diagnostics(system, field)
    initial_point = history[0]
    if not _finite_initial(initial_point):
        return _system_result(
            system, "bicgstab", field, SolverStatus.NONFINITE, 0, history, 1.0
        )
    if _converged(
        stopping, initial_point.residual, initial_point.relative_residual_l2
    ):
        return _system_result(
            system, "bicgstab", field, SolverStatus.CONVERGED, 0, history, 1.0
        )

    shadow = residual_vector.copy()
    direction = residual_vector.copy()
    applied = np.zeros_like(residual_vector)
    rho_previous = 1.0
    alpha = 1.0
    omega = 1.0
    completed_iterations = 0
    status = SolverStatus.MAX_ITER

    for iteration in range(1, stopping.max_iterations + 1):
        rho = _finite_dot(shadow, residual_vector)
        if rho is None:
            status = SolverStatus.NONFINITE
            break
        if _dangerous_dot(shadow, residual_vector, rho):
            status = SolverStatus.BREAKDOWN
            break

        if iteration > 1:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                beta = (rho / rho_previous) * (alpha / omega)
                direction = residual_vector + beta * (direction - omega * applied)
            if not np.isfinite(beta) or not np.all(np.isfinite(direction)):
                status = SolverStatus.NONFINITE
                break

        applied = system.apply(direction)
        if not np.all(np.isfinite(applied)):
            status = SolverStatus.NONFINITE
            break
        alpha_denominator = _finite_dot(shadow, applied)
        if alpha_denominator is None:
            status = SolverStatus.NONFINITE
            break
        if _dangerous_dot(shadow, applied, alpha_denominator):
            status = SolverStatus.BREAKDOWN
            break

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            alpha = rho / alpha_denominator
            intermediate_residual = residual_vector - alpha * applied
            intermediate_interior = field[1:-1, 1:-1] + alpha * direction
        if not np.isfinite(alpha) or not np.all(
            np.isfinite((intermediate_residual, intermediate_interior))
        ):
            status = SolverStatus.NONFINITE
            break

        previous = field.copy()
        intermediate_field = field.copy()
        intermediate_field[1:-1, 1:-1] = intermediate_interior
        point = _iteration_point_from_fields(
            system, intermediate_field, previous, initial_residual_l2, iteration
        )
        if not _finite_point(point):
            status = SolverStatus.NONFINITE
            break
        if _converged(stopping, point.residual, point.relative_residual_l2):
            field = intermediate_field
            history.append(point)
            completed_iterations = iteration
            status = SolverStatus.CONVERGED
            break

        image_s = system.apply(intermediate_residual)
        if not np.all(np.isfinite(image_s)):
            status = SolverStatus.NONFINITE
            break
        omega_denominator = _finite_dot(image_s, image_s)
        if omega_denominator is None:
            status = SolverStatus.NONFINITE
            break
        if _dangerous_dot(image_s, image_s, omega_denominator):
            status = SolverStatus.BREAKDOWN
            break
        omega_numerator = _finite_dot(image_s, intermediate_residual)
        if omega_numerator is None:
            status = SolverStatus.NONFINITE
            break
        if _dangerous_dot(image_s, intermediate_residual, omega_numerator):
            status = SolverStatus.BREAKDOWN
            break

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            omega = omega_numerator / omega_denominator
            candidate_interior = intermediate_interior + omega * intermediate_residual
            next_residual = intermediate_residual - omega * image_s
        if not np.isfinite(omega) or not np.all(
            np.isfinite((candidate_interior, next_residual))
        ):
            status = SolverStatus.NONFINITE
            break

        field[1:-1, 1:-1] = candidate_interior
        point = _iteration_point_from_fields(
            system, field, previous, initial_residual_l2, iteration
        )
        if not _finite_point(point):
            field = previous
            status = SolverStatus.NONFINITE
            break
        history.append(point)
        completed_iterations = iteration
        if _converged(stopping, point.residual, point.relative_residual_l2):
            status = SolverStatus.CONVERGED
            break

        residual_vector = next_residual
        rho_previous = rho

    return _system_result(
        system,
        "bicgstab",
        field,
        status,
        completed_iterations,
        history,
        1.0,
    )


def _finite_dot(left: FloatArray, right: FloatArray) -> float | None:
    with np.errstate(over="ignore", invalid="ignore"):
        value = float(np.vdot(left, right))
    return value if np.isfinite(value) else None


def _dangerous_dot(left: FloatArray, right: FloatArray, value: float) -> bool:
    if value == 0.0:
        return True
    left_scale = float(np.max(np.abs(left)))
    right_scale = float(np.max(np.abs(right)))
    if left_scale == 0.0 or right_scale == 0.0:
        return value == 0.0
    scaled_left = left / left_scale
    scaled_right = right / right_scale
    scaled_value = float(np.vdot(scaled_left, scaled_right))
    scale = float(np.linalg.norm(scaled_left) * np.linalg.norm(scaled_right))
    return (
        not np.isfinite(scaled_value)
        or not np.isfinite(scale)
        or abs(scaled_value) <= np.finfo(np.float64).eps * scale
    )


def _invalid_cg_denominator(
    direction: FloatArray, applied: FloatArray, denominator: float
) -> bool:
    if denominator <= 0.0:
        return True
    direction_scale = float(np.max(np.abs(direction)))
    applied_scale = float(np.max(np.abs(applied)))
    if direction_scale == 0.0 or applied_scale == 0.0:
        return True
    scaled_direction = direction / direction_scale
    scaled_applied = applied / applied_scale
    scaled_denominator = float(np.vdot(scaled_direction, scaled_applied))
    norm_product = float(
        np.linalg.norm(scaled_direction) * np.linalg.norm(scaled_applied)
    )
    return (
        not np.isfinite(scaled_denominator)
        or not np.isfinite(norm_product)
        or scaled_denominator <= np.finfo(np.float64).eps * norm_product
    )


def _solve(
    problem: HeatProblem,
    criteria: StoppingCriteria | None,
    initial: FloatArray | None,
    method: str,
    *,
    jacobi: bool,
    omega: float,
    observer: Callable[[IterationPoint, float], None] | None = None,
) -> SolverResult:
    started = perf_counter()
    stopping = StoppingCriteria() if criteria is None else criteria
    if not isinstance(stopping, StoppingCriteria):
        raise TypeError("criteria must be StoppingCriteria")
    system = DiscreteHeatSystem(problem)
    field = system.prepare_field(initial)

    _, initial_residual_l2, history = _initial_diagnostics(system, field)
    initial_point = history[0]
    if observer is not None:
        observer(initial_point, perf_counter() - started)
    if not _finite_initial(initial_point):
        return _system_result(
            system, method, field, SolverStatus.NONFINITE, 0, history, omega
        )
    if _converged(
        stopping, initial_point.residual, initial_point.relative_residual_l2
    ):
        return _system_result(
            system, method, field, SolverStatus.CONVERGED, 0, history, omega
        )

    completed_iterations = 0
    status = SolverStatus.MAX_ITER
    for iteration in range(1, stopping.max_iterations + 1):
        previous = field.copy()
        finite_update = True
        with np.errstate(over="ignore", invalid="ignore"):
            if jacobi:
                candidate = system.jacobi_target(previous)
                finite_update = bool(np.all(np.isfinite(candidate)))
                if finite_update:
                    field[1:-1, 1:-1] = candidate
            else:
                finite_update = system.relax_in_place(field, omega)

        if not finite_update:
            field = previous
            status = SolverStatus.NONFINITE
            break

        completed_iterations = iteration
        point = _iteration_point_from_fields(
            system, field, previous, initial_residual_l2, iteration
        )
        history.append(point)
        if observer is not None:
            observer(point, perf_counter() - started)
        if not _finite_point(point):
            status = SolverStatus.NONFINITE
            break
        if _converged(stopping, point.residual, point.relative_residual_l2):
            status = SolverStatus.CONVERGED
            break

    return _system_result(
        system, method, field, status, completed_iterations, history, omega
    )


def _converged(
    criteria: StoppingCriteria, residual: float, relative_residual_l2: float
) -> bool:
    value = (
        residual
        if criteria.rule is StoppingRule.ABSOLUTE_MAX
        else relative_residual_l2
    )
    return value < criteria.tolerance


def _initial_diagnostics(
    system: DiscreteHeatSystem,
    field: FloatArray,
) -> tuple[FloatArray, float, list[IterationPoint]]:
    residual_vector = system.residual(field)
    residual, residual_l2_value = _residual_metrics(residual_vector)
    if residual_l2_value == 0.0:
        relative = 0.0
    elif np.isfinite(residual_l2_value):
        relative = 1.0
    else:
        relative = float("inf")
    return (
        residual_vector,
        residual_l2_value,
        [IterationPoint(0, residual, relative, None, None)],
    )


def _residual_metrics(residual_vector: FloatArray) -> tuple[float, float]:
    with np.errstate(over="ignore", invalid="ignore"):
        residual = float(np.max(np.abs(residual_vector)))
    if residual == 0.0:
        return 0.0, 0.0
    if not np.isfinite(residual):
        return residual, float("inf")
    with np.errstate(over="ignore", invalid="ignore"):
        residual_l2_value = float(
            residual * np.linalg.norm(residual_vector / residual)
        )
    return residual, residual_l2_value


def _true_iteration_point(
    system: DiscreteHeatSystem,
    field: FloatArray,
    initial_residual_l2: float,
    iteration: int,
    delta: float,
    relative_delta: float,
) -> IterationPoint:
    residual, residual_l2_value = _residual_metrics(system.residual(field))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        relative_residual_l2 = residual_l2_value / initial_residual_l2
    return IterationPoint(
        iteration,
        residual,
        relative_residual_l2,
        delta,
        relative_delta,
    )


def _iteration_point_from_fields(
    system: DiscreteHeatSystem,
    field: FloatArray,
    previous: FloatArray,
    initial_residual_l2: float,
    iteration: int,
) -> IterationPoint:
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        delta = float(np.max(np.abs(field - previous)))
        norm = float(np.max(np.abs(field)))
        relative_delta = delta / max(norm, np.finfo(np.float64).eps)
    return _true_iteration_point(
        system,
        field,
        initial_residual_l2,
        iteration,
        delta,
        relative_delta,
    )


def _finite_initial(point: IterationPoint) -> bool:
    return bool(
        np.all(np.isfinite((point.residual, point.relative_residual_l2)))
    )


def _finite_point(point: IterationPoint) -> bool:
    return bool(
        np.all(
            np.isfinite(
                (
                    point.residual,
                    point.relative_residual_l2,
                    point.delta,
                    point.relative_delta,
                )
            )
        )
    )


def _system_result(
    system: DiscreteHeatSystem,
    method: str,
    field: FloatArray,
    status: SolverStatus,
    iterations: int,
    history: list[IterationPoint],
    omega: float,
) -> SolverResult:
    return SolverResult(
        method=method,
        field=field,
        status=status,
        iterations=iterations,
        final_residual=system.residual_max(field),
        history=tuple(history),
        omega=omega if method == "sor" else None,
    )
