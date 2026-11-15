from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .discrete_problem import DiscreteHeatSystem, initial_field
from .model import (
    BoundaryConditions,
    HeatProblem,
    SolverResult,
    SolverStatus,
    StoppingCriteria,
    StoppingRule,
)
from .solvers import (
    solve_bicgstab,
    solve_cg,
    solve_gauss_seidel,
    solve_jacobi,
    solve_pcg,
    solve_sor,
)


CG_PCG_CONDITION_MAX_UNKNOWNS = 225
CG_PCG_DEFAULT_GRIDS = ((33, 17),)
CG_PCG_DEFAULT_GAMMAS = (1.0, 10.0, 100.0, 1000.0)


@dataclass(frozen=True)
class TimedSolverRun:
    result: SolverResult
    elapsed_seconds: float


@dataclass(frozen=True)
class PairwiseDifference:
    first: str
    second: str
    max_difference: float


@dataclass(frozen=True)
class MethodComparison:
    problem: HeatProblem
    criteria: StoppingCriteria
    runs: tuple[TimedSolverRun, ...]
    pairwise_differences: tuple[PairwiseDifference, ...]


@dataclass(frozen=True)
class SorScanPoint:
    omega: float
    iterations: int
    final_residual: float
    elapsed_seconds: float
    status: SolverStatus

    @property
    def converged(self) -> bool:
        return self.status is SolverStatus.CONVERGED


@dataclass(frozen=True)
class SorScan:
    points: tuple[SorScanPoint, ...]
    best_omega: float | None


@dataclass(frozen=True)
class SolverScalingPoint:
    grid: tuple[int, int]
    unknowns: int
    method: str
    status: SolverStatus
    iterations: int
    elapsed_seconds: float
    final_absolute_max_residual: float
    final_relative_residual_l2: float


@dataclass(frozen=True)
class SolverScalingStudy:
    criteria: StoppingCriteria
    sor_omega: float
    points: tuple[SolverScalingPoint, ...]


@dataclass(frozen=True, slots=True)
class CGPCGCase:
    problem: HeatProblem
    grid: tuple[int, int]
    gamma: float
    effective_interface_x: float
    initial: np.ndarray
    cg: TimedSolverRun
    pcg: TimedSolverRun
    max_field_difference: float | None
    condition_number: float | None
    preconditioned_condition_number: float | None

    def __post_init__(self) -> None:
        initial = np.array(self.initial, dtype=np.float64, copy=True)
        initial.setflags(write=False)
        object.__setattr__(self, "initial", initial)


@dataclass(frozen=True, slots=True)
class CGPCGStudy:
    scenario: str
    lx: float
    ly: float
    interface_x: float
    boundaries: BoundaryConditions
    grids: tuple[tuple[int, int], ...]
    gammas: tuple[float, ...]
    criteria: StoppingCriteria
    timing_policy: str
    condition_max_unknowns: int
    cases: tuple[CGPCGCase, ...]


def compare_methods(
    problem: HeatProblem,
    criteria: StoppingCriteria | None = None,
    omega: float = 1.7,
) -> MethodComparison:
    stopping = StoppingCriteria() if criteria is None else criteria
    operations = (
        lambda: solve_jacobi(problem, stopping),
        lambda: solve_gauss_seidel(problem, stopping),
        lambda: solve_sor(problem, omega, stopping),
        lambda: solve_cg(problem, stopping),
        lambda: solve_bicgstab(problem, stopping),
    )
    runs = tuple(_timed(operation) for operation in operations)
    incomplete = [run.result.method for run in runs if not run.result.converged]
    if incomplete:
        methods = ", ".join(incomplete)
        raise RuntimeError(f"cannot compare incomplete solver runs: {methods}")
    differences = tuple(
        PairwiseDifference(
            first.result.method,
            second.result.method,
            float(np.max(np.abs(first.result.field - second.result.field))),
        )
        for index, first in enumerate(runs)
        for second in runs[index + 1 :]
    )
    return MethodComparison(problem, stopping, runs, differences)


def scan_sor(
    problem: HeatProblem,
    omegas: tuple[float, ...] | list[float],
    criteria: StoppingCriteria | None = None,
) -> SorScan:
    stopping = StoppingCriteria() if criteria is None else criteria
    values = tuple(float(omega) for omega in omegas)
    if not values:
        raise ValueError("omegas must not be empty")
    if len(set(values)) != len(values):
        raise ValueError("omegas must not contain duplicates")

    points: list[SorScanPoint] = []
    for omega in values:
        run = _timed(lambda omega=omega: solve_sor(problem, omega, stopping))
        result = run.result
        points.append(
            SorScanPoint(
                omega=omega,
                iterations=result.iterations,
                final_residual=result.final_residual,
                elapsed_seconds=run.elapsed_seconds,
                status=result.status,
            )
        )
        # Only scalar data in SorScanPoint survives this iteration.

    converged = [point for point in points if point.converged]
    best = min(converged, key=lambda point: point.iterations).omega if converged else None
    return SorScan(tuple(points), best)


def run_solver_scaling(
    nx: int = 5,
    ny: int = 5,
    levels: int = 4,
    criteria: StoppingCriteria | None = None,
    sor_omega: float = 1.7,
) -> SolverScalingStudy:
    """Measure all solvers on nested smooth harmonic grids using SOR omega 1.7."""
    if isinstance(levels, bool) or not isinstance(levels, int):
        raise TypeError("levels must be an integer")
    if levels < 1:
        raise ValueError("levels must be positive")
    stopping = (
        StoppingCriteria(1e-8, 100_000, StoppingRule.RELATIVE_L2)
        if criteria is None
        else criteria
    )
    exact = lambda x, y: float(np.exp(x) * np.cos(y))
    boundaries = BoundaryConditions(
        left=lambda y: exact(0.0, y),
        right=lambda y: exact(1.0, y),
        bottom=lambda x: exact(x, 0.0),
        top=lambda x: exact(x, 1.0),
    )
    points: list[SolverScalingPoint] = []
    for _ in range(levels):
        problem = HeatProblem(1.0, 1.0, nx, ny, boundaries)
        initial = initial_field(problem)
        operations = (
            lambda: solve_jacobi(problem, stopping, initial),
            lambda: solve_gauss_seidel(problem, stopping, initial),
            lambda: solve_sor(problem, sor_omega, stopping, initial),
            lambda: solve_cg(problem, stopping, initial),
            lambda: solve_bicgstab(problem, stopping, initial),
        )
        for operation in operations:
            run = _timed(operation)
            result = run.result
            points.append(
                SolverScalingPoint(
                    grid=(problem.ny, problem.nx),
                    unknowns=(problem.nx - 2) * (problem.ny - 2),
                    method=result.method,
                    status=result.status,
                    iterations=result.iterations,
                    elapsed_seconds=run.elapsed_seconds,
                    final_absolute_max_residual=result.final_residual,
                    final_relative_residual_l2=(
                        result.history[-1].relative_residual_l2
                    ),
                )
            )
        nx, ny = 2 * (nx - 1) + 1, 2 * (ny - 1) + 1
    return SolverScalingStudy(stopping, sor_omega, tuple(points))


def run_cg_pcg_study(
    grids: tuple[tuple[int, int], ...] | list[tuple[int, int]] = CG_PCG_DEFAULT_GRIDS,
    gammas: tuple[float, ...] | list[float] = CG_PCG_DEFAULT_GAMMAS,
    criteria: StoppingCriteria | None = None,
) -> CGPCGStudy:
    """Compare CG and Jacobi-PCG for a fixed vertical two-material interface."""
    grid_values = _validate_study_grids(grids)
    gamma_values = _validate_study_gammas(gammas)
    stopping = (
        StoppingCriteria(1e-8, 100_000, StoppingRule.RELATIVE_L2)
        if criteria is None
        else criteria
    )
    if not isinstance(stopping, StoppingCriteria):
        raise TypeError("criteria must be StoppingCriteria")

    lx, ly, interface_x = 2.0, 1.0, 1.0
    boundaries = BoundaryConditions(left=0.0, right=100.0, bottom=20.0, top=60.0)
    cases: list[CGPCGCase] = []
    for nx, ny in grid_values:
        x_coordinates = np.linspace(0.0, lx, nx)
        left_x = x_coordinates[x_coordinates < interface_x][-1]
        right_x = x_coordinates[x_coordinates >= interface_x][0]
        effective_interface_x = float(0.5 * (left_x + right_x))
        for gamma in gamma_values:
            problem = HeatProblem(
                lx,
                ly,
                nx,
                ny,
                boundaries,
                conductivity=lambda x, _y, gamma=gamma: (
                    1.0 if x < interface_x else gamma
                ),
            )
            shared_initial = initial_field(problem)
            shared_initial.setflags(write=False)
            condition_number, preconditioned_condition_number = (
                _condition_estimates(problem)
            )
            cg = _timed(lambda: solve_cg(problem, stopping, shared_initial))
            pcg = _timed(lambda: solve_pcg(problem, stopping, shared_initial))
            difference = None
            if cg.result.converged and pcg.result.converged:
                difference = float(np.max(np.abs(cg.result.field - pcg.result.field)))
            cases.append(
                CGPCGCase(
                    problem=problem,
                    grid=(nx, ny),
                    gamma=gamma,
                    effective_interface_x=effective_interface_x,
                    initial=shared_initial,
                    cg=cg,
                    pcg=pcg,
                    max_field_difference=difference,
                    condition_number=condition_number,
                    preconditioned_condition_number=preconditioned_condition_number,
                )
            )
    return CGPCGStudy(
        scenario="two_material_vertical_interface",
        lx=lx,
        ly=ly,
        interface_x=interface_x,
        boundaries=boundaries,
        grids=grid_values,
        gammas=gamma_values,
        criteria=stopping,
        timing_policy=(
            "Conductivity sampling, problem construction, condition estimation, and "
            "initial-field creation are outside timing; each timed solve includes its "
            "own DiscreteHeatSystem assembly."
        ),
        condition_max_unknowns=CG_PCG_CONDITION_MAX_UNKNOWNS,
        cases=tuple(cases),
    )


def _validate_study_grids(
    grids: tuple[tuple[int, int], ...] | list[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    values = tuple(grids)
    if not values:
        raise ValueError("grids must not be empty")
    validated: list[tuple[int, int]] = []
    for grid in values:
        if not isinstance(grid, (tuple, list)) or len(grid) != 2:
            raise ValueError("each grid must be an (nx, ny) pair")
        nx, ny = grid
        if any(isinstance(value, bool) or not isinstance(value, int) for value in grid):
            raise ValueError("grid dimensions must be integers")
        if nx < 3 or ny < 3:
            raise ValueError("grid dimensions must be at least 3")
        validated.append((nx, ny))
    if len(set(validated)) != len(validated):
        raise ValueError("grids must not contain duplicates")
    return tuple(validated)


def _validate_study_gammas(
    gammas: tuple[float, ...] | list[float],
) -> tuple[float, ...]:
    raw_values = tuple(gammas)
    if not raw_values:
        raise ValueError("gammas must not be empty")
    values: list[float] = []
    for gamma in raw_values:
        if isinstance(gamma, bool):
            raise ValueError("gammas must be finite and positive")
        try:
            value = float(gamma)
        except (TypeError, ValueError) as error:
            raise ValueError("gammas must be finite and positive") from error
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("gammas must be finite and positive")
        values.append(value)
    if len(set(values)) != len(values):
        raise ValueError("gammas must not contain duplicates")
    return tuple(values)


def _condition_estimates(problem: HeatProblem) -> tuple[float | None, float | None]:
    unknowns = (problem.nx - 2) * (problem.ny - 2)
    if unknowns > CG_PCG_CONDITION_MAX_UNKNOWNS:
        return None, None
    system = DiscreteHeatSystem(problem)
    identity = np.eye(unknowns, dtype=np.float64)
    matrix = np.column_stack(
        tuple(
            system.apply(identity[:, index].reshape(system.interior_shape)).ravel()
            for index in range(unknowns)
        )
    )
    if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-12):
        raise RuntimeError("explicit interior matrix is not symmetric")
    try:
        eigenvalues = np.linalg.eigvalsh(matrix)
    except np.linalg.LinAlgError:
        return None, None
    if not np.all(np.isfinite(eigenvalues)) or eigenvalues[0] <= 0.0:
        return None, None
    inverse_diagonal = system.jacobi_precondition(
        np.ones(system.interior_shape, dtype=np.float64)
    ).ravel()
    inverse_sqrt_diagonal = np.sqrt(inverse_diagonal)
    transformed = (
        inverse_sqrt_diagonal[:, None]
        * matrix
        * inverse_sqrt_diagonal[None, :]
    )
    try:
        transformed_eigenvalues = np.linalg.eigvalsh(transformed)
    except np.linalg.LinAlgError:
        return None, None
    if (
        not np.all(np.isfinite(transformed_eigenvalues))
        or transformed_eigenvalues[0] <= 0.0
    ):
        return None, None
    condition_number = float(eigenvalues[-1] / eigenvalues[0])
    preconditioned_condition_number = float(
        transformed_eigenvalues[-1] / transformed_eigenvalues[0]
    )
    if not np.all(
        np.isfinite((condition_number, preconditioned_condition_number))
    ):
        return None, None
    return condition_number, preconditioned_condition_number


def _timed(operation: Callable[[], SolverResult]) -> TimedSolverRun:
    started = perf_counter()
    result = operation()
    return TimedSolverRun(result, perf_counter() - started)
