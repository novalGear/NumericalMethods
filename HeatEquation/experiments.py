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
    readonly_array,
)
from .multigrid import MultigridCycle
from .solvers import (
    _solve_gauss_seidel_observed,
    _solve_multigrid_observed,
    solve_bicgstab,
    solve_cg,
    solve_gauss_seidel,
    solve_jacobi,
    solve_multigrid,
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


@dataclass(frozen=True, slots=True)
class MultigridTracePoint:
    iteration: int
    relative_residual_l2: float
    absolute_max_residual: float
    elapsed_seconds: float
    cumulative_work_fge: float


@dataclass(frozen=True, slots=True)
class ResidualSnapshot:
    method: str
    iteration: int
    work_unit: str
    residual: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "residual", readonly_array(self.residual, ndim=2))


@dataclass(frozen=True, slots=True)
class MultigridMethodRun:
    result: SolverResult
    durations: tuple[float, ...]
    median_elapsed_seconds: float
    total_work_fge: float
    trace: tuple[MultigridTracePoint, ...]


@dataclass(frozen=True, slots=True)
class MultigridStudy:
    problem: HeatProblem
    criteria: StoppingCriteria
    initial: np.ndarray
    pre_sweeps: int
    post_sweeps: int
    snapshot_steps: tuple[int, ...]
    gauss_seidel: MultigridMethodRun
    multigrid: MultigridMethodRun
    snapshots: tuple[ResidualSnapshot, ...]
    max_temperature_difference: float | None
    timing_policy: str
    work_policy: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "initial", readonly_array(self.initial, ndim=2))


@dataclass(frozen=True, slots=True)
class RepeatedSolverRun:
    result: SolverResult
    durations: tuple[float, ...]
    median_elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class SolverAgreement:
    first: str
    second: str
    max_difference: float | None


@dataclass(frozen=True, slots=True)
class AllSolverComparisonStudy:
    problem: HeatProblem
    criteria: StoppingCriteria
    initial: np.ndarray
    sor_omega: float
    pre_sweeps: int
    post_sweeps: int
    repetitions: int
    runs: tuple[RepeatedSolverRun, ...]
    pairwise_differences: tuple[SolverAgreement, ...]
    timing_policy: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "initial", readonly_array(self.initial, ndim=2))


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


def run_all_solver_comparison(
    problem: HeatProblem | None = None,
    criteria: StoppingCriteria | None = None,
    *,
    sor_omega: float = 1.7,
    pre_sweeps: int = 2,
    post_sweeps: int = 2,
    repetitions: int = 3,
) -> AllSolverComparisonStudy:
    """Compare every heat solver on one shared constant-coefficient problem."""
    if problem is None:
        problem = HeatProblem(
            2.0,
            1.0,
            65,
            65,
            BoundaryConditions(0.0, 100.0, 20.0, 60.0),
        )
    if not isinstance(problem, HeatProblem):
        raise TypeError("problem must be HeatProblem")
    stopping = (
        StoppingCriteria(1e-8, 100_000, StoppingRule.RELATIVE_L2)
        if criteria is None
        else criteria
    )
    if not isinstance(stopping, StoppingCriteria):
        raise TypeError("criteria must be StoppingCriteria")
    if stopping.rule is not StoppingRule.RELATIVE_L2:
        raise ValueError("all-solver comparison requires relative-L2 stopping")
    if isinstance(repetitions, bool) or not isinstance(repetitions, int):
        raise TypeError("repetitions must be an integer")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    if not np.isfinite(sor_omega) or not 0.0 < sor_omega < 2.0:
        raise ValueError("sor_omega must be finite and satisfy 0 < sor_omega < 2")

    cycle = MultigridCycle(
        problem, pre_sweeps=pre_sweeps, post_sweeps=post_sweeps
    )
    initial = cycle.finest_system.prepare_field()
    initial.setflags(write=False)
    operations: tuple[tuple[str, Callable[[], SolverResult]], ...] = (
        ("jacobi", lambda: solve_jacobi(problem, stopping, initial)),
        (
            "gauss_seidel",
            lambda: solve_gauss_seidel(problem, stopping, initial),
        ),
        ("sor", lambda: solve_sor(problem, sor_omega, stopping, initial)),
        ("cg", lambda: solve_cg(problem, stopping, initial)),
        ("pcg", lambda: solve_pcg(problem, stopping, initial)),
        ("bicgstab", lambda: solve_bicgstab(problem, stopping, initial)),
        (
            "multigrid",
            lambda: solve_multigrid(
                problem,
                stopping,
                initial,
                pre_sweeps=pre_sweeps,
                post_sweeps=post_sweeps,
            ),
        ),
    )
    samples: dict[str, list[TimedSolverRun]] = {
        method: [] for method, _ in operations
    }
    for repetition in range(repetitions):
        offset = repetition * len(operations) // repetitions
        scheduled = operations[offset:] + operations[:offset]
        for method, operation in scheduled:
            samples[method].append(_timed(operation))

    runs = tuple(
        RepeatedSolverRun(
            result=samples[method][0].result,
            durations=tuple(sample.elapsed_seconds for sample in samples[method]),
            median_elapsed_seconds=float(
                np.median([sample.elapsed_seconds for sample in samples[method]])
            ),
        )
        for method, _ in operations
    )
    differences = tuple(
        SolverAgreement(
            first.result.method,
            second.result.method,
            (
                float(np.max(np.abs(first.result.field - second.result.field)))
                if first.result.converged and second.result.converged
                else None
            ),
        )
        for index, first in enumerate(runs)
        for second in runs[index + 1 :]
    )
    return AllSolverComparisonStudy(
        problem=problem,
        criteria=stopping,
        initial=initial,
        sor_omega=float(sor_omega),
        pre_sweeps=pre_sweeps,
        post_sweeps=post_sweeps,
        repetitions=repetitions,
        runs=runs,
        pairwise_differences=differences,
        timing_policy=(
            f"Rotating-order round-robin median of {repetitions} independent "
            "solves; solver and multigrid hierarchy setup included, plotting "
            "and serialization excluded. Algorithmic iteration counts are "
            "method-specific. Starting positions are spread across the solver "
            "list; complete positional balance requires repetitions in a "
            "multiple of seven."
        ),
    )


def run_multigrid_study(
    problem: HeatProblem | None = None,
    criteria: StoppingCriteria | None = None,
    *,
    pre_sweeps: int = 2,
    post_sweeps: int = 2,
    snapshot_steps: tuple[int, ...] = (5, 10, 20, 40, 80),
    repetitions: int = 3,
) -> MultigridStudy:
    """Compare ordinary GS and geometric multigrid on one fixed grid."""
    if problem is None:
        problem = HeatProblem(
            2.0,
            1.0,
            65,
            65,
            BoundaryConditions(0.0, 100.0, 20.0, 60.0),
        )
    if not isinstance(problem, HeatProblem):
        raise TypeError("problem must be HeatProblem")
    stopping = (
        StoppingCriteria(1e-8, 100_000, StoppingRule.RELATIVE_L2)
        if criteria is None
        else criteria
    )
    if not isinstance(stopping, StoppingCriteria):
        raise TypeError("criteria must be StoppingCriteria")
    if isinstance(repetitions, bool) or not isinstance(repetitions, int):
        raise TypeError("repetitions must be an integer")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    steps = tuple(snapshot_steps)
    if (
        not steps
        or any(isinstance(step, bool) or not isinstance(step, int) for step in steps)
        or any(step <= 0 for step in steps)
        or tuple(sorted(set(steps))) != steps
    ):
        raise ValueError("snapshot_steps must be unique increasing positive integers")

    # Construction validates the hierarchy before starting any benchmark.
    cycle = MultigridCycle(
        problem, pre_sweeps=pre_sweeps, post_sweeps=post_sweeps
    )
    initial = cycle.finest_system.prepare_field()
    initial.setflags(write=False)

    unknowns = (problem.nx - 2) * (problem.ny - 2)
    mg_work_per_cycle = cycle.work_units_per_cycle + unknowns
    gs_trace: list[MultigridTracePoint] = []
    mg_trace: list[MultigridTracePoint] = []

    def observe_gs(point, elapsed_seconds: float) -> None:
        gs_trace.append(
            MultigridTracePoint(
                point.iteration,
                point.relative_residual_l2,
                point.residual,
                elapsed_seconds,
                1.0 + 2.0 * point.iteration,
            )
        )

    def observe_mg(point, elapsed_seconds: float) -> None:
        mg_trace.append(
            MultigridTracePoint(
                point.iteration,
                point.relative_residual_l2,
                point.residual,
                elapsed_seconds,
                1.0 + point.iteration * mg_work_per_cycle / unknowns,
            )
        )

    gs_timing_values = [
        _timed(
            lambda: _solve_gauss_seidel_observed(
                problem, stopping, initial, observe_gs
            )
        )
    ]
    gs_timing_values.extend(
        _timed(lambda: solve_gauss_seidel(problem, stopping, initial))
        for _ in range(repetitions - 1)
    )
    mg_timing_values = [
        _timed(
            lambda: _solve_multigrid_observed(
                problem,
                stopping,
                initial,
                pre_sweeps=pre_sweeps,
                post_sweeps=post_sweeps,
                observer=observe_mg,
            )
        )
    ]
    mg_timing_values.extend(
        _timed(
            lambda: solve_multigrid(
                problem,
                stopping,
                initial,
                pre_sweeps=pre_sweeps,
                post_sweeps=post_sweeps,
            )
        )
        for _ in range(repetitions - 1)
    )
    gs_timings = tuple(gs_timing_values)
    mg_timings = tuple(mg_timing_values)
    gs_result = gs_timings[0].result
    mg_result = mg_timings[0].result

    _, gs_snapshots = _fixed_step_trace(
        problem,
        initial,
        "gauss_seidel",
        steps,
        pre_sweeps,
        post_sweeps,
    )
    _, mg_snapshots = _fixed_step_trace(
        problem,
        initial,
        "multigrid",
        steps,
        pre_sweeps,
        post_sweeps,
    )
    gs_run = MultigridMethodRun(
        result=gs_result,
        durations=tuple(run.elapsed_seconds for run in gs_timings),
        median_elapsed_seconds=float(
            np.median([run.elapsed_seconds for run in gs_timings])
        ),
        total_work_fge=1.0 + 2.0 * gs_result.iterations,
        trace=tuple(gs_trace),
    )
    mg_run = MultigridMethodRun(
        result=mg_result,
        durations=tuple(run.elapsed_seconds for run in mg_timings),
        median_elapsed_seconds=float(
            np.median([run.elapsed_seconds for run in mg_timings])
        ),
        total_work_fge=1.0 + mg_result.iterations * mg_work_per_cycle / unknowns,
        trace=tuple(mg_trace),
    )
    return MultigridStudy(
        problem=problem,
        criteria=stopping,
        initial=initial,
        pre_sweeps=pre_sweeps,
        post_sweeps=post_sweeps,
        snapshot_steps=steps,
        gauss_seidel=gs_run,
        multigrid=mg_run,
        snapshots=gs_snapshots + mg_snapshots,
        max_temperature_difference=(
            float(np.max(np.abs(gs_result.field - mg_result.field)))
            if gs_result.converged and mg_result.converged
            else None
        ),
        timing_policy=(
            f"Median of {repetitions} independent solves; solver and hierarchy "
            "setup included, plotting and serialization excluded."
        ),
        work_policy=(
            "One unit per interior GS update, residual stencil evaluation, "
            "restriction output, prolongation/correction output, or scalar "
            "coarse solve; cumulative units are divided by fine-grid unknowns."
        ),
    )


def _fixed_step_trace(
    problem: HeatProblem,
    initial: np.ndarray,
    method: str,
    snapshot_steps: tuple[int, ...],
    pre_sweeps: int,
    post_sweeps: int,
) -> tuple[tuple[MultigridTracePoint, ...], tuple[ResidualSnapshot, ...]]:
    started = perf_counter()
    cycle = (
        MultigridCycle(
            problem, pre_sweeps=pre_sweeps, post_sweeps=post_sweeps
        )
        if method == "multigrid"
        else None
    )
    system = cycle.finest_system if cycle is not None else DiscreteHeatSystem(problem)
    field = system.prepare_field(initial)
    initial_residual = system.residual(field)
    initial_l2 = _stable_l2(initial_residual)
    unknowns = initial_residual.size
    trace = [
        MultigridTracePoint(
            0,
            0.0 if initial_l2 == 0.0 else 1.0,
            float(np.max(np.abs(initial_residual))),
            perf_counter() - started,
            0.0,
        )
    ]
    snapshots: list[ResidualSnapshot] = []
    cumulative_work = 0
    selected_steps = set(snapshot_steps)
    for iteration in range(1, snapshot_steps[-1] + 1):
        if cycle is None:
            finite = system.relax_in_place(field, 1.0)
            step_work = unknowns
            work_unit = "GS sweep"
        else:
            outcome = cycle.apply(field[1:-1, 1:-1])
            finite = outcome.finite
            step_work = outcome.work_units
            work_unit = "V-cycle"
        if not finite:
            raise RuntimeError(f"{method} fixed-step diagnostic became non-finite")
        residual = system.residual(field)
        if not np.all(np.isfinite(residual)):
            raise RuntimeError(f"{method} fixed-step residual became non-finite")
        cumulative_work += step_work + unknowns
        residual_l2 = _stable_l2(residual)
        relative = 0.0 if initial_l2 == 0.0 else residual_l2 / initial_l2
        trace.append(
            MultigridTracePoint(
                iteration,
                relative,
                float(np.max(np.abs(residual))),
                perf_counter() - started,
                cumulative_work / unknowns,
            )
        )
        if iteration in selected_steps:
            snapshots.append(
                ResidualSnapshot(method, iteration, work_unit, residual)
            )
    return tuple(trace), tuple(snapshots)


def _stable_l2(values: np.ndarray) -> float:
    scale = float(np.max(np.abs(values)))
    if scale == 0.0:
        return 0.0
    if not np.isfinite(scale):
        return float("inf")
    return float(scale * np.linalg.norm(values / scale))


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
