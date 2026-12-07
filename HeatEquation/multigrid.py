from dataclasses import dataclass

import numpy as np

from .discrete_problem import DiscreteHeatSystem
from .model import BoundaryConditions, FloatArray, HeatProblem


@dataclass(frozen=True, slots=True)
class CycleOutcome:
    finite: bool
    work_units: int


class MultigridBreakdownError(RuntimeError):
    pass


class _MultigridNonfiniteError(RuntimeError):
    pass


def _restrict_full_weighting(fine: FloatArray) -> FloatArray:
    """Restrict an interior residual using zero boundary extension."""
    values = np.asarray(fine, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("fine residual must be two-dimensional")
    if values.shape[0] < 3 or values.shape[1] < 3:
        raise ValueError("fine residual must contain at least 3 by 3 unknowns")
    if values.shape[0] % 2 == 0 or values.shape[1] % 2 == 0:
        raise ValueError("fine residual dimensions must be odd")
    if not np.all(np.isfinite(values)):
        raise ValueError("fine residual must contain only finite values")

    full = np.pad(values, 1)
    center = full[2:-1:2, 2:-1:2]
    axial = (
        full[2:-1:2, 1:-2:2]
        + full[2:-1:2, 3::2]
        + full[1:-2:2, 2:-1:2]
        + full[3::2, 2:-1:2]
    )
    diagonal = (
        full[1:-2:2, 1:-2:2]
        + full[1:-2:2, 3::2]
        + full[3::2, 1:-2:2]
        + full[3::2, 3::2]
    )
    return (4.0 * center + 2.0 * axial + diagonal) / 16.0


def _prolong_bilinear(coarse: FloatArray) -> FloatArray:
    """Prolong an interior correction with implicit zero Dirichlet boundaries."""
    values = np.asarray(coarse, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("coarse correction must be two-dimensional")
    if values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError("coarse correction must not be empty")
    if not np.all(np.isfinite(values)):
        raise ValueError("coarse correction must contain only finite values")

    coarse_full = np.pad(values, 1)
    fine_full = np.zeros(
        (2 * (coarse_full.shape[0] - 1) + 1, 2 * (coarse_full.shape[1] - 1) + 1),
        dtype=np.float64,
    )
    fine_full[::2, ::2] = coarse_full
    fine_full[::2, 1::2] = 0.5 * (coarse_full[:, :-1] + coarse_full[:, 1:])
    fine_full[1::2, ::2] = 0.5 * (coarse_full[:-1, :] + coarse_full[1:, :])
    fine_full[1::2, 1::2] = 0.25 * (
        coarse_full[:-1, :-1]
        + coarse_full[:-1, 1:]
        + coarse_full[1:, :-1]
        + coarse_full[1:, 1:]
    )
    return fine_full[1:-1, 1:-1]


class MultigridCycle:
    """One-solve hierarchy implementing correction-form geometric V-cycles."""

    def __init__(
        self,
        problem: HeatProblem,
        *,
        pre_sweeps: int = 2,
        post_sweeps: int = 2,
    ) -> None:
        _validate_sweep_count("pre_sweeps", pre_sweeps)
        _validate_sweep_count("post_sweeps", post_sweeps)
        _validate_problem(problem)

        conductivity = float(problem.conductivity_values[0, 0])
        zero_boundaries = BoundaryConditions(0.0, 0.0, 0.0, 0.0)
        systems = [DiscreteHeatSystem(problem)]
        nodes = problem.nx
        while nodes > 3:
            nodes = (nodes + 1) // 2
            correction_problem = HeatProblem(
                problem.lx,
                problem.ly,
                nodes,
                nodes,
                zero_boundaries,
                conductivity,
            )
            systems.append(DiscreteHeatSystem(correction_problem))

        self._systems = tuple(systems)
        self.pre_sweeps = pre_sweeps
        self.post_sweeps = post_sweeps

    @property
    def finest_system(self) -> DiscreteHeatSystem:
        return self._systems[0]

    @property
    def work_units_per_cycle(self) -> int:
        """Return deterministic estimated stencil work for one V-cycle."""
        work = self._systems[-1].interior_shape[0] * self._systems[-1].interior_shape[1]
        for system in reversed(self._systems[:-1]):
            unknowns = system.interior_shape[0] * system.interior_shape[1]
            coarse_unknowns = (
                (system.interior_shape[0] - 1) // 2
            ) * ((system.interior_shape[1] - 1) // 2)
            work += (
                self.pre_sweeps + self.post_sweeps + 2
            ) * unknowns + coarse_unknowns
        return work

    def apply(self, interior: FloatArray, rhs: FloatArray | None = None) -> CycleOutcome:
        values = np.asarray(interior)
        source = self.finest_system.interior_rhs if rhs is None else np.asarray(rhs)
        if values.shape != self.finest_system.interior_shape:
            raise ValueError(
                f"interior must have shape {self.finest_system.interior_shape}"
            )
        if source.shape != self.finest_system.interior_shape:
            raise ValueError(f"rhs must have shape {self.finest_system.interior_shape}")
        if not np.issubdtype(values.dtype, np.floating) or not values.flags.writeable:
            raise ValueError("interior must be a writable floating-point array")
        if np.shares_memory(values, source):
            raise ValueError("interior and rhs must not overlap")
        if not np.all(np.isfinite(values)) or not np.all(np.isfinite(source)):
            return CycleOutcome(False, 0)
        try:
            work_units = self._visit(0, values, source)
        except _MultigridNonfiniteError:
            return CycleOutcome(False, 0)
        return CycleOutcome(True, work_units)

    def _visit(
        self, level: int, approximation: FloatArray, rhs: FloatArray
    ) -> int:
        system = self._systems[level]
        unknowns = approximation.size
        if level + 1 == len(self._systems):
            try:
                solution = system.jacobi_precondition(rhs)
            except (FloatingPointError, ValueError) as error:
                raise MultigridBreakdownError("coarsest solve failed") from error
            if not np.all(np.isfinite(solution)):
                raise _MultigridNonfiniteError("coarsest solve was non-finite")
            approximation[...] = solution
            return unknowns

        work = 0
        for _ in range(self.pre_sweeps):
            if not system.relax_interior_in_place(approximation, rhs):
                raise _MultigridNonfiniteError("pre-smoothing failed")
            work += unknowns

        residual = system.residual_from_interior(approximation, rhs)
        work += unknowns
        if not np.all(np.isfinite(residual)):
            raise _MultigridNonfiniteError("residual evaluation failed")
        coarse_rhs = _restrict_full_weighting(residual)
        work += coarse_rhs.size
        coarse_correction = np.zeros_like(coarse_rhs)
        work += self._visit(level + 1, coarse_correction, coarse_rhs)

        correction = _prolong_bilinear(coarse_correction)
        with np.errstate(over="ignore", invalid="ignore"):
            approximation += correction
        work += unknowns
        if not np.all(np.isfinite(approximation)):
            raise _MultigridNonfiniteError("correction update failed")

        for _ in range(self.post_sweeps):
            if not system.relax_interior_in_place(approximation, rhs):
                raise _MultigridNonfiniteError("post-smoothing failed")
            work += unknowns
        return work


def _validate_problem(problem: HeatProblem) -> None:
    if not isinstance(problem, HeatProblem):
        raise TypeError("problem must be HeatProblem")
    if problem.nx != problem.ny or not _is_power_of_two(problem.nx - 1):
        raise ValueError("multigrid requires equal nested dimensions 2^m + 1")
    conductivity = problem.conductivity_values
    if not np.all(conductivity == conductivity[0, 0]):
        raise ValueError("multigrid requires spatially constant conductivity")


def _validate_sweep_count(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")


def _is_power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0
