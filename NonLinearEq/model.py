from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum


Point = float | tuple[float, ...]
Callback = Callable[[float], object] | Callable[[tuple[float, ...]], object]


class SolverStatus(StrEnum):
    CONVERGED = "converged"
    MAX_ITER = "max_iter"
    INVALID_BRACKET = "invalid_bracket"
    BREAKDOWN = "breakdown"
    STAGNATED = "stagnated"
    DOMAIN_ERROR = "domain_error"
    NONFINITE = "nonfinite"


@dataclass(frozen=True)
class Bisection:
    a: float
    b: float
    x_tol: float = 1e-10


@dataclass(frozen=True)
class FixedPoint:
    x0: Point
    mapping: Callback
    contraction: float | None = None


@dataclass(frozen=True)
class Newton:
    x0: Point
    derivative: Callback


@dataclass(frozen=True)
class ModifiedNewton:
    x0: Point
    derivative: Callback


@dataclass(frozen=True)
class IterationRecord:
    iteration: int
    solution: Point
    residual_norm: float
    step_norm: float | None = None
    error_bound: float | None = None


@dataclass(frozen=True)
class SolverCounts:
    function_evaluations: int = 0
    map_evaluations: int = 0
    derivative_evaluations: int = 0
    factorizations: int = 0
    linear_solves: int = 0


@dataclass(frozen=True)
class SolverResult:
    solution: Point | None
    status: SolverStatus
    iterations: int
    reason: str
    history: tuple[IterationRecord, ...]
    counts: SolverCounts
