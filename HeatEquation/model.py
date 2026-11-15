from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray


FloatArray: TypeAlias = NDArray[np.float64]
BoundaryValue: TypeAlias = float | Callable[[float], float]
Conductivity: TypeAlias = float | Callable[[float, float], float]


def readonly_array(values: object, *, ndim: int | None = None) -> FloatArray:
    array = np.array(values, dtype=np.float64, copy=True)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"array must be {ndim}-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError("array must contain only finite values")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class BoundaryConditions:
    left: BoundaryValue
    right: BoundaryValue
    bottom: BoundaryValue
    top: BoundaryValue

    def __post_init__(self) -> None:
        for name in ("left", "right", "bottom", "top"):
            value = getattr(self, name)
            if not callable(value):
                try:
                    finite = bool(np.isfinite(value))
                except TypeError as error:
                    raise ValueError(
                        f"{name} boundary must be finite or callable"
                    ) from error
                if not finite:
                    raise ValueError(f"{name} boundary must be finite or callable")

    def evaluate(self, side: str, coordinates: FloatArray) -> FloatArray:
        value = getattr(self, side)
        try:
            if callable(value):
                evaluated = np.array(
                    [value(float(coordinate)) for coordinate in coordinates],
                    dtype=np.float64,
                )
            else:
                evaluated = np.full(coordinates.shape, value, dtype=np.float64)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError(f"{side} boundary could not be evaluated") from error
        if not np.all(np.isfinite(evaluated)):
            raise ValueError(f"{side} boundary produced a non-finite value")
        return evaluated


@dataclass(frozen=True)
class HeatProblem:
    lx: float
    ly: float
    nx: int
    ny: int
    boundaries: BoundaryConditions
    conductivity: Conductivity = 1.0
    _conductivity_values: FloatArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not np.isfinite(self.lx) or self.lx <= 0:
            raise ValueError("lx must be finite and positive")
        if not np.isfinite(self.ly) or self.ly <= 0:
            raise ValueError("ly must be finite and positive")
        for name in ("nx", "ny"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 3:
                raise ValueError(f"{name} must be at least 3")
        if not isinstance(self.boundaries, BoundaryConditions):
            raise TypeError("boundaries must be BoundaryConditions")
        if callable(self.conductivity):
            sampled = np.empty((self.ny, self.nx), dtype=np.float64)
            x_coordinates = np.linspace(0.0, self.lx, self.nx)
            y_coordinates = np.linspace(0.0, self.ly, self.ny)
            try:
                for iy, y in enumerate(y_coordinates):
                    for ix, x in enumerate(x_coordinates):
                        sampled[iy, ix] = self.conductivity(float(x), float(y))
            except Exception as error:
                raise ValueError("conductivity could not be evaluated") from error
        else:
            if isinstance(self.conductivity, (bool, str, bytes)) or not np.isscalar(
                self.conductivity
            ):
                raise ValueError("conductivity must be a finite positive scalar")
            try:
                value = float(self.conductivity)
                finite_conductivity = bool(np.isfinite(value))
            except (TypeError, ValueError) as error:
                raise ValueError("conductivity must be finite and positive") from error
            if not finite_conductivity or value <= 0:
                raise ValueError("conductivity must be finite and positive")
            object.__setattr__(self, "conductivity", value)
            sampled = np.full((self.ny, self.nx), value, dtype=np.float64)
        if not np.all(np.isfinite(sampled)) or np.any(sampled <= 0.0):
            raise ValueError("conductivity must produce finite positive values")
        object.__setattr__(self, "_conductivity_values", readonly_array(sampled, ndim=2))
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            ax = np.float64(1.0) / np.float64(self.hx) / np.float64(self.hx)
            ay = np.float64(1.0) / np.float64(self.hy) / np.float64(self.hy)
            denominator = np.float64(2.0) * (ax + ay)
        if not np.all(np.isfinite((self.hx, self.hy, ax, ay, denominator))):
            raise ValueError("grid spacing is too small for a finite-difference stencil")

    @property
    def hx(self) -> float:
        return self.lx / (self.nx - 1)

    @property
    def hy(self) -> float:
        return self.ly / (self.ny - 1)

    @property
    def conductivity_values(self) -> FloatArray:
        """Return conductivity sampled at grid nodes as a read-only array."""
        return readonly_array(self._conductivity_values, ndim=2)

    @property
    def x(self) -> FloatArray:
        return readonly_array(np.linspace(0.0, self.lx, self.nx), ndim=1)

    @property
    def y(self) -> FloatArray:
        return readonly_array(np.linspace(0.0, self.ly, self.ny), ndim=1)


@dataclass(frozen=True)
class IterationPoint:
    iteration: int
    residual: float
    relative_residual_l2: float
    delta: float | None
    relative_delta: float | None


class StoppingRule(StrEnum):
    ABSOLUTE_MAX = "absolute_max_residual"
    RELATIVE_L2 = "relative_l2_residual"


@dataclass(frozen=True)
class StoppingCriteria:
    tolerance: float = 1e-8
    max_iterations: int = 100_000
    rule: StoppingRule = StoppingRule.ABSOLUTE_MAX

    def __post_init__(self) -> None:
        if not np.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        if isinstance(self.max_iterations, bool) or not isinstance(
            self.max_iterations, int
        ):
            raise TypeError("max_iterations must be an integer")
        if self.max_iterations < 0:
            raise ValueError("max_iterations must be nonnegative")
        if not isinstance(self.rule, StoppingRule):
            raise TypeError("rule must be StoppingRule")


class SolverStatus(StrEnum):
    CONVERGED = "converged"
    MAX_ITER = "max_iter"
    NONFINITE = "nonfinite"
    BREAKDOWN = "breakdown"


@dataclass(frozen=True)
class SolverResult:
    method: str
    field: FloatArray
    status: SolverStatus
    iterations: int
    final_residual: float
    history: tuple[IterationPoint, ...]
    omega: float | None = None

    def __post_init__(self) -> None:
        field = readonly_array(self.field, ndim=2)
        object.__setattr__(self, "field", field)
        object.__setattr__(self, "history", tuple(self.history))
        if self.iterations < 0:
            raise ValueError("iterations must be nonnegative")

    @property
    def converged(self) -> bool:
        return self.status is SolverStatus.CONVERGED
