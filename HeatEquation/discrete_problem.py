from dataclasses import dataclass

import numpy as np

from .model import FloatArray, HeatProblem, readonly_array


def apply_boundary_conditions(problem: HeatProblem) -> FloatArray:
    """Create a field with fixed Dirichlet data and adjacent-side corner averages."""
    field = np.zeros((problem.ny, problem.nx), dtype=np.float64)
    left = problem.boundaries.evaluate("left", problem.y)
    right = problem.boundaries.evaluate("right", problem.y)
    bottom = problem.boundaries.evaluate("bottom", problem.x)
    top = problem.boundaries.evaluate("top", problem.x)
    field[:, 0], field[:, -1] = left, right
    field[0, :], field[-1, :] = bottom, top
    # Weighted addition avoids overflowing when both adjacent values are large.
    field[0, 0] = 0.5 * left[0] + 0.5 * bottom[0]
    field[0, -1] = 0.5 * right[0] + 0.5 * bottom[-1]
    field[-1, 0] = 0.5 * left[-1] + 0.5 * top[0]
    field[-1, -1] = 0.5 * right[-1] + 0.5 * top[-1]
    if not np.all(np.isfinite(field)):
        raise ValueError("boundary construction produced a non-finite corner value")
    return readonly_array(field, ndim=2)


def initial_field(problem: HeatProblem) -> FloatArray:
    return DiscreteHeatSystem(problem).prepare_field()


@dataclass(frozen=True, slots=True)
class _StencilCoefficients:
    interior_shape: tuple[int, int]
    west: FloatArray
    east: FloatArray
    south: FloatArray
    north: FloatArray
    diagonal: FloatArray
    normalized_west: FloatArray
    normalized_east: FloatArray
    normalized_south: FloatArray
    normalized_north: FloatArray

    def apply(self, interior: FloatArray) -> FloatArray:
        values = np.asarray(interior, dtype=np.float64)
        if values.shape != self.interior_shape:
            raise ValueError(f"interior must have shape {self.interior_shape}")
        with np.errstate(over="ignore", invalid="ignore"):
            result = self.diagonal * values
            result[:, :-1] -= self.east[:, :-1] * values[:, 1:]
            result[:, 1:] -= self.west[:, 1:] * values[:, :-1]
            result[:-1, :] -= self.north[:-1, :] * values[1:, :]
            result[1:, :] -= self.south[1:, :] * values[:-1, :]
        return result


def _assemble_stencil(problem: HeatProblem) -> _StencilCoefficients:
    if not isinstance(problem, HeatProblem):
        raise TypeError("problem must be HeatProblem")
    conductivity = problem.conductivity_values
    center = conductivity[1:-1, 1:-1]
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        inverse_hx_squared = (
            np.float64(1.0) / np.float64(problem.hx) / np.float64(problem.hx)
        )
        inverse_hy_squared = (
            np.float64(1.0) / np.float64(problem.hy) / np.float64(problem.hy)
        )
        west = _harmonic_mean(center, conductivity[1:-1, :-2]) * inverse_hx_squared
        east = _harmonic_mean(center, conductivity[1:-1, 2:]) * inverse_hx_squared
        south = _harmonic_mean(center, conductivity[:-2, 1:-1]) * inverse_hy_squared
        north = _harmonic_mean(center, conductivity[2:, 1:-1]) * inverse_hy_squared
        diagonal = west + east + south + north
        normalized_west = west / diagonal
        normalized_east = east / diagonal
        normalized_south = south / diagonal
        normalized_north = north / diagonal
    coefficients = (
        west,
        east,
        south,
        north,
        diagonal,
        normalized_west,
        normalized_east,
        normalized_south,
        normalized_north,
    )
    if not all(
        np.all(np.isfinite(values) & (values > 0.0)) for values in coefficients
    ):
        raise ValueError("conductivity and grid must produce a positive finite stencil")
    readonly = tuple(readonly_array(values, ndim=2) for values in coefficients)
    return _StencilCoefficients((problem.ny - 2, problem.nx - 2), *readonly)


@dataclass(frozen=True, slots=True, init=False)
class DiscreteHeatSystem:
    """Immutable matrix-free discretization for one solver invocation."""

    problem: HeatProblem
    _boundary: FloatArray
    _stencil: _StencilCoefficients

    def __init__(self, problem: HeatProblem) -> None:
        if not isinstance(problem, HeatProblem):
            raise TypeError("problem must be HeatProblem")
        stencil = _assemble_stencil(problem)
        boundary = apply_boundary_conditions(problem)
        object.__setattr__(self, "problem", problem)
        object.__setattr__(self, "_boundary", boundary)
        object.__setattr__(self, "_stencil", stencil)

    @property
    def interior_shape(self) -> tuple[int, int]:
        return self.problem.ny - 2, self.problem.nx - 2

    @property
    def interior_rhs(self) -> FloatArray:
        """Return the RHS induced by physical Dirichlet boundaries."""
        boundary_only = np.array(self._boundary, copy=True)
        return readonly_array(self.residual(boundary_only), ndim=2)

    def prepare_field(self, initial: FloatArray | None = None) -> FloatArray:
        if initial is None:
            field = np.array(self._boundary, copy=True)
            boundary_values = np.concatenate(
                (field[0], field[-1], field[1:-1, 0], field[1:-1, -1])
            )
            scale = float(np.max(np.abs(boundary_values)))
            mean = (
                0.0
                if scale == 0.0
                else scale * float(np.mean(boundary_values / scale))
            )
            if not np.isfinite(mean):
                raise ValueError("boundary values do not have a finite initial mean")
            field[1:-1, 1:-1] = mean
            return field
        field = np.array(initial, dtype=np.float64, copy=True)
        expected = (self.problem.ny, self.problem.nx)
        if field.shape != expected:
            raise ValueError(f"initial field must have shape {expected}")
        if not np.all(np.isfinite(field)):
            raise ValueError("initial field must contain only finite values")
        field[0, :], field[-1, :] = self._boundary[0, :], self._boundary[-1, :]
        field[:, 0], field[:, -1] = self._boundary[:, 0], self._boundary[:, -1]
        return field

    def apply(self, interior: FloatArray) -> FloatArray:
        return self._stencil.apply(interior)

    def residual_from_interior(
        self, interior: FloatArray, rhs: FloatArray | None = None
    ) -> FloatArray:
        """Return ``rhs - A*x`` without representing boundary unknowns."""
        values = np.asarray(interior, dtype=np.float64)
        if values.shape != self.interior_shape:
            raise ValueError(f"interior must have shape {self.interior_shape}")
        source = self.interior_rhs if rhs is None else np.asarray(rhs, dtype=np.float64)
        if source.shape != self.interior_shape:
            raise ValueError(f"rhs must have shape {self.interior_shape}")
        with np.errstate(over="ignore", invalid="ignore"):
            return source - self.apply(values)

    def residual(self, field: FloatArray) -> FloatArray:
        values = np.asarray(field, dtype=np.float64)
        expected = (self.problem.ny, self.problem.nx)
        if values.shape != expected:
            raise ValueError(f"field must have shape {expected}")
        center = values[1:-1, 1:-1]
        with np.errstate(over="ignore", invalid="ignore"):
            return -(
                self._stencil.west * (center - values[1:-1, :-2])
                + self._stencil.east * (center - values[1:-1, 2:])
                + self._stencil.south * (center - values[:-2, 1:-1])
                + self._stencil.north * (center - values[2:, 1:-1])
            )

    def residual_max(self, field: FloatArray) -> float:
        with np.errstate(over="ignore", invalid="ignore"):
            return float(np.max(np.abs(self.residual(field))))

    def residual_l2(self, field: FloatArray) -> float:
        residual = self.residual(field)
        scale = float(np.max(np.abs(residual)))
        if scale == 0.0:
            return 0.0
        if not np.isfinite(scale):
            return float("inf")
        with np.errstate(over="ignore", invalid="ignore"):
            return float(scale * np.linalg.norm(residual / scale))

    def jacobi_target(self, field: FloatArray) -> FloatArray:
        values = np.asarray(field, dtype=np.float64)
        expected = (self.problem.ny, self.problem.nx)
        if values.shape != expected:
            raise ValueError(f"field must have shape {expected}")
        physical = np.array(values, copy=True)
        physical[0, :], physical[-1, :] = self._boundary[0, :], self._boundary[-1, :]
        physical[:, 0], physical[:, -1] = self._boundary[:, 0], self._boundary[:, -1]
        with np.errstate(over="ignore", invalid="ignore"):
            return (
                self._stencil.normalized_west * physical[1:-1, :-2]
                + self._stencil.normalized_east * physical[1:-1, 2:]
                + self._stencil.normalized_south * physical[:-2, 1:-1]
                + self._stencil.normalized_north * physical[2:, 1:-1]
            )

    def local_equilibrium(self, field: FloatArray, iy: int, ix: int) -> float:
        values = np.asarray(field, dtype=np.float64)
        expected = (self.problem.ny, self.problem.nx)
        if values.shape != expected:
            raise ValueError(f"field must have shape {expected}")
        if not 1 <= iy < self.problem.ny - 1 or not 1 <= ix < self.problem.nx - 1:
            raise IndexError("local equilibrium requires an interior node")
        row, column = iy - 1, ix - 1
        west_value = self._boundary[iy, ix - 1] if ix == 1 else values[iy, ix - 1]
        east_value = (
            self._boundary[iy, ix + 1]
            if ix == self.problem.nx - 2
            else values[iy, ix + 1]
        )
        south_value = self._boundary[iy - 1, ix] if iy == 1 else values[iy - 1, ix]
        north_value = (
            self._boundary[iy + 1, ix]
            if iy == self.problem.ny - 2
            else values[iy + 1, ix]
        )
        with np.errstate(over="ignore", invalid="ignore"):
            value = (
                self._stencil.normalized_west[row, column] * west_value
                + self._stencil.normalized_east[row, column] * east_value
                + self._stencil.normalized_south[row, column] * south_value
                + self._stencil.normalized_north[row, column] * north_value
            )
        return float(value)

    def relax_in_place(self, field: FloatArray, omega: float) -> bool:
        """Apply one row-major GS/SOR sweep, rolling back a non-finite update."""
        values = np.asarray(field)
        expected = (self.problem.ny, self.problem.nx)
        if values.shape != expected:
            raise ValueError(f"field must have shape {expected}")
        if not np.issubdtype(values.dtype, np.floating) or not values.flags.writeable:
            raise ValueError("field must be a writable floating-point array")
        if not np.isfinite(omega) or not 0.0 < omega < 2.0:
            raise ValueError("omega must be finite and satisfy 0 < omega < 2")
        if not np.all(np.isfinite(values)):
            return False

        previous_interior = values[1:-1, 1:-1].copy()
        with np.errstate(over="ignore", invalid="ignore"):
            for iy in range(1, self.problem.ny - 1):
                row = iy - 1
                for ix in range(1, self.problem.nx - 1):
                    column = ix - 1
                    equilibrium = (
                        self._stencil.normalized_west[row, column]
                        * values[iy, ix - 1]
                        + self._stencil.normalized_east[row, column]
                        * values[iy, ix + 1]
                        + self._stencil.normalized_south[row, column]
                        * values[iy - 1, ix]
                        + self._stencil.normalized_north[row, column]
                        * values[iy + 1, ix]
                    )
                    candidate = values[iy, ix] + omega * (
                        equilibrium - values[iy, ix]
                    )
                    if not np.isfinite(candidate):
                        values[1:-1, 1:-1] = previous_interior
                        return False
                    values[iy, ix] = candidate
        return True

    def relax_interior_in_place(
        self,
        interior: FloatArray,
        rhs: FloatArray,
        *,
        omega: float = 1.0,
    ) -> bool:
        """Apply one in-place GS/SOR sweep to ``A*x = rhs``."""
        values = np.asarray(interior)
        source = np.asarray(rhs, dtype=np.float64)
        if values.shape != self.interior_shape:
            raise ValueError(f"interior must have shape {self.interior_shape}")
        if source.shape != self.interior_shape:
            raise ValueError(f"rhs must have shape {self.interior_shape}")
        if not np.issubdtype(values.dtype, np.floating) or not values.flags.writeable:
            raise ValueError("interior must be a writable floating-point array")
        if not np.isfinite(omega) or not 0.0 < omega < 2.0:
            raise ValueError("omega must be finite and satisfy 0 < omega < 2")
        if not np.all(np.isfinite(values)) or not np.all(np.isfinite(source)):
            return False

        previous_interior = values.copy()
        rows, columns = self.interior_shape
        with np.errstate(over="ignore", invalid="ignore"):
            for row in range(rows):
                for column in range(columns):
                    numerator = source[row, column]
                    if column > 0:
                        numerator += self._stencil.west[row, column] * values[
                            row, column - 1
                        ]
                    if column + 1 < columns:
                        numerator += self._stencil.east[row, column] * values[
                            row, column + 1
                        ]
                    if row > 0:
                        numerator += self._stencil.south[row, column] * values[
                            row - 1, column
                        ]
                    if row + 1 < rows:
                        numerator += self._stencil.north[row, column] * values[
                            row + 1, column
                        ]
                    equilibrium = numerator / self._stencil.diagonal[row, column]
                    candidate = values[row, column] + omega * (
                        equilibrium - values[row, column]
                    )
                    if not np.isfinite(candidate):
                        values[...] = previous_interior
                        return False
                    values[row, column] = candidate
        return True

    def jacobi_precondition(self, residual: FloatArray) -> FloatArray:
        values = np.asarray(residual, dtype=np.float64)
        if values.shape != self.interior_shape:
            raise ValueError(f"residual must have shape {self.interior_shape}")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return values / self._stencil.diagonal


def apply_interior_operator(problem: HeatProblem, interior: FloatArray) -> FloatArray:
    """Apply the linear interior operator with zero boundary extension."""
    return _assemble_stencil(problem).apply(interior)


def interior_residual(problem: HeatProblem, field: FloatArray) -> FloatArray:
    """Return b - A*u for the interior Dirichlet system."""
    return DiscreteHeatSystem(problem).residual(field)


def _harmonic_mean(left: FloatArray, right: FloatArray) -> FloatArray:
    low = np.minimum(left, right)
    high = np.maximum(left, right)
    with np.errstate(under="ignore"):
        ratio = low / high
    return low / (0.5 + 0.5 * ratio)


def residual_max(problem: HeatProblem, field: FloatArray) -> float:
    return DiscreteHeatSystem(problem).residual_max(field)


def residual_l2(problem: HeatProblem, field: FloatArray) -> float:
    """Return the Euclidean norm of the true interior PDE residual."""
    return DiscreteHeatSystem(problem).residual_l2(field)
