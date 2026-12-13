"""Immutable case data shared by the experiment drivers."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

Vector = tuple[float, float]
Point = float | Vector
Interval = tuple[float, float]
ScalarFunction = Callable[[float], float]
VectorFunction = Callable[[Sequence[float]], Vector]
Jacobian = Callable[[Sequence[float]], tuple[Vector, Vector]]


@dataclass(frozen=True)
class Root:
    """One isolated root; its ID is local to the problem.

    ``bracket`` is in the input coordinate of ``Problem.lift``. The mapping
    takes an original-coordinate iterate. ``contraction`` bounds its Lipschitz
    constant on the root's stated invariant interval or box (infinity norm).
    """

    id: str
    reference: Point
    bracket: Interval
    initial: Point
    mapping: ScalarFunction | VectorFunction
    contraction: float | None = None
    comparison: bool = False


@dataclass(frozen=True)
class Problem:
    """Original equations and the scalar interface required by bisection.

    ``bounds`` are the plotting/basin axis ranges; ``tolerance`` is an
    absolute solution error in original coordinates (infinity norm).
    All provided lifts are 1-Lipschitz in this norm.
    """

    id: str
    title: str
    residual: ScalarFunction | VectorFunction
    derivative: ScalarFunction | Jacobian
    roots: tuple[Root, ...]
    bounds: tuple[Interval, ...]
    tolerance: float
    reduced_residual: ScalarFunction
    lift: Callable[[float], Point]
    divergent_mapping: ScalarFunction | None = None
