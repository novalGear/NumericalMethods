"""Original systems, analytic Jacobians, and scalar reductions."""

from collections.abc import Sequence
from math import cos, sin, sqrt

from ._model import Problem, Root, Vector


def _p3_y(x: float) -> float:
    return sin(x + 1) - 1.2


def _p3_residual(point: Sequence[float]) -> Vector:
    x, y = point
    return _p3_y(x) - y, 2 * x + cos(y) - 2


def _p3_jacobian(point: Sequence[float]) -> tuple[Vector, Vector]:
    x, y = point
    return (cos(x + 1), -1.0), (2.0, -sin(y))


def _p3_mapping(point: Sequence[float]) -> Vector:
    x, y = point
    return 1 - cos(y) / 2, _p3_y(x)


def _p3_lift(x: float) -> Vector:
    return x, _p3_y(x)


def _p3_reduced(x: float) -> float:
    return 2 * x + cos(_p3_y(x)) - 2


def _p4_residual(point: Sequence[float]) -> Vector:
    x, y = point
    return (x - 1.4) ** 2 - (y - 0.6) ** 2 - 1, 4.2 * x**2 + 8.8 * y**2 - 1.42


def _p4_jacobian(point: Sequence[float]) -> tuple[Vector, Vector]:
    x, y = point
    return (2 * (x - 1.4), -2 * (y - 0.6)), (8.4 * x, 17.6 * y)


def _p4_x(y: float) -> float:
    return 1.4 - sqrt(1 + (y - 0.6) ** 2)


def _ellipse_positive_y(x: float) -> float:
    return sqrt((1.42 - 4.2 * x**2) / 8.8)


def _p4_lower_map(point: Sequence[float]) -> Vector:
    x, y = point
    return _p4_x(y), -_ellipse_positive_y(x)


def _p4_upper_map(point: Sequence[float]) -> Vector:
    x, y = point
    return _p4_x(y), _ellipse_positive_y(x)


def _p4_lift(y: float) -> Vector:
    return _p4_x(y), y


def _p4_reduced(y: float) -> float:
    x = _p4_x(y)
    return 4.2 * x**2 + 8.8 * y**2 - 1.42


# P3 completeness: 2x = 2 - cos(y) forces x in [0.5, 1.5]. Substituting
# y = sin(x+1) - 1.2 gives reduced derivative 2 - sin(y)cos(x+1) ≥ 1;
# the bracket shows existence. In the fixed-point box [0.5, 0.65] ×
# [-0.30, -0.20], the image lies in [0.5, 0.523] × [-0.203, -0.20].
# The row sums of |DΦ| are bounded by sin(0.30)/2 and cos(1.5), hence q=0.15.
P3 = Problem(
    id="p3",
    title="IV.12.4 (а)",
    residual=_p3_residual,
    derivative=_p3_jacobian,
    roots=(
        Root(
            "r1", (0.5101501574507401, -0.2018384153565741), (0.5, 0.65),
            (0.63, -0.29), _p3_mapping, 0.15, True,
        ),
    ),
    bounds=((0.0, 1.75), (-0.8, 0.1)),
    tolerance=1e-3,
    reduced_residual=_p3_reduced,
    lift=_p3_lift,
)

# P4 completeness: the ellipse has |x| ≤ sqrt(1.42/4.2) < 0.59, so it
# cannot meet the right branch x ≥ 2.4. Write h(y) for the left branch.
# Then h ≤ 0.4 and −1 ≤ h'' < 0. The reduced second derivative is
# 17.6 + 8.4(h'^2 + h h'') ≥ 14.24, so at most two roots are possible.
# The two disjoint sign-changing brackets attain that count.
#
# Fixed-point boxes (lower, upper) and their image bounds:
# [-.04,.02]×[-.41,-.39] → [-.022,-.007]×[-.402,-.400]
# [.35,.37]×[.30,.33]    → [.355,.365]×[.309,.323]
# These bounds follow by extrema of |y-.6| and |x| in each box.
# |h'| = |y-.6|/sqrt(1+(y-.6)^2); |d(±ellipse_y)/dx| = 4.2|x|/(8.8|ellipse_y|).
# Each Jacobian row contains just one of these terms, giving q=.72 and .59.
P4 = Problem(
    id="p4",
    title="IV.12.6 (б)",
    residual=_p4_residual,
    derivative=_p4_jacobian,
    roots=(
        Root(
            "r1", (-0.015318147458426747, -0.4015615101056714), (-0.41, -0.39),
            (0.02, -0.39), _p4_lower_map, 0.72, True,
        ),
        Root(
            "r2", (0.3602642908063421, 0.3153065772230789), (0.30, 0.33),
            (0.35, 0.33), _p4_upper_map, 0.59, True,
        ),
    ),
    bounds=((-0.65, 0.65), (-0.48, 0.48)),
    tolerance=1e-5,
    reduced_residual=_p4_reduced,
    lift=_p4_lift,
)

SYSTEM_PROBLEMS = (P3, P4)
