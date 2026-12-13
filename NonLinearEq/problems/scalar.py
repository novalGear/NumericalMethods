"""The two scalar equations and fixed-point maps on their root intervals."""

from math import cos, exp, log, pi, sin

from ._model import Problem, Root


def _identity(x: float) -> float:
    return x


def _p1(x: float) -> float:
    return (x - 3) * cos(x) - 1


def _p1_derivative(x: float) -> float:
    return cos(x) - (x - 3) * sin(x)


def _p1_left_map(x: float) -> float:
    return x - _p1(x) / 8


def _p1_middle_map(x: float) -> float:
    return x + _p1(x) / 5.3


def _p1_right_map(x: float) -> float:
    return x - _p1(x) / 3


def _p1_repulsive(x: float) -> float:
    # Wrong sign at the comparison root. Treat departure from the specified
    # domain as failure, rather than accepting a zero of the extended equation.
    if not -2 * pi <= x <= 2 * pi:
        raise ValueError("iterate outside [-2π, 2π]")
    return x + _p1(x) / 3


def _p2(x: float) -> float:
    return x * x - exp(x / 5)


def _p2_derivative(x: float) -> float:
    return 2 * x - exp(x / 5) / 5


def _p2_negative_map(x: float) -> float:
    return -exp(x / 10)


def _p2_small_positive_map(x: float) -> float:
    return exp(x / 10)


def _p2_large_positive_map(x: float) -> float:
    return 10 * log(x)


def _p2_repulsive(x: float) -> float:
    return 2 * x - exp(x / 10)


# P1 completeness: for x < 3, a root requires cos(x) < 0. The negative
# lobe (-3π/2, -π/2) has exactly two: log((3-x)(-cos(x))) is strictly concave,
# tends to -∞ at each end, and is positive at -π. On (π/2, 3) the product
# is at most (3-x)(x-π/2) ≤ (3-π/2)^2/4 < 1. For x ≥ 3 the only eligible
# lobe is (3π/2, 2π]; (x-3)cos(x) increases there from 0 to 2π-3 > 1.
# On the three brackets, elementary interval bounds give respectively
# f' in [6.9, 8], [-5.3, -4.5], [1.8, 3]. Thus the maps are nondecreasing
# with slopes at most the listed q; each bracket is invariant because it
# contains a fixed point and 0 ≤ φ' < 1 there.
P1 = Problem(
    id="p1",
    title="IV.12.3 (г)",
    residual=_p1,
    derivative=_p1_derivative,
    roots=(
        Root("r1", -4.580078524377426, (-4.70, -4.45), -4.70, _p1_left_map, 0.14),
        Root("r2", -1.7814915126100108, (-1.90, -1.70), -1.90, _p1_middle_map, 0.16),
        Root("r3", 5.187232027772318, (5.00, 5.40), 5.35, _p1_right_map, 0.40, True),
    ),
    bounds=((-2 * pi, 2 * pi),),
    tolerance=1e-8,
    reduced_residual=_p1,
    lift=_identity,
    divergent_mapping=_p1_repulsive,
)

# P2 completeness: on x < 0, x + exp(x/10) increases strictly from -∞ to 1.
# On x > 0, log(x) - x/10 increases to its positive maximum at 10 and
# then decreases to -∞. It also tends to -∞ at 0+; x = 0 is not a root.
# The exponential maps have slope magnitudes ≤ exp(-0.8/10)/10 and
# exp(1.3/10)/10, respectively; the log map has slope ≤ 10/35. Their endpoint
# images are inside the corresponding brackets, so those intervals are invariant.
P2 = Problem(
    id="p2",
    title="IV.12.3 (и)",
    residual=_p2,
    derivative=_p2_derivative,
    roots=(
        Root("r1", -0.9127652716086226, (-1.00, -0.80), -1.00, _p2_negative_map, 0.10),
        Root("r2", 1.1183255915896297, (1.00, 1.30), 1.25, _p2_small_positive_map, 0.12, True),
        Root("r3", 35.77152063957297, (35.00, 37.00), 36.30, _p2_large_positive_map, 0.29),
    ),
    bounds=((-4.0, 40.0),),
    tolerance=1e-8,
    reduced_residual=_p2,
    lift=_identity,
    divergent_mapping=_p2_repulsive,
)

SCALAR_PROBLEMS = (P1, P2)
