"""Scalar and vector solvers for nonlinear equations."""

from .model import Bisection, FixedPoint, ModifiedNewton, Newton, SolverStatus
from .solvers import solve

__all__ = ["solve", "Bisection", "FixedPoint", "Newton", "ModifiedNewton", "SolverStatus"]
