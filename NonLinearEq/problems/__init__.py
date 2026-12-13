"""The lab's equations, isolations and comparison cases."""

from ._model import Problem, Root
from ._references import reference_solutions
from .scalar import SCALAR_PROBLEMS
from .systems import SYSTEM_PROBLEMS

PROBLEMS = (*SCALAR_PROBLEMS, *SYSTEM_PROBLEMS)

__all__ = ["PROBLEMS", "Problem", "Root", "reference_solutions"]
