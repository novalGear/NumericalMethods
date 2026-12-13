import numpy as np

from ..model import IterationRecord, SolverCounts, SolverResult, SolverStatus


class NumericalStop(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


def real_array(value, label):
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            array = np.asarray(value)
            if np.iscomplexobj(array):
                raise ValueError(f"{label} must be real")
            return array.astype(float, copy=False)
    except (OverflowError, FloatingPointError) as error:
        raise NumericalStop(SolverStatus.NONFINITE, f"{label}: {error}") from error


class Run:
    """Record completed iterates and count operations, including failed attempts."""

    def __init__(self, residual):
        self.residual = residual
        self.history = []
        self.counts = {}

    def count(self, operation):
        self.counts[operation] = self.counts.get(operation, 0) + 1

    def evaluate(self, callback, x, shape, label, operation):
        self.count(operation)
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
                value = callback(x)
        except (OverflowError, FloatingPointError) as error:
            raise NumericalStop(SolverStatus.NONFINITE, f"{label}: {error}") from error
        except (ValueError, ZeroDivisionError) as error:
            raise NumericalStop(SolverStatus.DOMAIN_ERROR, f"{label}: {error}") from error

        value = real_array(value, label)
        if value.shape != shape:
            raise ValueError(f"{label} must return shape {shape}, got {value.shape}")
        if not np.isfinite(value).all():
            raise NumericalStop(SolverStatus.NONFINITE, f"{label} returned NaN or Inf")
        return value if shape else float(value)

    def function(self, x, shape):
        return self.evaluate(self.residual, x, shape, "residual", "function_evaluations")

    def record(self, iteration, x, residual_norm, step_norm=None, error_bound=None):
        self.history.append(
            IterationRecord(iteration, x, residual_norm, step_norm, error_bound)
        )

    def finish(self, status, reason):
        last = self.history[-1] if self.history else None
        return SolverResult(
            solution=last.solution if last else None,
            status=status,
            iterations=last.iteration if last else 0,
            reason=reason,
            history=tuple(self.history),
            counts=SolverCounts(**self.counts),
        )
