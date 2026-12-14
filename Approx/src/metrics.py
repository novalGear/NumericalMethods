"""Error metrics for population estimates expressed in millions of people."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum, sqrt


@dataclass(frozen=True)
class PointErrors:
    signed_error_millions: float
    absolute_error_millions: float
    relative_error_percent: float | None


@dataclass(frozen=True)
class ErrorSummary:
    count: int
    mae_millions: float
    rmse_millions: float
    max_absolute_error_millions: float


def point_errors(prediction_millions: float, actual_millions: float) -> PointErrors:
    """Use prediction minus actual; relative error is undefined at zero actual."""
    signed = prediction_millions - actual_millions
    absolute = abs(signed)
    relative = 100.0 * absolute / abs(actual_millions) if actual_millions else None
    return PointErrors(signed, absolute, relative)


def summarize_errors(signed_errors_millions: Iterable[float]) -> ErrorSummary:
    """Summarize one nonempty group of signed errors in millions of people."""
    absolute = tuple(abs(error) for error in signed_errors_millions)
    count = len(absolute)
    if not count:
        raise ValueError("An error summary requires at least one error")
    return ErrorSummary(
        count,
        fsum(absolute) / count,
        sqrt(fsum(error * error for error in absolute) / count),
        max(absolute),
    )
