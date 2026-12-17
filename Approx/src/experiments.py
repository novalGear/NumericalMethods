"""Pure experiment matrix for the U.S. census population study.

Each ``Study.tables`` key is a CSV stem. Use ``dataclasses.fields`` for
column order and ``dataclasses.asdict`` for rows. Spline continuations affect
only extrapolation: interpolation and training-node checks list each boundary
once, with ``continuation=None``. Plot markers come from the input data.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from functools import partial
from types import MappingProxyType
from typing import Literal

import numpy as np

from . import least_squares, newton, spline
from .metrics import point_errors, summarize_errors
from .population import Observation, PopulationData


@dataclass(frozen=True)
class Configuration:
    label: str
    method: Literal["newton", "spline", "least_squares"]
    degree: int | None = field(default=None, kw_only=True)  # LS parameter only.
    boundary: Literal["natural", "clamped"] | None = field(default=None, kw_only=True)
    continuation: Literal["cubic", "tangent"] | None = field(default=None, kw_only=True)


@dataclass(frozen=True)
class ForecastRow(Configuration):
    training_start_year: int
    cutoff_year: int
    training_count: int
    training_step_years: int
    target_year: int
    horizon_years: int
    available: bool
    unavailable_reason: str | None
    prediction_millions: float | None
    actual_millions: float
    signed_error_millions: float | None
    absolute_error_millions: float | None
    relative_error_percent: float | None


@dataclass(frozen=True)
class InterpolationRow(Configuration):
    training_start_year: int
    training_end_year: int
    training_count: int
    target_year: int
    prediction_millions: float
    actual_millions: float
    signed_error_millions: float
    absolute_error_millions: float
    relative_error_percent: float | None


@dataclass(frozen=True)
class SummaryRow(Configuration):
    count: int
    mae_millions: float
    rmse_millions: float
    max_absolute_error_millions: float


@dataclass(frozen=True)
class HorizonSummaryRow(SummaryRow):
    horizon_years: int


@dataclass(frozen=True)
class Curve:
    label: str
    training_years: tuple[float, ...]
    training_values_millions: tuple[float, ...]
    forecast_years: tuple[float, ...]
    forecast_values_millions: tuple[float, ...]


TableRow = ForecastRow | InterpolationRow | SummaryRow
_History = tuple[Observation, ...]
_Evaluator = Callable[[float], float]


@dataclass(frozen=True)
class Study:
    tables: Mapping[str, tuple[TableRow, ...]]
    curves: tuple[Curve, ...]
    selected_degree: int
    modern_selected_degree: int | None
    modern_curves: tuple[Curve, ...] = ()


_NEWTON = Configuration("Newton", "newton")
_SPLINE_BOUNDARIES: tuple[Literal["natural", "clamped"], ...] = ("natural", "clamped")
_CONTINUATIONS: tuple[Literal["cubic", "tangent"], ...] = ("cubic", "tangent")
_LS = tuple(Configuration(f"Least squares (degree {p})", "least_squares", degree=p)
            for p in (1, 2, 3))
_INTERPOLANTS = (_NEWTON, *(
    Configuration(f"Spline ({boundary})", "spline", boundary=boundary)
    for boundary in _SPLINE_BOUNDARIES
))
_INTERPOLATION_CONFIGS = (*_INTERPOLANTS, *_LS)
_FORECAST_CONFIGS = (_NEWTON, *(
    Configuration(f"Spline ({boundary}, {rule})", "spline", boundary=boundary, continuation=rule)
    for boundary in _SPLINE_BOUNDARIES
    for rule in _CONTINUATIONS
), *_LS)
_HORIZONS = (10, 20, 30)


def _config_key(config: Configuration) -> tuple[str, int | None, str | None, str | None]:
    return config.method, config.degree, config.boundary, config.continuation


def _at_year(year: float, *, cutoff: int, evaluate: _Evaluator) -> float:
    return float(evaluate((year - cutoff) / 10.0))


def _fit(training: _History, configs: tuple[Configuration, ...]) -> dict[Configuration, _Evaluator]:
    cutoff = training[-1].year
    x = np.array([(node.year - cutoff) / 10.0 for node in training])
    y = np.array([node.population / 1e6 for node in training])
    models: dict[Configuration, _Evaluator] = {}
    splines = {}
    for config in configs:
        if config.method == "newton":
            evaluate = newton.fit(x, y).evaluate
        elif config.boundary is not None:
            if config.boundary not in splines:
                splines[config.boundary] = spline.fit(x, y, boundary=config.boundary)
            evaluate = partial(splines[config.boundary].evaluate,
                               continuation=config.continuation or "cubic")
        else:
            assert config.degree is not None
            if config.degree + 1 >= len(training):
                continue  # Strictly overdetermined, including in the window comparison.
            evaluate = least_squares.fit(x, y, config.degree).evaluate
        models[config] = partial(_at_year, cutoff=cutoff, evaluate=evaluate)
    return models


def _forecast_rows(
    training: _History, targets: _History, models: dict[Configuration, _Evaluator],
) -> tuple[ForecastRow, ...]:
    start, cutoff = training[0].year, training[-1].year
    rows = []
    for target in targets:
        if target.year <= cutoff:
            raise ValueError("A forecast target must follow its training cutoff")
        actual = target.population / 1e6
        for config in _FORECAST_CONFIGS:
            evaluate = models.get(config)
            prediction = evaluate(target.year) if evaluate is not None else None
            errors = point_errors(prediction, actual) if prediction is not None else None
            rows.append(ForecastRow(
                **asdict(config), training_start_year=start, cutoff_year=cutoff,
                training_count=len(training), training_step_years=training[1].year - start,
                target_year=target.year, horizon_years=target.year - cutoff,
                available=errors is not None,
                unavailable_reason=None if errors else "least squares requires degree + 1 < training_count",
                prediction_millions=prediction, actual_millions=actual,
                signed_error_millions=errors.signed_error_millions if errors else None,
                absolute_error_millions=errors.absolute_error_millions if errors else None,
                relative_error_percent=errors.relative_error_percent if errors else None,
            ))
    return tuple(rows)


def _historical_forecasts(
    history: _History,
) -> tuple[tuple[ForecastRow, ...], tuple[HorizonSummaryRow, ...], int]:
    by_year = {node.year: node for node in history}
    rows = []
    for cutoff in range(1960, history[-1].year, 10):
        training = tuple(node for node in history if node.year <= cutoff)
        targets = tuple(by_year[cutoff + h] for h in _HORIZONS if cutoff + h in by_year)
        rows.extend(_forecast_rows(training, targets, _fit(training, _FORECAST_CONFIGS)))

    grouped = defaultdict(list)
    for row in rows:
        if row.signed_error_millions is not None:
            grouped[row.horizon_years, _config_key(row)].append(row.signed_error_millions)
    summary = tuple(
        HorizonSummaryRow(**asdict(config), **asdict(summarize_errors(grouped[h, _config_key(config)])),
                          horizon_years=h)
        for h in _HORIZONS
        for config in _FORECAST_CONFIGS
    )
    candidates = [(row.mae_millions, row.degree) for row in summary
                  if row.horizon_years == 10 and row.degree is not None]
    # Tuple order makes an exact MAE tie favor the lower degree.
    return tuple(rows), summary, min(candidates)[1]


def _interpolation_rows(
    training: _History, targets: _History, models: dict[Configuration, _Evaluator],
) -> tuple[InterpolationRow, ...]:
    rows = []
    for target in targets:
        actual = target.population / 1e6
        for config, evaluate in models.items():
            prediction = evaluate(target.year)
            rows.append(InterpolationRow(
                **asdict(config), training_start_year=training[0].year,
                training_end_year=training[-1].year, training_count=len(training),
                target_year=target.year, prediction_millions=prediction, actual_millions=actual,
                **asdict(point_errors(prediction, actual)),
            ))
    return tuple(rows)


def _leave_one_out(
    history: _History,
) -> tuple[tuple[InterpolationRow, ...], tuple[SummaryRow, ...]]:
    rows = []
    for i in range(1, len(history) - 1):
        training = history[:i] + history[i + 1:]
        rows.extend(_interpolation_rows(training, (history[i],), _fit(training, _INTERPOLATION_CONFIGS)))
    grouped = defaultdict(list)
    for row in rows:
        grouped[_config_key(row)].append(row.signed_error_millions)
    summary = tuple(
        SummaryRow(**asdict(config), **asdict(summarize_errors(grouped[_config_key(config)])))
        for config in _INTERPOLATION_CONFIGS
    )
    return tuple(rows), summary


def _curves(
    start: int, cutoff: int, target: int, models: dict[Configuration, _Evaluator],
) -> tuple[Curve, ...]:
    # The shared endpoint lets the solid and dashed lines meet exactly.
    training_years = tuple(np.linspace(start, cutoff, 361).tolist())
    forecast_years = tuple(np.linspace(cutoff, target, 81).tolist())
    return tuple(Curve(
        config.label,
        training_years, tuple(map(evaluate, training_years)),
        forecast_years, tuple(map(evaluate, forecast_years)),
    ) for config, evaluate in models.items())


def _census_history(history: _History, last_year: int) -> _History:
    if tuple(node.year for node in history) != tuple(range(1910, last_year + 1, 10)):
        raise ValueError(f"Expected ordered decennial training observations from 1910 through {last_year}")
    return history


def run_experiments(data: PopulationData) -> Study:
    """Run the primary split and, if present, the independent modern split.

    Use the 1910–2000 decennial history and 2010 control for the primary
    study. A modern history, if supplied, is the full 1910–2020 sequence.
    Degree selection uses only horizon-10 historical MAE on the respective
    history. Include modern horizon tables when there is modern history and
    ``modern_forecasts`` and ``modern_curves`` only when there is also a modern control. Its
    target year may be any documented year after the modern training cutoff.
    """
    history = _census_history(tuple(data.history), 2000)
    control = data.control
    if control.year != 2010:
        raise ValueError("The primary control observation must be for 2010")

    models = _fit(history, _FORECAST_CONFIGS)
    primary = _forecast_rows(history, (control,), models)
    interpolation, interpolation_summary = _leave_one_out(history)
    horizon, horizon_summary, selected_degree = _historical_forecasts(history)
    common_window = history[1:]  # 1920–2000 for both spacing variants.
    spacing = tuple(row for nodes in (common_window, common_window[::2])
                    for row in _forecast_rows(nodes, (control,), _fit(nodes, _FORECAST_CONFIGS)))
    windows = tuple(row for n in (4, 6, 8, 10)
                    for row in _forecast_rows(history[-n:], (control,), _fit(history[-n:], _FORECAST_CONFIGS)))

    tables: dict[str, tuple[TableRow, ...]] = {
        "primary_forecasts": primary,
        "interpolation_errors": interpolation,
        "interpolation_summary": interpolation_summary,
        "horizon_forecasts": horizon,
        "horizon_summary": horizon_summary,
        "spacing_forecasts": spacing,
        "window_forecasts": windows,
        "training_node_checks": _interpolation_rows(history, history, _fit(history, _INTERPOLANTS)),
    }
    modern_selected_degree = None
    modern_curves = ()
    if data.modern_history:
        modern = _census_history(tuple(data.modern_history), 2020)
        modern_rows, modern_summary, modern_selected_degree = _historical_forecasts(modern)
        if data.modern_control is not None:
            modern_models = _fit(modern, _FORECAST_CONFIGS)
            tables["modern_forecasts"] = _forecast_rows(modern, (data.modern_control,), modern_models)
            modern_curves = _curves(modern[0].year, modern[-1].year, data.modern_control.year, modern_models)
        tables["modern_horizon_forecasts"] = modern_rows
        tables["modern_horizon_summary"] = modern_summary
    return Study(
        MappingProxyType(tables), _curves(history[0].year, history[-1].year, control.year, models),
        selected_degree, modern_selected_degree, modern_curves=modern_curves,
    )
