from dataclasses import fields, replace
from pathlib import Path
from shutil import copyfile

import pytest

from Approx.src.experiments import run_experiments
from Approx.src.metrics import point_errors, summarize_errors
from Approx.src.population import Observation, PopulationData, load_population


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MODERN_CONTROL_FILE = "population_modern_control.csv"


def test_error_metrics_keep_sign_units_and_group_size():
    over = point_errors(12.0, 10.0)
    under = point_errors(16.0, 20.0)
    assert (over.signed_error_millions, over.absolute_error_millions) == pytest.approx((2.0, 2.0))
    assert (under.signed_error_millions, under.absolute_error_millions) == pytest.approx((-4.0, 4.0))
    assert over.relative_error_percent == pytest.approx(20.0)
    assert under.relative_error_percent == pytest.approx(20.0)
    assert point_errors(2.0, 0.0).relative_error_percent is None
    assert point_errors(-9.0, -10.0).relative_error_percent == pytest.approx(10.0)

    summary = summarize_errors(iter([2.0, -4.0]))
    assert summary.count == 2
    assert summary.mae_millions == pytest.approx(3.0)
    assert summary.rmse_millions == pytest.approx(10**0.5)
    assert summary.max_absolute_error_millions == pytest.approx(4.0)
    with pytest.raises(ValueError):
        summarize_errors([])


def test_primary_forecasts_and_curves_use_the_same_eight_configurations():
    study = run_experiments(_data())
    rows = study.tables["primary_forecasts"]
    assert _keys(rows) == FORECAST_KEYS
    assert len(rows) == len(study.curves) == 8
    newton, = [row for row in rows if row.method == "newton"]
    # Extending the decennial finite-difference table by one step gives this prediction.
    assert newton.prediction_millions == pytest.approx(827.906509, abs=1e-8)
    assert newton.signed_error_millions == pytest.approx(519.160971, abs=1e-8)
    for row, curve in zip(rows, study.curves, strict=True):
        assert row.available and row.unavailable_reason is None
        assert (row.training_start_year, row.cutoff_year, row.training_count) == (1910, 2000, 10)
        assert (row.training_step_years, row.target_year, row.horizon_years) == (10, 2010, 10)
        assert row.actual_millions == pytest.approx(308.745538)
        assert curve.label == row.label
        assert (curve.training_years[0], curve.training_years[-1]) == pytest.approx((1910, 2000))
        assert (curve.forecast_years[0], curve.forecast_years[-1]) == pytest.approx((2000, 2010))
        assert len(curve.training_years) == len(curve.training_values_millions) > 10
        assert len(curve.forecast_years) == len(curve.forecast_values_millions) > 2
        assert curve.forecast_values_millions[0] == pytest.approx(curve.training_values_millions[-1])
        assert curve.forecast_values_millions[-1] == pytest.approx(row.prediction_millions)
    with pytest.raises(TypeError):
        study.tables["extra"] = ()


FORECAST_KEYS = {
    ("newton", None, None, None),
    ("spline", None, "natural", "cubic"),
    ("spline", None, "natural", "tangent"),
    ("spline", None, "clamped", "cubic"),
    ("spline", None, "clamped", "tangent"),
    ("least_squares", 1, None, None),
    ("least_squares", 2, None, None),
    ("least_squares", 3, None, None),
}
POPULATIONS = (
    92228496, 106021537, 123202624, 132164569, 151325798,
    179323175, 203211926, 226545805, 248709873, 281421906,
)


def _key(row):
    return row.method, row.degree, row.boundary, row.continuation


def _keys(rows):
    return {_key(row) for row in rows}


def _data(control=308745538, *, populations=POPULATIONS, modern=(), modern_control=None):
    history = tuple(Observation(year, population) for year, population in zip(
        range(1910, 2001, 10), populations, strict=True,
    ))
    return PopulationData(history, Observation(2010, control), modern, modern_control)


def _assert_matrix(rows, split, expected_splits, expected_keys=FORECAST_KEYS):
    cases = [(split(row), _key(row)) for row in rows]
    assert len(cases) == len(set(cases))
    assert set(cases) == {(case, key) for case in expected_splits for key in expected_keys}


def test_historical_forecasts_have_exact_cutoffs_targets_and_group_counts():
    study = run_experiments(_data())
    rows = study.tables["horizon_forecasts"]
    _assert_matrix(rows, lambda r: (r.cutoff_year, r.target_year), {
        (1960, 1970), (1960, 1980), (1960, 1990),
        (1970, 1980), (1970, 1990), (1970, 2000),
        (1980, 1990), (1980, 2000), (1990, 2000),
    })
    for row in rows:
        assert row.available and row.training_start_year == 1910
        assert row.training_count == (row.cutoff_year - 1910) // 10 + 1
        assert row.horizon_years == row.target_year - row.cutoff_year
    summary = study.tables["horizon_summary"]
    _assert_matrix(summary, lambda r: r.horizon_years, {10, 20, 30})
    assert {row.horizon_years: row.count for row in summary} == {10: 4, 20: 3, 30: 2}
    for row in summary:
        errors = [r.absolute_error_millions for r in rows
                  if r.horizon_years == row.horizon_years and _key(r) == _key(row)]
        assert row.count == len(errors)
        assert row.mae_millions == pytest.approx(sum(errors) / len(errors))
    best = min((r.mae_millions, r.degree) for r in summary if r.horizon_years == 10 and r.degree)
    assert study.selected_degree == best[1]


def test_interpolation_is_interior_only_and_node_checks_are_diagnostics():
    study = run_experiments(_data())
    errors = study.tables["interpolation_errors"]
    interpolants = {
        ("newton", None, None, None),
        ("spline", None, "natural", None),
        ("spline", None, "clamped", None),
    }
    interpolation = interpolants | {key for key in FORECAST_KEYS if key[0] == "least_squares"}
    _assert_matrix(errors, lambda r: r.target_year, set(range(1920, 2000, 10)), interpolation)
    assert {(r.training_start_year, r.training_end_year, r.training_count) for r in errors} == {
        (1910, 2000, 9),
    }
    summary = study.tables["interpolation_summary"]
    assert len(summary) == 6 and _keys(summary) == interpolation
    assert {r.count for r in summary} == {8}
    for row in summary:
        absolute = [r.absolute_error_millions for r in errors if _key(r) == _key(row)]
        assert row.mae_millions == pytest.approx(sum(absolute) / len(absolute))
    nodes = study.tables["training_node_checks"]
    _assert_matrix(nodes, lambda r: r.target_year, set(range(1910, 2010, 10)), interpolants)
    for row in nodes:
        assert row.training_count == 10
        assert row.signed_error_millions == pytest.approx(0, abs=1e-8)


def test_spacing_and_window_are_independent_and_degree_three_is_unavailable_at_four_nodes():
    study = run_experiments(_data())
    spacing = study.tables["spacing_forecasts"]
    _assert_matrix(spacing, lambda r: (r.training_start_year, r.training_count, r.training_step_years),
                   {(1920, 9, 10), (1920, 5, 20)})
    windows = study.tables["window_forecasts"]
    _assert_matrix(windows, lambda r: (r.training_start_year, r.training_count, r.training_step_years),
                   {(1970, 4, 10), (1950, 6, 10), (1930, 8, 10), (1910, 10, 10)})
    assert {(r.cutoff_year, r.target_year) for r in spacing + windows} == {(2000, 2010)}
    unavailable, = [r for r in spacing + windows if not r.available]
    assert (unavailable.method, unavailable.degree, unavailable.training_count) == ("least_squares", 3, 4)
    assert unavailable.unavailable_reason
    assert unavailable.actual_millions == pytest.approx(308.745538)
    assert all(value is None for value in (
        unavailable.prediction_millions, unavailable.signed_error_millions,
        unavailable.absolute_error_millions, unavailable.relative_error_percent,
    ))


def test_held_out_truth_and_future_history_cannot_change_predictions():
    original = run_experiments(_data())
    different_control = run_experiments(_data(900_000_000))
    different_history = run_experiments(_data(populations=(*POPULATIONS[:-2], 500_000_000, 800_000_000)))
    _assert_same_records(original.curves, different_control.curves)
    assert original.selected_degree == different_control.selected_degree
    _assert_same_records(original.tables["horizon_forecasts"], different_control.tables["horizon_forecasts"])
    for stem in ("primary_forecasts", "spacing_forecasts", "window_forecasts"):
        for before, after in zip(original.tables[stem], different_control.tables[stem], strict=True):
            if before.prediction_millions is None:
                assert after.prediction_millions is None
            else:
                assert after.prediction_millions == pytest.approx(before.prediction_millions, rel=1e-10, abs=1e-8)
            assert after.actual_millions == pytest.approx(900.0)
    for before, after in zip(original.tables["horizon_forecasts"],
                             different_history.tables["horizon_forecasts"], strict=True):
        if before.cutoff_year <= 1980:
            assert after.prediction_millions == pytest.approx(before.prediction_millions, rel=1e-10, abs=1e-8)

    held_out = run_experiments(_data(populations=(*POPULATIONS[:4], 500_000_000, *POPULATIONS[5:])))
    for before, after in zip(original.tables["interpolation_errors"],
                             held_out.tables["interpolation_errors"], strict=True):
        if before.target_year == 1950:
            assert after.prediction_millions == pytest.approx(before.prediction_millions, rel=1e-10, abs=1e-8)
            assert after.actual_millions == pytest.approx(500.0)


def test_degree_selection_prefers_lowest_degree_on_exact_tie():
    study = run_experiments(_data(populations=(0,) * 10))
    ten_year_ls = [r for r in study.tables["horizon_summary"] if r.degree and r.horizon_years == 10]
    assert len(ten_year_ls) == 3
    assert [row.mae_millions for row in ten_year_ls] == pytest.approx([0.0] * 3, abs=1e-12)
    assert study.selected_degree == 1


def test_degree_selection_uses_ten_year_mae_even_when_all_horizons_favor_another_degree():
    history_millions = (65, 106, 141, 189, 196, 219, 223, 212, 252, 314)
    study = run_experiments(_data(populations=tuple(n * 10**6 for n in history_millions)))
    # Independent least-squares calculations give pooled MAEs of about 42, 53,
    # and 70 million, but 10-year MAEs of about 36, 37, and 32 million.
    assert study.selected_degree == 3


def test_modern_split_uses_rolling_cutoffs_through_2020_without_2025_truth():
    primary = _data()
    modern = (*primary.history, Observation(2010, 308_745_538), Observation(2020, 331_449_281))
    baseline = run_experiments(primary)
    without_control = run_experiments(_data(modern=modern))
    first = run_experiments(_data(modern=modern, modern_control=Observation(2025, 340_000_000)))
    second = run_experiments(_data(modern=modern, modern_control=Observation(2025, 900_000_000)))

    assert baseline.modern_selected_degree is None
    assert not baseline.modern_curves and not without_control.modern_curves
    assert tuple(baseline.tables) == (
        "primary_forecasts", "interpolation_errors", "interpolation_summary", "horizon_forecasts",
        "horizon_summary", "spacing_forecasts", "window_forecasts", "training_node_checks",
    )
    assert tuple(first.tables)[-3:] == ("modern_forecasts", "modern_horizon_forecasts", "modern_horizon_summary")
    assert "modern_forecasts" not in without_control.tables
    rows = first.tables["modern_horizon_forecasts"]
    _assert_matrix(rows, lambda r: (r.cutoff_year, r.target_year), {
        (1960, 1970), (1960, 1980), (1960, 1990),
        (1970, 1980), (1970, 1990), (1970, 2000),
        (1980, 1990), (1980, 2000), (1980, 2010),
        (1990, 2000), (1990, 2010), (1990, 2020),
        (2000, 2010), (2000, 2020), (2010, 2020),
    })
    summary = first.tables["modern_horizon_summary"]
    _assert_matrix(summary, lambda r: r.horizon_years, {10, 20, 30})
    assert {r.horizon_years: r.count for r in summary} == {10: 6, 20: 5, 30: 4}
    best = min((r.mae_millions, r.degree) for r in summary if r.horizon_years == 10 and r.degree)
    assert first.modern_selected_degree == second.modern_selected_degree == without_control.modern_selected_degree == best[1]
    _assert_same_records(rows, second.tables["modern_horizon_forecasts"])
    _assert_same_records(rows, without_control.tables["modern_horizon_forecasts"])
    forecasts = first.tables["modern_forecasts"]
    _assert_matrix(forecasts, lambda r: (r.training_start_year, r.cutoff_year, r.training_count,
                                        r.target_year, r.horizon_years), {(1910, 2020, 12, 2025, 5)})
    _assert_same_records(first.modern_curves, second.modern_curves)
    for curve, row in zip(first.modern_curves, forecasts, strict=True):
        assert curve.label == row.label
        assert (curve.training_years[0], curve.training_years[-1]) == (1910, 2020)
        assert (curve.forecast_years[0], curve.forecast_years[-1]) == (2020, 2025)
        assert curve.forecast_values_millions[0] == pytest.approx(curve.training_values_millions[-1])
        assert curve.forecast_values_millions[-1] == pytest.approx(row.prediction_millions)
    _assert_same_records(first.curves, baseline.curves)
    for before, after in zip(forecasts, second.tables["modern_forecasts"], strict=True):
        assert after.prediction_millions == pytest.approx(before.prediction_millions, rel=1e-10, abs=1e-8)
        assert after.actual_millions == pytest.approx(900.0)
    assert first.selected_degree == baseline.selected_degree
    for name, primary_rows in baseline.tables.items():
        _assert_same_records(primary_rows, first.tables[name])


@pytest.fixture
def local_data_dir(tmp_path):
    for path in DATA_DIR.glob("*.csv"):
        copyfile(path, tmp_path / path.name)
    return tmp_path


def test_offline_alternate_modern_control_only_changes_the_final_forecast(local_data_dir):
    bundled = load_population(local_data_dir)
    assert bundled.modern_control == Observation(2025, 341_784_857)
    # U.S. Census Bureau Vintage 2024, NST-EST2024-ALLDATA.csv,
    # United States (SUMLEV=010), July 1 POPESTIMATE2024.
    alternate = Observation(2024, 340_110_988)
    (local_data_dir / MODERN_CONTROL_FILE).write_text(
        f"year,population\n{alternate.year},{alternate.population}\n", encoding="utf-8",
    )
    from_csv = load_population(local_data_dir)
    assert from_csv == replace(bundled, modern_control=alternate)

    original = run_experiments(bundled)
    study = run_experiments(from_csv)
    assert study.selected_degree == original.selected_degree
    assert study.modern_selected_degree == original.modern_selected_degree
    _assert_same_records(study.tables["modern_horizon_forecasts"], original.tables["modern_horizon_forecasts"])
    _assert_same_records(study.tables["modern_horizon_summary"], original.tables["modern_horizon_summary"])
    rows = study.tables["modern_forecasts"]
    _assert_matrix(rows, lambda r: (r.cutoff_year, r.target_year, r.horizon_years), {(2020, 2024, 4)})
    assert all(r.actual_millions == pytest.approx(340.110988) for r in rows)
    assert {curve.forecast_years[-1] for curve in study.modern_curves} == {2024}


@pytest.mark.parametrize("year,population", [(2020, 331_449_281), (2010, 308_745_538)])
def test_modern_control_must_follow_latest_training_year(local_data_dir, year, population):
    bundled = load_population(local_data_dir)
    with pytest.raises(ValueError, match="must follow.*2020"):
        replace(bundled, modern_control=Observation(year, population))

    (local_data_dir / MODERN_CONTROL_FILE).write_text(f"year,population\n{year},{population}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must follow.*2020"):
        load_population(local_data_dir)


def test_modern_control_requires_history_and_can_be_omitted(local_data_dir):
    bundled = load_population(local_data_dir)
    extension = local_data_dir / "population_modern_census.csv"
    extension.unlink()
    with pytest.raises(ValueError, match="requires a modern history"):
        replace(bundled, modern_history=())
    with pytest.raises(ValueError, match="requires a modern history"):
        load_population(local_data_dir)

    (local_data_dir / MODERN_CONTROL_FILE).unlink()
    data = load_population(local_data_dir)
    assert not data.modern_history and data.modern_control is None
    assert "modern_forecasts" not in run_experiments(data).tables

    copyfile(DATA_DIR / extension.name, extension)
    data = load_population(local_data_dir)
    assert data.modern_history and data.modern_control is None
    study = run_experiments(data)
    assert "modern_forecasts" not in study.tables
    assert "modern_horizon_summary" in study.tables


def _assert_same_records(before, after):
    for left, right in zip(before, after, strict=True):
        for field in fields(left):
            expected = getattr(left, field.name)
            actual = getattr(right, field.name)
            if isinstance(expected, float) or (
                isinstance(expected, tuple) and expected and isinstance(expected[0], float)
            ):
                assert actual == pytest.approx(expected, rel=1e-10, abs=1e-8), field.name
            else:
                assert actual == expected, field.name
