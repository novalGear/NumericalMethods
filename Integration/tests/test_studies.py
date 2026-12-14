from dataclasses import FrozenInstanceError
from math import cos, isfinite, sin, sqrt, tau

import numpy as np
import pytest

import Integration.studies as studies
from Integration.problems import SINC_INTEGRAL, sinc
from Integration.studies import oscillatory, singular, smooth, tabulated


def test_sinc_continuous_extension_is_vectorized():
    with np.errstate(divide="raise", invalid="raise"):
        assert sinc(0.0) == 1.0
        np.testing.assert_allclose(sinc([-np.pi / 2, 0.0, np.pi / 2]),
                                   [2 / np.pi, 1.0, 2 / np.pi])


def test_tabulated_rounded_data_and_trapezoid_simpson_identity():
    rows = tabulated()
    assert isinstance(rows, tuple)
    by_quantity = {row.quantity: row for row in rows}
    # Hand-worked weighted sums of the integer millionths printed in the table.
    expected = {
        "trapezoid_coarse": 6_385_287 / 4_000_000,
        "trapezoid_fine": 12_825_155 / 8_000_000,
        "correction": 54_581 / 24_000_000,
        "estimated_error": 54_581 / 24_000_000,
        "trapezoid_refined": 38_530_046 / 24_000_000,
        "simpson": 19_265_023 / 12_000_000,
    }
    assert set(by_quantity) == set(expected)
    for quantity, value in expected.items():
        assert by_quantity[quantity].value == pytest.approx(value, abs=1e-15, rel=0)
        assert by_quantity[quantity].evaluations == 0
    refined = by_quantity["trapezoid_refined"]
    simpson = by_quantity["simpson"]
    assert refined.value == pytest.approx(simpson.value, abs=4e-16, rel=0)
    assert simpson.abs_error_to_sinc == pytest.approx(abs(simpson.value - SINC_INTEGRAL))
    assert by_quantity["trapezoid_coarse"].n == 4
    assert by_quantity["trapezoid_coarse"].h == 0.5
    assert simpson.n == 8
    assert simpson.h == 0.25
    with pytest.raises(FrozenInstanceError):
        simpson.value = 0.0


@pytest.mark.parametrize(("csv_text", "message"), [
    ("f(x),x\n0,1\n1,2\n2,3\n", "header"),
    ("x,f(x)\n0,1\n\n1,2\n2,3\n", "line 3"),
    ("x,f(x)\n0,1\n1,2,3\n2,3\n", "line 3"),
    ("x,f(x)\n0,1\n1,\n2,3\n", "line 3"),
    ("x,f(x)\n0,1\n1,2 # comment\n2,3\n", "line 3"),
])
def test_tabulated_rejects_malformed_fixture_csv(tmp_path, monkeypatch, csv_text, message):
    fixture = tmp_path / "table.csv"
    fixture.write_text(csv_text, encoding="utf-8")
    monkeypatch.setattr(studies, "_TABLE", fixture)
    with pytest.raises(ValueError, match=message):
        tabulated()


def test_smooth_curve_counts_points_and_checks_only_nested_grids():
    rows, efficiency = smooth([2, 3, 4, 8, 16, 512], timing_repeats=3)
    assert isinstance(rows, tuple) and isinstance(efficiency, tuple)
    points = {(row.rule, row.n): row for row in rows}
    assert {row.rule for row in rows} == {
        "left", "right", "midpoint", "trapezoid", "simpson", "gauss2", "gauss3", "gauss4",
    }
    assert all(type(row.rule) is str and row.median_seconds >= 0 for row in rows)
    assert ("simpson", 3) not in points
    midpoint = points["midpoint", 2]
    expected = 2 * sin(0.5) + sin(1.5) / 1.5
    assert midpoint.value == pytest.approx(expected)
    assert midpoint.abs_error == pytest.approx(abs(expected - SINC_INTEGRAL))
    assert midpoint.relative_error == pytest.approx(midpoint.abs_error / SINC_INTEGRAL)
    assert (midpoint.h, midpoint.evaluations) == (1.0, 2)
    assert midpoint.estimated_error is None
    assert points["midpoint", 3].estimated_error is None
    assert points["trapezoid", 16].evaluations == 17
    assert points["gauss4", 16].evaluations == 64
    trapezoid = points["trapezoid", 16]
    assert trapezoid.observed_order == pytest.approx(2, abs=0.1)
    assert trapezoid.estimated_error == pytest.approx(trapezoid.abs_error, rel=0.01)

    assert len(efficiency) == 3 * 8
    assert {row.tolerance for row in efficiency} == {1e-4, 1e-6, 1e-8}
    best_simpson = next(row for row in efficiency if row.rule == "simpson" and row.tolerance == 1e-8)
    assert isinstance(best_simpson.status, str)
    assert best_simpson.n % 2 == 0
    assert best_simpson.evaluations >= best_simpson.n + 1
    assert best_simpson.estimated_error <= best_simpson.tolerance
    assert best_simpson.refined_abs_error < best_simpson.abs_error


def test_smooth_efficiency_reports_rectangle_budget_exhaustion():
    _, efficiency = smooth([2], timing_repeats=1)
    runs = {(row.rule, row.tolerance): row for row in efficiency}
    for rule in ("left", "right"):
        loose = runs[rule, 1e-4]
        assert loose.status == "accepted"
        assert loose.estimated_error <= loose.tolerance
        for tolerance in (1e-6, 1e-8):
            tight = runs[rule, tolerance]
            assert tight.status == "budget_exhausted"
            assert tight.n == 2**14
            assert tight.evaluations == 2**15 - 1
            assert tight.estimated_error > tight.tolerance


def test_smooth_omits_observed_order_near_roundoff():
    rows, _ = smooth([32, 64, 128], timing_repeats=1)
    fine = next(row for row in rows if row.n == 128 and row.rule == "gauss4")
    assert fine.abs_error < 4e-15
    assert fine.observed_order is None


def test_smooth_omits_observed_order_for_an_isolated_doubling():
    rows, _ = smooth([4, 8], timing_repeats=1)
    fine = next(row for row in rows if row.n == 8 and row.rule == "trapezoid")
    assert fine.estimated_error > 0
    assert fine.observed_order is None


def test_smooth_confirms_order_with_adjacent_doublings_on_a_mixed_grid():
    rows, _ = smooth([3, 5, 6, 7, 12, 14], timing_repeats=1)
    trap = {row.n: row for row in rows if row.rule == "trapezoid"}
    # 3 -> 6 -> 12 confirms both slopes. The separate 7 -> 14 pair does not.
    assert trap[6].observed_order == pytest.approx(2, abs=0.1)
    assert trap[12].observed_order == pytest.approx(2, abs=0.1)
    assert trap[14].estimated_error > 0
    assert trap[14].observed_order is None


def test_singular_transformation_and_cutoff_errors_are_distinct():
    with np.errstate(divide="raise", invalid="raise"):
        rows = singular([1, 2, 64])
    assert isinstance(rows, tuple)
    direct = [row for row in rows if row.case == "direct"]
    assert {row.rule for row in direct} == {"midpoint", "gauss2", "gauss3", "gauss4"}
    midpoint = {row.n: row for row in direct if row.rule == "midpoint"}
    assert midpoint[1].value == pytest.approx(sqrt(2))
    assert midpoint[64].abs_error < midpoint[2].abs_error
    assert all(isfinite(row.value) for row in direct)
    transformed = [row for row in rows if row.case == "transformed"]
    assert any(row.rule == "simpson" for row in transformed)
    for row in direct + transformed:
        assert row.epsilon is None and row.cutoff_error == 0
        assert row.quadrature_error == row.abs_error
    for row in transformed:
        assert row.value == pytest.approx(2, abs=1e-14, rel=0)
    cutoff = next(row for row in rows if row.epsilon == 1e-2 and row.rule == "trapezoid" and row.n == 1)
    assert cutoff.case == "cutoff"
    assert cutoff.h == pytest.approx(0.99)
    assert cutoff.value == pytest.approx(5.445)
    assert cutoff.cutoff_error == pytest.approx(0.2)
    assert cutoff.quadrature_error == pytest.approx(3.645)
    assert cutoff.abs_error == pytest.approx(3.445)
    with pytest.raises(FrozenInstanceError):
        cutoff.epsilon = None


@pytest.mark.parametrize("panels", [[1, 512], [1, 32, 16, 512]])
def test_oscillatory_resonance_can_fool_a_runge_estimate(panels):
    rows = oscillatory(panels)
    assert isinstance(rows, tuple)
    assert {row.omega for row in rows} == {10.0, 100.0, 1000.0, 64 * tau}
    midpoint = next(row for row in rows if row.omega == 10 and row.rule == "midpoint" and row.n == 1)
    assert midpoint.value == pytest.approx(cos(5))
    assert midpoint.abs_error == pytest.approx(abs(cos(5) - sin(10) / 10))
    resonant_rows = [row for row in rows if row.omega == 64 * tau and row.rule == "trapezoid"]
    assert [row.n for row in resonant_rows] == [1, 16, 32, 512]
    assert {row.n for row in rows if row.omega == 10} == set(panels)
    trap = {row.n: row for row in resonant_rows}
    resonant = trap[32]
    assert resonant.aliasing is True
    assert resonant.steps_per_period == 0.5
    assert resonant.h == 1 / 32 and resonant.evaluations == 33
    assert resonant.estimated_error < 1e-13
    assert resonant.abs_error == pytest.approx(1.0)
    assert trap[512].aliasing is False
    assert trap[512].abs_error < 1e-13
