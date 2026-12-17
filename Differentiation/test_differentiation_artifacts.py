import csv
import math
import subprocess
import sys
from collections import defaultdict

import pytest
from matplotlib.figure import Figure

from Differentiation.diff_engine import DifferentiationResult
from Differentiation.plotting import save_error_plots
from Differentiation.reporting import estimate_order


def _series(errors):
    return [DifferentiationResult("sample", "D_3", 1.0, n, 2.0 ** (1 - n), 0.0, error, error)
            for n, error in enumerate(errors, start=1)]


def test_order_requires_a_stable_window_above_roundoff():
    assert estimate_order(_series([0.6, 0.5, 0.125, 0.03125, 0.0078125])) == (2, 1 / 16, 1 / 2)
    assert estimate_order(_series([1, 0.25, 0, 0.015625, 0.00390625])) == (None, None, None)
    assert estimate_order(_series([1e-14, 2.5e-15, 6.25e-16, 1.5625e-16])) == (None, None, None)


def test_plot_keeps_zero_as_gap_and_draws_theoretical_slopes(tmp_path, monkeypatch):
    def check_figure(figure, *_args, **_kwargs):
        measured, reference = figure.axes
        assert measured.get_xscale() == measured.get_yscale() == "log"
        assert list(measured.lines[0].get_xdata()) == [0.25, 0.5, 1]
        small, gap, large = measured.lines[0].get_ydata()
        assert (small, large) == (0.25, 1)
        assert math.isnan(gap)
        assert "omitted: 1" in measured.get_xlabel()
        assert [line.get_ydata()[0] for line in reference.lines] == [0.25**p for p in (1, 2, 4, 6)]

    monkeypatch.setattr(Figure, "savefig", check_figure)
    save_error_plots(_series([1, 0, 0.25]), tmp_path)


def test_default_cli_produces_complete_consistent_artifacts(tmp_path):
    subprocess.run([sys.executable, "-W", "error", "-m", "Differentiation.main",
                    "--output-dir", str(tmp_path)], check=True)
    with (tmp_path / "results/diff_errors.csv").open() as file:
        rows = list(csv.DictReader(file))
    with (tmp_path / "results/diff_summary.csv").open() as file:
        summary = list(csv.DictReader(file))

    assert len(rows) == 525
    keys = [(row["function_id"], row["method"], int(row["n"])) for row in rows]
    assert keys == sorted(set(keys))
    groups = defaultdict(list)
    for row in rows:
        assert float(row["x0"]) == 1
        assert float(row["h"]) == 2 ** (1 - int(row["n"]))
        assert float(row["abs_error"]) == abs(float(row["derivative_numeric"]) - float(row["derivative_exact"]))
        groups[row["function_id"], row["method"]].append(row)

    assert len(summary) == len(groups) == 25
    assert [(row["function_id"], row["method"]) for row in summary] == list(groups)
    for row in summary:
        samples = groups[row["function_id"], row["method"]]
        assert [int(sample["n"]) for sample in samples] == list(range(1, 22))
        minimum = min(float(sample["abs_error"]) for sample in samples)
        assert float(row["min_abs_error"]) == minimum
        assert float(row["h_best_tested"]) == max(float(sample["h"]) for sample in samples
                                                  if float(sample["abs_error"]) == minimum)

    assert sorted(path.name for path in (tmp_path / "plots").iterdir()) == [
        f"diff_f{i:02d}.{suffix}" for i in range(1, 6) for suffix in ("pdf", "png")
    ]


@pytest.mark.parametrize("x0", ["0", "nan", "1e20"])
def test_cli_rejects_points_outside_the_usable_stencil(x0, tmp_path):
    result = subprocess.run([sys.executable, "-m", "Differentiation.main", "--x0", x0,
                             "--output-dir", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 2
    assert "error: --x0" in result.stderr
    assert not list(tmp_path.iterdir())
