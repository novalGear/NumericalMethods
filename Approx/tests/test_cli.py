import csv
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from shutil import copytree
from statistics import mean

import pytest
from PIL import Image


APPROX = Path(__file__).resolve().parents[1]


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        return reader.fieldnames, list(reader)


def test_module_cli_exports_population_study(tmp_path):
    output = tmp_path / "isolated results"
    result = subprocess.run(
        [sys.executable, "-m", "Approx.main", "--output-dir", str(output)],
        cwd=APPROX.parent, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr

    tables = output / "tables"
    assert {path.name for path in tables.iterdir()} == {
        "primary_forecasts.csv", "interpolation_errors.csv", "interpolation_summary.csv",
        "horizon_forecasts.csv", "horizon_summary.csv", "spacing_forecasts.csv",
        "window_forecasts.csv", "training_node_checks.csv", "modern_forecasts.csv",
        "modern_horizon_forecasts.csv", "modern_horizon_summary.csv",
    }
    fields, primary = _read_csv(tables / "primary_forecasts.csv")
    assert fields == [
        "label", "method", "degree", "boundary", "continuation", "training_start_year",
        "cutoff_year", "training_count", "training_step_years", "target_year", "horizon_years",
        "available", "unavailable_reason", "prediction_millions", "actual_millions",
        "signed_error_millions", "absolute_error_millions", "relative_error_percent",
    ]
    assert len(primary) == 8
    configs = {tuple(row[key] for key in ("method", "degree", "boundary", "continuation"))
               for row in primary}
    assert configs == {
        ("newton", "", "", ""),
        *(("spline", "", boundary, rule) for boundary in ("natural", "clamped")
          for rule in ("cubic", "tangent")),
        *(("least_squares", str(degree), "", "") for degree in (1, 2, 3)),
    }
    for row in primary:
        assert (row["cutoff_year"], row["target_year"], row["available"]) == ("2000", "2010", "True")
        actual = float(row["actual_millions"])
        assert actual == pytest.approx(308.745538)
        error = float(row["prediction_millions"]) - actual
        assert float(row["signed_error_millions"]) == pytest.approx(error)
        assert float(row["absolute_error_millions"]) == pytest.approx(abs(error))
        assert float(row["relative_error_percent"]) == pytest.approx(100 * abs(error) / actual)

    _, windows = _read_csv(tables / "window_forecasts.csv")
    unavailable, = [row for row in windows if row["available"] == "False"]
    assert (unavailable["degree"], unavailable["training_count"]) == ("3", "4")
    assert unavailable["prediction_millions"] == unavailable["absolute_error_millions"] == ""
    assert unavailable["unavailable_reason"]

    expected_cases = {(cutoff, cutoff + horizon) for cutoff in (1960, 1970, 1980, 1990)
                      for horizon in (10, 20, 30) if cutoff + horizon <= 2000}
    labels = {row["label"] for row in primary}
    _, forecasts = _read_csv(tables / "horizon_forecasts.csv")
    assert len(forecasts) == len(expected_cases) * len(labels)
    assert {(int(row["cutoff_year"]), int(row["target_year"]), row["label"]) for row in forecasts} == {
        (cutoff, target, label) for cutoff, target in expected_cases for label in labels
    }
    errors = defaultdict(list)
    for row in forecasts:
        horizon = int(row["target_year"]) - int(row["cutoff_year"])
        error = abs(float(row["prediction_millions"]) - float(row["actual_millions"]))
        errors[horizon, row["label"]].append(error)
    _, summary = _read_csv(tables / "horizon_summary.csv")
    assert len(summary) == len(errors)
    assert {(int(row["horizon_years"]), row["label"]) for row in summary} == errors.keys()
    for row in summary:
        horizon = int(row["horizon_years"])
        assert int(row["count"]) == {10: 4, 20: 3, 30: 2}[horizon]
        assert float(row["mae_millions"]) == pytest.approx(mean(errors[horizon, row["label"]]))

    for name, summary_stem in (("Primary", "horizon_summary"), ("Modern", "modern_horizon_summary")):
        summary_path = tables / f"{summary_stem}.csv"
        _, historical = _read_csv(summary_path)
        _, degree = min((float(row["mae_millions"]), int(row["degree"])) for row in historical
                        if row["horizon_years"] == "10" and row["degree"])
        assert f"{name} least-squares degree: {degree}" in result.stdout
        assert str(summary_path) in result.stdout
        assert str(tables / f"{name.lower()}_forecasts.csv") in result.stdout

    figures = output / "figures"
    assert {path.name for path in figures.iterdir()} == {
        "fitted_curves.png", "boundary_forecast.png", "interpolation_errors.png",
        "horizon_errors.png", "node_count_errors.png", "modern_boundary_forecast.png",
    }
    for path in figures.iterdir():
        with Image.open(path) as image:
            assert image.format == "PNG"
            assert image.width >= 1800 and image.height >= 1200
            assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
            image.verify()


def test_direct_script_cli_help():
    result = subprocess.run(
        [sys.executable, "main.py", "--help"], cwd=APPROX,
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "--output-dir" in result.stdout


def test_cli_rerun_reports_missing_modern_inputs_and_prunes_stale_outputs(tmp_path, monkeypatch, capsys):
    from Approx import main as cli

    data = tmp_path / "data"
    copytree(APPROX / "data", data)
    monkeypatch.setattr(cli, "APPROX_DIR", tmp_path)
    output = tmp_path / "results"
    args = ["--output-dir", str(output)]
    tables = output / "tables"
    modern_forecasts = tables / "modern_forecasts.csv"
    modern_history = {tables / "modern_horizon_forecasts.csv", tables / "modern_horizon_summary.csv"}
    modern_plot = output / "figures" / "modern_boundary_forecast.png"

    cli.main(args)
    assert all(path.is_file() for path in modern_history | {modern_forecasts})
    assert modern_plot.is_file()
    unrelated = tables / "modern_notes.csv"
    unrelated.write_text("keep this file\n", encoding="utf-8")

    (data / "population_modern_control.csv").unlink()
    # A failed figure export must not prune previously published outputs.
    figure = output / "figures" / "node_count_errors.png"
    figure.unlink()
    figure.mkdir()
    with pytest.raises(OSError):
        cli.main(args)
    assert modern_forecasts.is_file()
    assert modern_plot.is_file()
    figure.rmdir()

    capsys.readouterr()
    cli.main(args)
    stdout = capsys.readouterr().out
    assert "Modern forecast skipped: no modern control; historical validation is still available." in stdout
    assert str(tables / "modern_horizon_summary.csv") in stdout
    assert not modern_forecasts.exists()
    assert not modern_plot.exists()
    assert all(path.is_file() for path in modern_history)

    (data / "population_modern_census.csv").unlink()
    cli.main(args)
    assert "Modern study skipped: no modern history." in capsys.readouterr().out
    assert not any(path.exists() for path in modern_history | {modern_forecasts})
    assert (tables / "primary_forecasts.csv").is_file()
    assert unrelated.read_text(encoding="utf-8") == "keep this file\n"
