import csv
import subprocess
import sys
from pathlib import Path

import pytest


def test_quick_run_writes_complete_artifacts(tmp_path):
    destination = tmp_path / "integration results"
    subprocess.run(
        [sys.executable, "-W", "error", "-m", "Integration.run_all", "--quick",
         "--output-dir", str(destination)],
        cwd=Path(__file__).resolve().parents[2], check=True, capture_output=True, timeout=60,
    )
    tables, figures = destination / "tables", destination / "figures"
    assert {p.stem for p in tables.glob("*.csv")} == {
        "tabulated", "smooth", "efficiency", "singular", "oscillatory", "monte_carlo", "equal_budget",
    }
    stems = {"smooth_convergence", "runge", "singular", "oscillatory", "oscillatory_period",
             "monte_carlo"}
    assert {p.name for p in figures.iterdir()} == {
        f"{stem}.{extension}" for stem in stems for extension in ("png", "pdf")
    }
    assert (figures / "runge.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert (figures / "runge.pdf").read_bytes().startswith(b"%PDF-")

    with (tables / "tabulated.csv").open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        assert rows.fieldnames == ["quantity", "rule", "n", "h", "value", "evaluations",
                                   "abs_error_to_sinc"]
        values = {row["quantity"]: float(row["value"]) for row in rows}
    assert values["simpson"] == pytest.approx(1.6054185833333333, abs=1e-14, rel=0)
    assert values["estimated_error"] == abs(values["correction"])

    with (tables / "equal_budget.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {int(row["n"]) for row in rows} == {100, 1000}
    assert all(int(row["n"]) == int(row["deterministic_evaluations"]) for row in rows)
