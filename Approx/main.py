"""Run the population study and export its tables and figures."""

import argparse
import sys
from pathlib import Path


APPROX_DIR = Path(__file__).resolve().parent

if __package__ in (None, ""):
    # Direct script execution puts Approx/, rather than its parent, on sys.path.
    sys.path.insert(0, str(APPROX_DIR.parent))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=APPROX_DIR / "results",
        help="write figures/ and tables/ under this directory (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    from Approx.src.artifacts import write_artifacts
    from Approx.src.experiments import run_experiments
    from Approx.src.population import load_population

    data = load_population(APPROX_DIR / "data")
    study = run_experiments(data)
    output_dir = args.output_dir.resolve()
    write_artifacts(study, data, output_dir)

    print(f"Primary least-squares degree: {study.selected_degree} (historical 10-year MAE)")
    if not data.modern_history:
        print("Modern study skipped: no modern history.")
    else:
        print(f"Modern least-squares degree: {study.modern_selected_degree} (historical 10-year MAE)")
        if data.modern_control is None:
            print("Modern forecast skipped: no modern control; historical validation is still available.")
    tables = output_dir / "tables"
    for stem in ("primary_forecasts", "horizon_summary", "modern_forecasts", "modern_horizon_summary"):
        if stem in study.tables:
            print(tables / f"{stem}.csv")
    print(f"Figures: {output_dir / 'figures'}")


if __name__ == "__main__":
    main()
