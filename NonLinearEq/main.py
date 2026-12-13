"""Command-line entry point for the nonlinear equation lab."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from . import integration


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the nonlinear equation lab.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--integration-only",
        action="store_true",
        help="check the baseline runs without generating the full experiment suite",
    )
    parser.add_argument(
        "--grid-size", type=int, help="override the full suite's starting-point grid size"
    )
    args = parser.parse_args(argv)

    rows = integration.run_integration()
    print(integration.format_integration(rows))
    path = args.output_dir / "tables" / "integration_metrics.csv"
    failed = any(row.verdict == "FAIL" for row in rows)

    try:
        if not failed and not args.integration_only:
            from .experiments import run_experiments

            kwargs = {} if args.grid_size is None else {"grid_size": args.grid_size}
            run_experiments(args.output_dir, **kwargs)
    finally:
        # Keep the exported verdicts in sync with the table printed above.
        integration.write_integration_metrics(rows, path)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
