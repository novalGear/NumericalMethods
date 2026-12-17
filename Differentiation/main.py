import argparse
import logging
import math
from pathlib import Path

from .diff_engine import DifferentiationEngine
from .diff_methods import differentiation_methods
from .reporting import save_error_tables

LAB_DIR = Path(__file__).resolve().parent

differentiator: DifferentiationEngine = DifferentiationEngine()

for method_name, method in differentiation_methods.items():
    differentiator.add_method(method_name, method)

differentiator.add_sample(
    "sin(x^2)",
    lambda x: math.sin(x**2),
    lambda x: 2 * x * math.cos(x**2),
)
differentiator.add_sample(
    "cos(sin(x))",
    lambda x: math.cos(math.sin(x)),
    lambda x: -math.sin(math.sin(x)) * math.cos(x),
)
differentiator.add_sample(
    "exp(sin(cos(x)))",
    lambda x: math.exp(math.sin(math.cos(x))),
    lambda x: (
        -math.exp(math.sin(math.cos(x)))
        * math.cos(math.cos(x))
        * math.sin(x)
    ),
)
differentiator.add_sample(
    "ln(x+3)",
    lambda x: math.log(x + 3),
    lambda x: 1 / (x + 3),
)
differentiator.add_sample(
    "(x+3)^0.5",
    lambda x: math.sqrt(x + 3),
    lambda x: 1 / (2 * math.sqrt(x + 3)),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the numerical differentiation sweep.")
    parser.add_argument("--x0", type=float, default=1.0, help="evaluation point (default: 1)")
    parser.add_argument("--output-dir", type=Path, default=LAB_DIR,
                        help="write results/ and plots/ under this directory")
    args = parser.parse_args()
    if not math.isfinite(args.x0) or args.x0 - 3 <= -3:
        parser.error("--x0 must be finite and x0 - 3 must exceed -3 for the log stencil")
    smallest_step = 2.0 ** -20
    if not args.x0 - smallest_step < args.x0 < args.x0 + smallest_step:
        parser.error("--x0 is too large to resolve the smallest step in float64")

    from .plotting import save_error_plots

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    results = differentiator.run_all(x=args.x0)
    tables = save_error_tables(results, args.output_dir / "results")
    plots = save_error_plots(results, args.output_dir / "plots")
    for output_path in (*tables, *plots):
        print(output_path)


if __name__ == "__main__":
    main()
