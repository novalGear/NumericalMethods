"""Run and export all Lab 5 experiments without an interactive backend."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from . import monte_carlo, studies
from .artifacts import write_results
from .problems import SINC_INTEGRAL, sinc
from .quadrature import Rule, integrate


@dataclass(frozen=True)
class BudgetRow:
    n: int
    rule: str
    deterministic_evaluations: int
    deterministic_abs_error: float
    mc_rmse: float


def _equal_budgets(mc_rows):
    rows = []
    for mc in mc_rows:
        # These rules span orders 2, 4 and 8 and can use each decimal budget exactly.
        for rule, panels in (
            (Rule.MIDPOINT, mc.n), (Rule.TRAPEZOID, mc.n - 1),
            (Rule.GAUSS2, mc.n // 2), (Rule.GAUSS4, mc.n // 4),
        ):
            result = integrate(sinc, 0.0, 2.0, panels, rule)
            rows.append(BudgetRow(mc.n, rule.value, result.evaluations,
                                  abs(result.value - SINC_INTEGRAL), mc.rmse))
    return tuple(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--quick", action="store_true", help="Use smaller sweeps for a smoke run")
    args = parser.parse_args(argv)

    panels = tuple(2**k for k in range(1, 7 if args.quick else 13))
    samples = tuple(10**k for k in range(2, 4 if args.quick else 7))
    smooth, efficiency = studies.smooth(panels, timing_repeats=3 if args.quick else 7)
    mc_rows = monte_carlo.study(samples)
    write_results(
        args.output_dir, tabulated=studies.tabulated(), smooth=smooth, efficiency=efficiency,
        singular=studies.singular(panels), oscillatory=studies.oscillatory(panels),
        monte_carlo=mc_rows, comparison=_equal_budgets(mc_rows),
    )
    print(f"Integration results: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
