"""Summarize the dyadic sweep and serialize its measured float values."""

import csv
import math
from collections.abc import Sequence
from itertools import groupby
from pathlib import Path
from statistics import median
from sys import float_info

from .diff_engine import DifferentiationResult


THEORETICAL_ORDERS = {"D_1": 1, "D_2": 1, "D_3": 2, "D_4": 4, "D_5": 6}


def estimate_order(
    series: Sequence[DifferentiationResult],
) -> tuple[float | None, float | None, float | None]:
    """Return the median order and (min h, max h) of the finest stable window."""
    points = sorted(series, key=lambda row: row.n)
    slopes = []
    for coarse, fine in zip(points, points[1:]):
        eligible = fine.h == coarse.h / 2 and all(
            math.isfinite(row.abs_error)
            and row.abs_error > 32 * float_info.epsilon * max(1, abs(row.derivative_exact)) / row.h
            for row in (coarse, fine)
        )
        slopes.append(math.log2(coarse.abs_error) - math.log2(fine.abs_error) if eligible else math.nan)

    for i in range(len(slopes) - 3, -1, -1):
        window = slopes[i : i + 3]
        if all(slope > 0 for slope in window) and max(window) - min(window) <= 0.125:
            return median(window), points[i + 3].h, points[i].h
    return None, None, None


def save_error_tables(
    results: Sequence[DifferentiationResult], output_dir: Path,
) -> tuple[Path, Path]:
    """Write stable, round-trip-precision CSVs for a single evaluation point."""
    output_dir.mkdir(parents=True, exist_ok=True)
    errors_path = output_dir / "diff_errors.csv"
    summary_path = output_dir / "diff_summary.csv"
    ordered = sorted(results, key=lambda row: (row.function_name, row.method_name, row.n))

    with errors_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("function_id", "x0", "method", "n", "h", "derivative_exact",
                         "derivative_numeric", "abs_error"))
        writer.writerows(
            (row.function_name, row.x, row.method_name, row.n, row.h, row.derivative_exact,
             row.derivative_numeric, row.abs_error)
            for row in ordered
        )

    with summary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("function_id", "method", "theoretical_order", "observed_order",
                         "slope_h_min", "slope_h_max", "h_best_tested", "min_abs_error"))
        for (function, method), group in groupby(ordered, key=lambda row: (row.function_name, row.method_name)):
            series = list(group)
            best = min(series, key=lambda row: (row.abs_error, -row.h))
            writer.writerow((function, method, THEORETICAL_ORDERS[method], *estimate_order(series),
                             best.h, best.abs_error))

    return errors_path, summary_path
