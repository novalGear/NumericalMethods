import argparse
from pathlib import Path

import numpy as np

from .convergence import (
    GridConvergenceStudy,
    run_grid_convergence,
    run_smooth_harmonic_verification,
)
from .experiments import (
    AllSolverComparisonStudy,
    CGPCGStudy,
    SolverScalingStudy,
    compare_methods,
    run_all_solver_comparison,
    run_cg_pcg_study,
    run_multigrid_study,
    run_solver_scaling,
    scan_sor,
)
from .model import BoundaryConditions, HeatProblem, StoppingCriteria, StoppingRule
from .plotting import save_experiment_plots
from .serialization import write_experiment


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results"


def _parse_grid(value: str) -> tuple[int, int]:
    try:
        nx_text, ny_text = value.lower().split("x")
        nx, ny = int(nx_text), int(ny_text)
    except (ValueError, AttributeError) as error:
        raise ValueError("grid must use NXxNY notation") from error
    if nx < 3 or ny < 3:
        raise ValueError("grid dimensions must be at least 3")
    return nx, ny


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Solve the steady two-dimensional heat equation."
    )
    parser.add_argument("--nx", type=int, default=11)
    parser.add_argument("--ny", type=int, default=9)
    parser.add_argument("--lx", type=float, default=2.0)
    parser.add_argument("--ly", type=float, default=1.0)
    parser.add_argument("--left", type=float, default=0.0)
    parser.add_argument("--right", type=float, default=100.0)
    parser.add_argument("--bottom", type=float, default=20.0)
    parser.add_argument("--top", type=float, default=60.0)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--max-iterations", type=int, default=100_000)
    parser.add_argument("--omega", type=float, default=1.5)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--cg-pcg-experiment",
        action="store_true",
        help="run the separate heterogeneous-conductivity CG/PCG study",
    )
    parser.add_argument(
        "--cg-pcg-gamma",
        type=float,
        action="append",
        help="conductivity contrast (repeatable; default: 1,10,100,1000)",
    )
    parser.add_argument(
        "--cg-pcg-grid",
        type=_parse_grid,
        action="append",
        metavar="NXxNY",
        help="study grid (repeatable; default: 33x17)",
    )
    parser.add_argument(
        "--multigrid-study",
        action="store_true",
        help="run the separate fixed-grid Gauss-Seidel versus multigrid study",
    )
    parser.add_argument(
        "--mg-grid",
        type=_parse_grid,
        default=(65, 65),
        metavar="NXxNY",
        help="multigrid study grid (default: 65x65)",
    )
    parser.add_argument("--mg-pre-sweeps", type=int, default=2)
    parser.add_argument("--mg-post-sweeps", type=int, default=2)
    parser.add_argument("--mg-repetitions", type=int, default=3)
    parser.add_argument(
        "--all-solvers-comparison",
        action="store_true",
        help=(
            "run all seven solvers on a fixed 65x65 problem; repeated Python "
            "stationary solves may take minutes"
        ),
    )
    parser.add_argument(
        "--all-solvers-repetitions",
        type=int,
        default=3,
        help="timing repetitions for the all-solvers comparison (default: 3)",
    )
    args = parser.parse_args()
    if args.multigrid_study:
        mg_nx, mg_ny = args.mg_grid
        if (mg_nx - 2) * (mg_ny - 2) <= 1000:
            parser.error("--mg-grid must contain more than 1000 interior unknowns")
    if args.all_solvers_comparison and args.all_solvers_repetitions < 1:
        parser.error("--all-solvers-repetitions must be positive")

    problem = HeatProblem(
        args.lx,
        args.ly,
        args.nx,
        args.ny,
        BoundaryConditions(args.left, args.right, args.bottom, args.top),
    )
    criteria = StoppingCriteria(args.tolerance, args.max_iterations)
    all_solver_comparison = None
    if args.all_solvers_comparison:
        all_solver_problem = HeatProblem(
            args.lx,
            args.ly,
            65,
            65,
            problem.boundaries,
        )
        all_solver_comparison = run_all_solver_comparison(
            all_solver_problem,
            StoppingCriteria(
                args.tolerance,
                args.max_iterations,
                StoppingRule.RELATIVE_L2,
            ),
            sor_omega=args.omega,
            pre_sweeps=args.mg_pre_sweeps,
            post_sweeps=args.mg_post_sweeps,
            repetitions=args.all_solvers_repetitions,
        )
    comparison = compare_methods(problem, criteria, args.omega)
    scan = scan_sor(
        problem,
        tuple(float(value) for value in np.arange(1.0, 2.0, 0.1)),
        criteria,
    )
    ordinary = run_grid_convergence(
        problem,
        StoppingCriteria(1e-9, max(args.max_iterations, 200_000)),
        levels=3,
        omega=args.omega,
        retain_fields=True,
    )
    smooth = run_smooth_harmonic_verification()
    scaling = run_solver_scaling()
    cg_pcg = None
    if args.cg_pcg_experiment:
        study_arguments = {}
        if args.cg_pcg_grid is not None:
            study_arguments["grids"] = tuple(args.cg_pcg_grid)
        if args.cg_pcg_gamma is not None:
            study_arguments["gammas"] = tuple(args.cg_pcg_gamma)
        cg_pcg = run_cg_pcg_study(**study_arguments)
    multigrid = None
    if args.multigrid_study:
        mg_nx, mg_ny = args.mg_grid
        mg_problem = HeatProblem(
            args.lx,
            args.ly,
            mg_nx,
            mg_ny,
            problem.boundaries,
        )
        multigrid = run_multigrid_study(
            mg_problem,
            StoppingCriteria(
                args.tolerance,
                args.max_iterations,
                StoppingRule.RELATIVE_L2,
            ),
            pre_sweeps=args.mg_pre_sweeps,
            post_sweeps=args.mg_post_sweeps,
            repetitions=args.mg_repetitions,
        )
    output_paths = (
        *write_experiment(
            comparison,
            scan,
            args.output_dir,
            ordinary,
            smooth,
            scaling,
            cg_pcg,
            multigrid,
            all_solver_comparison,
        ),
        *save_experiment_plots(
            comparison,
            scan,
            args.output_dir,
            ordinary,
            smooth,
            scaling,
            cg_pcg,
            multigrid,
            all_solver_comparison,
        ),
    )

    print(
        f"{'Method':<16} {'Status':<10} {'Iterations':>10} "
        f"{'Residual':>13} {'Runtime (s)':>12}"
    )
    for run in comparison.runs:
        result = run.result
        print(
            f"{result.method:<16} {result.status.value:<10} "
            f"{result.iterations:>10d} {result.final_residual:>13.3e} "
            f"{run.elapsed_seconds:>12.4f}"
        )

    print(f"\n{'omega':>7} {'Status':<10} {'Iterations':>10} {'Residual':>13}")
    for point in scan.points:
        print(
            f"{point.omega:>7.2f} {point.status.value:<10} "
            f"{point.iterations:>10d} {point.final_residual:>13.3e}"
        )
    best = "none" if scan.best_omega is None else f"{scan.best_omega:g}"
    print(f"Best converged SOR omega: {best}")

    _print_study("Ordinary nested-grid study", ordinary, exact=False)
    _print_study("Smooth harmonic exact verification", smooth, exact=True)
    _print_scaling(scaling)
    if cg_pcg is not None:
        _print_cg_pcg(cg_pcg)
    if multigrid is not None:
        print("\nGauss-Seidel versus multigrid")
        print(
            f"{'Method':<16} {'Status':<10} {'Iterations':>10} "
            f"{'Median (s)':>12} {'FGE work':>12}"
        )
        for label, run in (
            ("gauss_seidel", multigrid.gauss_seidel),
            ("multigrid", multigrid.multigrid),
        ):
            print(
                f"{label:<16} {run.result.status.value:<10} "
                f"{run.result.iterations:>10d} "
                f"{run.median_elapsed_seconds:>12.4f} "
                f"{run.total_work_fge:>12.3f}"
            )
        difference = multigrid.max_temperature_difference
        print(
            "Maximum temperature difference: "
            + ("unavailable" if difference is None else f"{difference:.3e}")
        )
    if all_solver_comparison is not None:
        _print_all_solver_comparison(all_solver_comparison)
    print(f"\nWrote {len(output_paths)} files to {args.output_dir}")


def _print_study(
    title: str, study: GridConvergenceStudy, *, exact: bool
) -> None:
    error_label = "Exact error" if exact else "E(h)"
    print(
        f"\n{title}\n"
        f"{'Grid':<12} {'Status':<10} {'h':>10} {'Iterations':>10} "
        f"{'Residual':>13} {error_label:>13} {'p':>8}"
    )
    for point in study.points:
        error = point.exact_error if exact else point.grid_difference
        order = point.exact_order if exact else point.observed_order
        error_text = "-" if error is None else f"{error:.3e}"
        order_text = "-" if order is None else f"{order:.3f}"
        grid = f"{point.grid[0]}x{point.grid[1]}"
        print(
            f"{grid:<12} {point.status.value:<10} {point.h:>10.3e} "
            f"{point.iterations:>10d} {point.final_residual:>13.3e} "
            f"{error_text:>13} {order_text:>8}"
        )


def _print_scaling(study: SolverScalingStudy) -> None:
    print(
        f"\nSolver scaling (fixed SOR omega={study.sor_omega:g}, "
        f"{study.criteria.rule.value}, tolerance={study.criteria.tolerance:g})\n"
        f"{'Grid':<10} {'N':>8} {'Method':<16} {'Status':<10} "
        f"{'Iterations':>10} {'Rel L2 res.':>13} {'Abs max res.':>13} "
        f"{'Runtime (s)':>12}"
    )
    for point in study.points:
        grid = f"{point.grid[0]}x{point.grid[1]}"
        print(
            f"{grid:<10} {point.unknowns:>8d} {point.method:<16} "
            f"{point.status.value:<10} {point.iterations:>10d} "
            f"{point.final_relative_residual_l2:>13.3e} "
            f"{point.final_absolute_max_residual:>13.3e} "
            f"{point.elapsed_seconds:>12.4f}"
        )


def _print_cg_pcg(study: CGPCGStudy) -> None:
    print(
        f"\nCG vs PCG heterogeneous conductivity "
        f"({study.criteria.rule.value}, tolerance={study.criteria.tolerance:g})\n"
        f"{'Grid':<10} {'gamma':>8} {'Method':<8} {'Status':<10} "
        f"{'Iterations':>10} {'Rel L2 res.':>13} {'Runtime (s)':>12}"
    )
    for case in study.cases:
        grid = f"{case.grid[0]}x{case.grid[1]}"
        for run in (case.cg, case.pcg):
            result = run.result
            print(
                f"{grid:<10} {case.gamma:>8g} {result.method:<8} "
                f"{result.status.value:<10} {result.iterations:>10d} "
                f"{result.history[-1].relative_residual_l2:>13.3e} "
                f"{run.elapsed_seconds:>12.4f}"
            )


def _print_all_solver_comparison(study: AllSolverComparisonStudy) -> None:
    print(
        f"\nAll-solvers comparison ({study.problem.nx}x{study.problem.ny}, "
        f"{study.criteria.rule.value}, tolerance={study.criteria.tolerance:g})\n"
        f"{'Method':<16} {'Status':<10} {'Iterations*':>12} "
        f"{'Rel L2 res.':>13} {'Median (s)':>12}"
    )
    for run in study.runs:
        result = run.result
        print(
            f"{result.method:<16} {result.status.value:<10} "
            f"{result.iterations:>12d} "
            f"{result.history[-1].relative_residual_l2:>13.3e} "
            f"{run.median_elapsed_seconds:>12.4f}"
        )
    available = [
        difference.max_difference
        for difference in study.pairwise_differences
        if difference.max_difference is not None
    ]
    unavailable = len(study.pairwise_differences) - len(available)
    agreement = "unavailable" if not available else f"{max(available):.3e}"
    print(f"Largest converged-pair temperature difference: {agreement}")
    if unavailable:
        print(f"Field agreement unavailable for {unavailable} nonconverged pair(s).")
    print("* Iterations are method-specific: sweeps, Krylov steps, or V-cycles.")


if __name__ == "__main__":
    main()
