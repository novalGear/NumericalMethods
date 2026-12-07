import csv
import json
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from .convergence import GridConvergenceStudy
from .experiments import (
    AllSolverComparisonStudy,
    CGPCGStudy,
    MethodComparison,
    MultigridStudy,
    SolverScalingStudy,
    SorScan,
)


def write_experiment(
    comparison: MethodComparison,
    sor_scan: SorScan,
    output_dir: str | PathLike[str],
    grid_convergence: GridConvergenceStudy | None = None,
    smooth_verification: GridConvergenceStudy | None = None,
    solver_scaling: SolverScalingStudy | None = None,
    cg_pcg_study: CGPCGStudy | None = None,
    multigrid_study: MultigridStudy | None = None,
    all_solver_comparison: AllSolverComparisonStudy | None = None,
) -> tuple[Path, ...]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    metrics_path = directory / "heat_methods.csv"
    _write_csv(
        metrics_path,
        (
            "method",
            "omega",
            "iterations",
            "final_residual",
            "elapsed_seconds",
            "status",
        ),
        (
            {
                "method": run.result.method,
                "omega": run.result.omega,
                "iterations": run.result.iterations,
                "final_residual": run.result.final_residual,
                "elapsed_seconds": run.elapsed_seconds,
                "status": run.result.status.value,
            }
            for run in comparison.runs
        ),
    )

    history_path = directory / "heat_history.csv"
    _write_csv(
        history_path,
        (
            "method",
            "iteration",
            "residual",
            "relative_residual_l2",
            "delta",
            "relative_delta",
        ),
        (
            {
                "method": run.result.method,
                "iteration": point.iteration,
                "residual": point.residual,
                "relative_residual_l2": point.relative_residual_l2,
                "delta": point.delta,
                "relative_delta": point.relative_delta,
            }
            for run in comparison.runs
            for point in run.result.history
        ),
    )

    scan_path = directory / "heat_sor_scan.csv"
    _write_csv(
        scan_path,
        ("omega", "iterations", "final_residual", "elapsed_seconds", "status"),
        (
            {
                "omega": point.omega,
                "iterations": point.iterations,
                "final_residual": point.final_residual,
                "elapsed_seconds": point.elapsed_seconds,
                "status": point.status.value,
            }
            for point in sor_scan.points
        ),
    )

    fields_path = directory / "heat_fields.npz"
    np.savez(
        fields_path,
        x=comparison.problem.x,
        y=comparison.problem.y,
        **{run.result.method: run.result.field for run in comparison.runs},
    )

    summary_path = directory / "heat_summary.json"
    summary: dict[str, Any] = {
        "problem": {
            "lx": comparison.problem.lx,
            "ly": comparison.problem.ly,
            "nx": comparison.problem.nx,
            "ny": comparison.problem.ny,
            "hx": comparison.problem.hx,
            "hy": comparison.problem.hy,
        },
        "stopping_criteria": {
            "tolerance": comparison.criteria.tolerance,
            "max_iterations": comparison.criteria.max_iterations,
            "rule": comparison.criteria.rule.value,
        },
        "methods": [
            {
                "method": run.result.method,
                "omega": run.result.omega,
                "iterations": run.result.iterations,
                "final_residual": run.result.final_residual,
                "elapsed_seconds": run.elapsed_seconds,
                "status": run.result.status.value,
            }
            for run in comparison.runs
        ],
        "pairwise_differences": [
            difference.__dict__ for difference in comparison.pairwise_differences
        ],
        "best_sor_omega": sor_scan.best_omega,
    }
    paths = [metrics_path, history_path, scan_path, fields_path, summary_path]

    if grid_convergence is not None:
        path = directory / "heat_grid_convergence.csv"
        _write_convergence(path, grid_convergence)
        summary["ordinary_grid_convergence"] = _convergence_summary(grid_convergence)
        paths.append(path)
    if smooth_verification is not None:
        path = directory / "heat_smooth_verification.csv"
        _write_convergence(path, smooth_verification)
        summary["smooth_exact_verification"] = _convergence_summary(
            smooth_verification
        )
        paths.append(path)
    if solver_scaling is not None:
        path = directory / "heat_solver_scaling.csv"
        records = _scaling_records(solver_scaling)
        _write_csv(
            path,
            (
                "ny",
                "nx",
                "unknowns",
                "method",
                "status",
                "iterations",
                "elapsed_seconds",
                "final_absolute_max_residual",
                "final_relative_residual_l2",
                "stopping_rule",
                "tolerance",
                "max_iterations",
            ),
            records,
        )
        summary["solver_scaling"] = {
            "sor_omega": solver_scaling.sor_omega,
            "stopping_criteria": {
                "tolerance": solver_scaling.criteria.tolerance,
                "max_iterations": solver_scaling.criteria.max_iterations,
                "rule": solver_scaling.criteria.rule.value,
            },
            "points": records,
        }
        paths.append(path)

    if cg_pcg_study is not None:
        metrics_path = directory / "heat_cg_pcg_metrics.csv"
        history_path = directory / "heat_cg_pcg_histories.csv"
        fields_path = directory / "heat_cg_pcg_fields.npz"
        metric_records = _cg_pcg_metric_records(cg_pcg_study)
        _write_csv(
            metrics_path,
            (
                "nx",
                "ny",
                "unknowns",
                "gamma",
                "nominal_interface_x",
                "effective_transition_face_x",
                "method",
                "status",
                "iterations",
                "elapsed_seconds",
                "final_absolute_max_residual",
                "final_relative_residual_l2",
                "max_field_difference",
                "condition_number",
                "preconditioned_condition_number",
            ),
            metric_records,
        )
        _write_csv(
            history_path,
            (
                "nx",
                "ny",
                "gamma",
                "method",
                "status",
                "iteration",
                "true_relative_residual_l2",
                "absolute_max_residual",
            ),
            _cg_pcg_history_records(cg_pcg_study),
        )
        archive: dict[str, np.ndarray] = {}
        for index, case in enumerate(cg_pcg_study.cases):
            prefix = f"case{index:04d}"
            archive[f"{prefix}_nx"] = np.array(case.grid[0], dtype=np.int64)
            archive[f"{prefix}_ny"] = np.array(case.grid[1], dtype=np.int64)
            archive[f"{prefix}_gamma"] = np.array(case.gamma, dtype=np.float64)
            archive[f"{prefix}_x"] = case.problem.x
            archive[f"{prefix}_y"] = case.problem.y
            archive[f"{prefix}_conductivity"] = case.problem.conductivity_values
            archive[f"{prefix}_initial"] = case.initial
            archive[f"{prefix}_cg"] = case.cg.result.field
            archive[f"{prefix}_pcg"] = case.pcg.result.field
        np.savez(fields_path, **archive)
        summary["cg_pcg_study"] = _cg_pcg_summary(
            cg_pcg_study, metric_records
        )
        paths.extend((metrics_path, history_path, fields_path))

    if multigrid_study is not None:
        metrics_path = directory / "heat_multigrid_metrics.csv"
        history_path = directory / "heat_multigrid_histories.csv"
        timings_path = directory / "heat_multigrid_timings.csv"
        snapshots_path = directory / "heat_multigrid_snapshots.npz"
        metric_records = _multigrid_metric_records(multigrid_study)
        history_records = _multigrid_history_records(multigrid_study)
        timing_records = _multigrid_timing_records(multigrid_study)
        _write_csv(
            metrics_path,
            (
                "method",
                "work_unit",
                "nx",
                "ny",
                "unknowns",
                "stopping_rule",
                "tolerance",
                "status",
                "iterations",
                "final_absolute_max_residual",
                "final_relative_residual_l2",
                "median_elapsed_seconds",
                "total_work_fge",
                "timing_repetitions",
                "max_temperature_difference",
            ),
            metric_records,
        )
        _write_csv(
            history_path,
            (
                "method",
                "work_unit",
                "iteration",
                "relative_residual_l2",
                "absolute_max_residual",
                "elapsed_seconds",
                "cumulative_work_fge",
            ),
            history_records,
        )
        _write_csv(
            timings_path,
            ("method", "work_unit", "repetition", "elapsed_seconds"),
            timing_records,
        )
        snapshot_metadata = _write_multigrid_snapshots(
            snapshots_path, multigrid_study
        )
        summary["multigrid_study"] = _multigrid_summary(
            multigrid_study, metric_records, snapshot_metadata
        )
        paths.extend(
            (metrics_path, history_path, timings_path, snapshots_path)
        )

    if all_solver_comparison is not None:
        metrics_path = directory / "heat_all_solver_metrics.csv"
        timings_path = directory / "heat_all_solver_timings.csv"
        histories_path = directory / "heat_all_solver_histories.csv"
        fields_path = directory / "heat_all_solver_fields.npz"
        metric_records = _all_solver_metric_records(all_solver_comparison)
        _write_csv(
            metrics_path,
            (
                "method",
                "status",
                "nx",
                "ny",
                "unknowns",
                "stopping_rule",
                "tolerance",
                "max_iterations",
                "omega",
                "pre_sweeps",
                "post_sweeps",
                "iterations",
                "final_absolute_max_residual",
                "final_relative_residual_l2",
                "median_elapsed_seconds",
                "timing_repetitions",
            ),
            metric_records,
        )
        _write_csv(
            timings_path,
            (
                "method",
                "status",
                "nx",
                "ny",
                "unknowns",
                "repetition",
                "elapsed_seconds",
            ),
            _all_solver_timing_records(all_solver_comparison),
        )
        _write_csv(
            histories_path,
            (
                "method",
                "status",
                "nx",
                "ny",
                "unknowns",
                "stopping_rule",
                "tolerance",
                "max_iterations",
                "iteration",
                "absolute_max_residual",
                "relative_residual_l2",
                "delta",
                "relative_delta",
            ),
            _all_solver_history_records(all_solver_comparison),
        )
        np.savez(
            fields_path,
            x=all_solver_comparison.problem.x,
            y=all_solver_comparison.problem.y,
            initial=all_solver_comparison.initial,
            **{
                run.result.method: run.result.field
                for run in all_solver_comparison.runs
            },
        )
        summary["all_solver_comparison"] = _all_solver_summary(
            all_solver_comparison, metric_records
        )
        paths.extend((metrics_path, timings_path, histories_path, fields_path))

    summary_path.write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return tuple(paths)


def _write_convergence(path: Path, study: GridConvergenceStudy) -> None:
    _write_csv(
        path,
        (
            "ny",
            "nx",
            "method",
            "h",
            "iterations",
            "final_residual",
            "status",
            "grid_difference",
            "observed_order",
            "exact_error",
            "exact_order",
        ),
        _convergence_records(study),
    )


def _convergence_records(study: GridConvergenceStudy) -> list[dict[str, Any]]:
    return [
        {
            "ny": point.grid[0],
            "nx": point.grid[1],
            "method": study.method,
            "h": point.h,
            "iterations": point.iterations,
            "final_residual": point.final_residual,
            "status": point.status.value,
            "grid_difference": point.grid_difference,
            "observed_order": point.observed_order,
            "exact_error": point.exact_error,
            "exact_order": point.exact_order,
        }
        for point in study.points
    ]


def _convergence_summary(study: GridConvergenceStudy) -> dict[str, Any]:
    return {"method": study.method, "points": _convergence_records(study)}


def _scaling_records(study: SolverScalingStudy) -> list[dict[str, Any]]:
    return [
        {
            "ny": point.grid[0],
            "nx": point.grid[1],
            "unknowns": point.unknowns,
            "method": point.method,
            "status": point.status.value,
            "iterations": point.iterations,
            "elapsed_seconds": point.elapsed_seconds,
            "final_absolute_max_residual": point.final_absolute_max_residual,
            "final_relative_residual_l2": point.final_relative_residual_l2,
            "stopping_rule": study.criteria.rule.value,
            "tolerance": study.criteria.tolerance,
            "max_iterations": study.criteria.max_iterations,
        }
        for point in study.points
    ]


def _cg_pcg_metric_records(study: CGPCGStudy) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for case in study.cases:
        for run in (case.cg, case.pcg):
            result = run.result
            records.append(
                {
                    "nx": case.grid[0],
                    "ny": case.grid[1],
                    "unknowns": (case.grid[0] - 2) * (case.grid[1] - 2),
                    "gamma": case.gamma,
                    "nominal_interface_x": study.interface_x,
                    "effective_transition_face_x": case.effective_interface_x,
                    "method": result.method,
                    "status": result.status.value,
                    "iterations": result.iterations,
                    "elapsed_seconds": run.elapsed_seconds,
                    "final_absolute_max_residual": result.final_residual,
                    "final_relative_residual_l2": (
                        result.history[-1].relative_residual_l2
                    ),
                    "max_field_difference": case.max_field_difference,
                    "condition_number": case.condition_number,
                    "preconditioned_condition_number": (
                        case.preconditioned_condition_number
                    ),
                }
            )
    return records


def _cg_pcg_history_records(study: CGPCGStudy) -> list[dict[str, Any]]:
    return [
        {
            "nx": case.grid[0],
            "ny": case.grid[1],
            "gamma": case.gamma,
            "method": run.result.method,
            "status": run.result.status.value,
            "iteration": point.iteration,
            "true_relative_residual_l2": point.relative_residual_l2,
            "absolute_max_residual": point.residual,
        }
        for case in study.cases
        for run in (case.cg, case.pcg)
        for point in run.result.history
    ]


def _cg_pcg_summary(
    study: CGPCGStudy, metric_records: list[dict[str, Any]]
) -> dict[str, Any]:
    boundaries = study.boundaries
    return {
        "scenario": study.scenario,
        "geometry": {"lx": study.lx, "ly": study.ly},
        "boundaries": {
            "left": boundaries.left,
            "right": boundaries.right,
            "bottom": boundaries.bottom,
            "top": boundaries.top,
        },
        "interface": {
            "orientation": "vertical",
            "nominal_x": study.interface_x,
            "effective_faces_by_grid": [
                {"nx": nx, "ny": ny, "x": next(
                    case.effective_interface_x
                    for case in study.cases
                    if case.grid == (nx, ny)
                )}
                for nx, ny in study.grids
            ],
        },
        "materials": {"left_conductivity": 1.0, "right_conductivity": "gamma"},
        "gammas": list(study.gammas),
        "grids": [{"nx": nx, "ny": ny} for nx, ny in study.grids],
        "stopping_criteria": {
            "tolerance": study.criteria.tolerance,
            "max_iterations": study.criteria.max_iterations,
            "rule": study.criteria.rule.value,
        },
        "timing_policy": study.timing_policy,
        "condition_estimate_max_unknowns": study.condition_max_unknowns,
        "runs": metric_records,
    }


def _multigrid_runs(study: MultigridStudy) -> tuple[tuple[str, str, Any], ...]:
    return (
        ("gauss_seidel", "GS sweep", study.gauss_seidel),
        ("multigrid", "V-cycle", study.multigrid),
    )


def _multigrid_metric_records(study: MultigridStudy) -> list[dict[str, Any]]:
    records = []
    for method, work_unit, run in _multigrid_runs(study):
        final_relative = (
            run.result.history[-1].relative_residual_l2
            if run.result.history
            else None
        )
        records.append(
            {
                "method": method,
                "work_unit": work_unit,
                "nx": study.problem.nx,
                "ny": study.problem.ny,
                "unknowns": (study.problem.nx - 2) * (study.problem.ny - 2),
                "stopping_rule": study.criteria.rule.value,
                "tolerance": study.criteria.tolerance,
                "status": run.result.status.value,
                "iterations": run.result.iterations,
                "final_absolute_max_residual": run.result.final_residual,
                "final_relative_residual_l2": final_relative,
                "median_elapsed_seconds": run.median_elapsed_seconds,
                "total_work_fge": run.total_work_fge,
                "timing_repetitions": len(run.durations),
                "max_temperature_difference": study.max_temperature_difference,
            }
        )
    return _json_safe(records)


def _multigrid_history_records(study: MultigridStudy) -> list[dict[str, Any]]:
    records = [
        {
            "method": method,
            "work_unit": work_unit,
            "iteration": point.iteration,
            "relative_residual_l2": point.relative_residual_l2,
            "absolute_max_residual": point.absolute_max_residual,
            "elapsed_seconds": point.elapsed_seconds,
            "cumulative_work_fge": point.cumulative_work_fge,
        }
        for method, work_unit, run in _multigrid_runs(study)
        for point in run.trace
    ]
    return _json_safe(records)


def _multigrid_timing_records(study: MultigridStudy) -> list[dict[str, Any]]:
    records = [
        {
            "method": method,
            "work_unit": work_unit,
            "repetition": repetition,
            "elapsed_seconds": duration,
        }
        for method, work_unit, run in _multigrid_runs(study)
        for repetition, duration in enumerate(run.durations, start=1)
    ]
    return _json_safe(records)


def _write_multigrid_snapshots(
    path: Path, study: MultigridStudy
) -> list[dict[str, Any]]:
    archive: dict[str, np.ndarray] = {
        "x": study.problem.x[1:-1],
        "y": study.problem.y[1:-1],
        "field_x": study.problem.x,
        "field_y": study.problem.y,
        "initial": study.initial,
        "gauss_seidel_temperature": study.gauss_seidel.result.field,
        "multigrid_temperature": study.multigrid.result.field,
    }
    metadata = []
    for snapshot in study.snapshots:
        key = f"{snapshot.method}_iteration{snapshot.iteration:06d}_residual"
        archive[key] = snapshot.residual
        metadata.append(
            {
                "key": key,
                "method": snapshot.method,
                "iteration": snapshot.iteration,
                "work_unit": snapshot.work_unit,
            }
        )
    np.savez(path, **archive)
    return metadata


def _multigrid_summary(
    study: MultigridStudy,
    metric_records: list[dict[str, Any]],
    snapshot_metadata: list[dict[str, Any]],
) -> dict[str, Any]:
    problem = study.problem
    boundaries = problem.boundaries
    return {
        "problem": {
            "lx": problem.lx,
            "ly": problem.ly,
            "nx": problem.nx,
            "ny": problem.ny,
            "hx": problem.hx,
            "hy": problem.hy,
            "boundaries": {
                "left": _input_metadata(boundaries.left),
                "right": _input_metadata(boundaries.right),
                "bottom": _input_metadata(boundaries.bottom),
                "top": _input_metadata(boundaries.top),
            },
            "conductivity": _input_metadata(problem.conductivity),
        },
        "stopping_criteria": {
            "tolerance": study.criteria.tolerance,
            "max_iterations": study.criteria.max_iterations,
            "rule": study.criteria.rule.value,
        },
        "pre_sweeps": study.pre_sweeps,
        "post_sweeps": study.post_sweeps,
        "snapshot_steps": list(study.snapshot_steps),
        "max_temperature_difference": study.max_temperature_difference,
        "timing_policy": study.timing_policy,
        "work_policy": study.work_policy,
        "runs": metric_records,
        "snapshots": snapshot_metadata,
        "array_archive": "heat_multigrid_snapshots.npz",
    }


def _all_solver_parameters(
    study: AllSolverComparisonStudy, method: str
) -> dict[str, Any]:
    return {
        "omega": study.sor_omega if method == "sor" else None,
        "pre_sweeps": study.pre_sweeps if method == "multigrid" else None,
        "post_sweeps": study.post_sweeps if method == "multigrid" else None,
    }


def _all_solver_metric_records(
    study: AllSolverComparisonStudy,
) -> list[dict[str, Any]]:
    problem = study.problem
    unknowns = (problem.nx - 2) * (problem.ny - 2)
    records = []
    for run in study.runs:
        result = run.result
        final_relative = (
            result.history[-1].relative_residual_l2 if result.history else None
        )
        records.append(
            {
                "method": result.method,
                "status": result.status.value,
                "nx": problem.nx,
                "ny": problem.ny,
                "unknowns": unknowns,
                "stopping_rule": study.criteria.rule.value,
                "tolerance": study.criteria.tolerance,
                "max_iterations": study.criteria.max_iterations,
                **_all_solver_parameters(study, result.method),
                "iterations": result.iterations,
                "final_absolute_max_residual": result.final_residual,
                "final_relative_residual_l2": final_relative,
                "median_elapsed_seconds": run.median_elapsed_seconds,
                "timing_repetitions": len(run.durations),
            }
        )
    return _json_safe(records)


def _all_solver_timing_records(
    study: AllSolverComparisonStudy,
) -> list[dict[str, Any]]:
    problem = study.problem
    unknowns = (problem.nx - 2) * (problem.ny - 2)
    records = [
        {
            "method": run.result.method,
            "status": run.result.status.value,
            "nx": problem.nx,
            "ny": problem.ny,
            "unknowns": unknowns,
            "repetition": repetition,
            "elapsed_seconds": duration,
        }
        for run in study.runs
        for repetition, duration in enumerate(run.durations, start=1)
    ]
    return _json_safe(records)


def _all_solver_history_records(
    study: AllSolverComparisonStudy,
) -> list[dict[str, Any]]:
    problem = study.problem
    unknowns = (problem.nx - 2) * (problem.ny - 2)
    records = [
        {
            "method": run.result.method,
            "status": run.result.status.value,
            "nx": problem.nx,
            "ny": problem.ny,
            "unknowns": unknowns,
            "stopping_rule": study.criteria.rule.value,
            "tolerance": study.criteria.tolerance,
            "max_iterations": study.criteria.max_iterations,
            "iteration": point.iteration,
            "absolute_max_residual": point.residual,
            "relative_residual_l2": point.relative_residual_l2,
            "delta": point.delta,
            "relative_delta": point.relative_delta,
        }
        for run in study.runs
        for point in run.result.history
    ]
    return _json_safe(records)


def _all_solver_summary(
    study: AllSolverComparisonStudy,
    metric_records: list[dict[str, Any]],
) -> dict[str, Any]:
    problem = study.problem
    boundaries = problem.boundaries
    return {
        "problem": {
            "lx": problem.lx,
            "ly": problem.ly,
            "nx": problem.nx,
            "ny": problem.ny,
            "hx": problem.hx,
            "hy": problem.hy,
            "unknowns": (problem.nx - 2) * (problem.ny - 2),
            "boundaries": {
                "left": _input_metadata(boundaries.left),
                "right": _input_metadata(boundaries.right),
                "bottom": _input_metadata(boundaries.bottom),
                "top": _input_metadata(boundaries.top),
            },
            "conductivity": _input_metadata(problem.conductivity),
        },
        "stopping_criteria": {
            "tolerance": study.criteria.tolerance,
            "max_iterations": study.criteria.max_iterations,
            "rule": study.criteria.rule.value,
        },
        "parameters": {
            "sor_omega": study.sor_omega,
            "multigrid_pre_sweeps": study.pre_sweeps,
            "multigrid_post_sweeps": study.post_sweeps,
            "repetitions": study.repetitions,
        },
        "timing_policy": study.timing_policy,
        "runs": metric_records,
        "pairwise_differences": [
            {
                "first": difference.first,
                "second": difference.second,
                "max_difference": difference.max_difference,
            }
            for difference in study.pairwise_differences
        ],
        "array_archive": "heat_all_solver_fields.npz",
    }


def _input_metadata(value: Any) -> Any:
    if not callable(value):
        return value
    module = getattr(value, "__module__", "")
    name = getattr(value, "__qualname__", type(value).__qualname__)
    return {"callable": f"{module}.{name}".lstrip(".")}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def _write_csv(path: Path, fields: tuple[str, ...], rows: Any) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
