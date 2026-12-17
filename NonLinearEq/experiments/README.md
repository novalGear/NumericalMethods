`run_experiments(output_dir, *, grid_size=41)` writes CSVs to `tables/` and
PNG/PDF pairs to `figures/`. The analytic root count and localization arguments
are in [`report/problems.tex`](../report/problems.tex); the plots use those
brackets and boxes rather than inferring them from sampled curves.

- **Convergence and tolerance:** errors use the infinity norm against the
  independently recomputed mpmath roots. The original-coordinate outgoing
  step is blank on the last row. First-hit tolerance indices are read from
  the trajectories, including step 0 for point starts and step 1 for the
  first bisection midpoint. Internal stopping settings and terminal status
  are recorded separately.
- **Order:** `convergence_order.csv` retains the samples and their filter
  decisions. Bisection uses the radius, not the midpoint error. System
  fixed-point summaries use stride 2 to compare the same phase of the
  alternating coordinate updates; the stride-1 samples are also exported.
  The plot marks a single accepted sample at its observed order with `n=1`,
  without a median or range bar. With zero accepted samples it shows `n=0`
  without a marker. A median and sample range require at least two samples.
- **Bracket widths:** the dashed staircase is the theoretical midpoint budget
  for sign-changing brackets without an early zero, using the same tolerance
  and indexing as `bisection_intervals.csv`. Bracket rejections and exact
  zeros of the float residual are plotted with distinct symbols.
- **Basins:** every fixed-point branch gets its own series; no contraction
  bound is assumed over the full grid. Root assignment requires both solver
  success and distance at most `1e-6` to a known root in the problem domain.
  The failure color groups outcomes visually; the CSV retains stop reasons.
- **Benchmark:** the full convergence trace supplies the first step at which
  the independently measured error is at most `1e-12`. This offline step
  becomes `max_iter` for a fresh warm-up and 31 timed solves from the same
  start or bracket. The warm-up verifies the capped step and its error and
  supplies the final diagnostics and counters. A solver status of `max_iter`
  is expected when the replay stops at the cap; `reached_goal` records the
  independent success check. Timings include solver history and bookkeeping.
  Cap calibration, reference comparisons, lifted residual checks, plotting,
  and file output are outside the timed interval.
- **Benchmark counters:** generic counts include initial residuals, bisection
  endpoint tests, stopping checks that evaluate a callback, and attempted
  operations. `effective_original_residual_evaluations` counts direct calls to
  the original residual plus one `_p1` call per P1 fixed-point map evaluation.
  For reduced system bisection it is zero; those scalar residual calls are
  still in `function_evaluations`. Post-solve diagnostics are not counted.
