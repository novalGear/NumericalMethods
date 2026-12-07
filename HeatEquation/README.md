# Two-Dimensional Steady Heat Equation

This package solves the steady heat equation on a uniform rectangular grid
with independent Dirichlet data on all four sides. Jacobi, Gauss-Seidel, SOR,
matrix-free Conjugate Gradient (CG), matrix-free Jacobi-preconditioned CG
(PCG), and matrix-free BiCGSTAB are implemented directly; no library PDE
solver is used.

## Run

```bash
python -m pip install -r HeatEquation/requirements.txt
python -m HeatEquation.main
```

Use `python -m HeatEquation.main --help` for domain, grid, boundary,
stopping, SOR, and output options. Defaults use an `11 x 9` ordinary grid,
ten SOR values, three ordinary nested-grid levels, a five-level smooth exact
verification, and a four-grid solver-scaling study.

The separate heterogeneous-material experiment is opt-in. This command runs
the legacy workflow unchanged and additionally creates all CG-vs-PCG artifacts:

```bash
./.venv/bin/python -m HeatEquation.main --cg-pcg-experiment \
  --cg-pcg-grid 17x9 --cg-pcg-gamma 1 --cg-pcg-gamma 10 \
  --cg-pcg-gamma 100 --cg-pcg-gamma 1000
```

Both `--cg-pcg-grid NXxNY` and `--cg-pcg-gamma VALUE` are repeatable. Without
the opt-in flag, the legacy interfaces and output files remain available.

## Неоднородная теплопроводность

The physical model is
`-div(k(x,y) grad T) = 0`, with positive thermal conductivity `k`. The heat
flux is `q = -k grad T`: the same temperature gradient therefore produces a
different flux in different materials, while normal flux is conserved across
a material interface. This is not generally the equation `-k Delta T = 0`;
expanding the divergence in a smooth material also gives a
`-grad(k) dot grad(T)` term, and at a discontinuous interface the divergence
form supplies the correct flux matching condition.

`HeatProblem` accepts either a positive scalar conductivity or a callable
`conductivity(x, y)`. The callable is sampled once at every grid node during
problem construction. Sampled values must be positive and finite.

## Дискретизация

The matrix-free conservative five-point stencil evaluates face fluxes. A face
between nodal conductivities `k_P` and `k_Q` uses the harmonic mean
`2 k_P k_Q / (k_P + k_Q)`, implemented in an overflow-resistant form. This is
the series resistance of the two half-cells and gives one shared face weight
to both neighboring equations. Dirichlet boundary neighbors retain their
diagonal contribution and contribute to the right-hand side.

Positive face weights make the interior matrix symmetric positive definite:
off-diagonal entries across a shared face agree, and the associated energy is
a positive weighted sum of squared temperature differences. The public
operator remains matrix-free in all solvers.

## PCG

`solve_pcg` uses the Jacobi preconditioner `M = diag(A)` assembled from local
face conductances. Applying `M^-1` is elementwise division, not a dense inverse.
PCG is CG on the symmetric SPD system `M^-1/2 A M^-1/2`. Stopping and plots use
the true unpreconditioned residual `b - A T`, specifically
`||r_k||_2 / ||r_0||_2`, so CG and PCG have the same scientific criterion.

## Эксперимент CG vs PCG

`run_cg_pcg_study` uses a fixed `2 x 1` rectangle, a nominal vertical interface
at `x=1`, conductivity `1` at nodes with `x < 1` and `gamma` at nodes with
`x >= 1`, and fixed wall temperatures. Because conductivity is node-sampled,
the discrete transition face is the midpoint between the last left-material
node and the first right-material node. Its distance from nominal `x=1` is at
most `hx/2`; both coordinates are recorded per grid rather than claiming that
the discrete face is exactly at `x=1` on every grid. For `gamma=1` the material
is homogeneous, but the same geometry metadata is retained.

Defaults are `gamma = 1, 10, 100, 1000`. Each `(grid, gamma)` case constructs
one problem and one shared initial field. Conductivity sampling, problem
construction, initial-field creation, and optional spectral diagnostics are
outside timing; each timed solver call includes its own `DiscreteHeatSystem`
assembly. Solvers copy the common initial array.

For at most 225 interior unknowns, the study constructs a dense matrix only by
calling the public matrix-free system, verifies symmetry and positive
definiteness, and estimates `kappa(A)` and
`kappa(D^-1/2 A D^-1/2)` with `numpy.linalg.eigvalsh`. The inverse diagonal is
obtained through the system's preconditioner behavior. Larger cases store
`None` for both estimates. A small system can also have a spectrum that is
numerically unresolved at extreme contrast: if `eigvalsh` fails or finite
precision cannot establish positive eigenvalues, both optional estimates are
stored as `None` and the CG/PCG runs still proceed.

Dedicated CSV files retain statuses, iteration counts, runtimes, final true
residual metrics, and complete true-residual histories. Dedicated NPZ and PNG
files contain material and temperature fields, histories, scaling plots, and
temperature differences. Failed runs remain explicitly marked and are not
treated as converged measurements. The observed iteration counts, condition
estimates, and runtimes must be interpreted together: diagonal scaling need
not help every material arrangement, and fewer iterations do not imply a
proportional runtime reduction because PCG performs additional work.

An illustrative `17 x 9` run with relative-L2 tolerance `1e-8` produced:

| gamma | CG iterations | PCG iterations | kappa(A) | kappa(preconditioned) | CG time, s | PCG time, s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 37 | 37 | 40.96 | 40.96 | 0.0070 | 0.0065 |
| 10 | 73 | 36 | 246.80 | 38.36 | 0.0104 | 0.0057 |
| 100 | 123 | 36 | 2380.93 | 37.34 | 0.0201 | 0.0067 |
| 1000 | 158 | 36 | 23729.26 | 37.23 | 0.0228 | 0.0065 |

These timings are single-run measurements and are non-universal; machine load,
grid size, assembly cost, and implementation details affect them. The maximum
CG/PCG field difference ranged from `0` to `6.10223547106159e-05`. A common
residual tolerance does not impose a common solution-error bound independent of
conditioning, so the larger discrepancy at high contrast is consistent with
the increasingly ill-conditioned original system and is not assigned a
universal pass/fail threshold.

In the measured temperature maps, the high-conductivity right material tends
toward a smaller temperature gradient and a more uniform temperature. Flux
continuity across the interface shifts more of the gradient into the
low-conductivity material. This is the expected qualitative tendency for this
geometry and boundary data, not a claim that every heterogeneous arrangement
has the same profile.

## Public Model

`HeatProblem` contains physical dimensions, grid dimensions, boundary data,
and conductivity. `StoppingCriteria` independently controls tolerance, iteration
limit, and a validated `StoppingRule`. The default rule is
`absolute_max_residual`, preserving the original CLI behavior. Experiments may
instead select `relative_l2_residual`. Models are frozen and validated. Side
values may be constants or one-coordinate callables.

Fields have shape `(ny, nx)`, with rows corresponding to `y`. Rectangular
cells with `hx != hy` use the weighted five-point stencil. Each corner is the
overflow-safe average of its two adjacent side values.

The numerical solvers return immutable `SolverResult` objects with a
`SolverStatus` of `converged`, `max_iter`, `nonfinite`, or `breakdown`. They do
not measure time. `compare_methods` and `scan_sor` own timing through
experiment-level records. Method comparison rejects incomplete runs; an SOR scan retains
status-marked scalar points, excludes failed runs from best-omega selection,
and does not retain every solver history.

History starts at iteration zero. Its initial delta and relative delta are
`None`. The `relative_residual_l2` diagnostic is the true interior PDE
residual norm `||r_k||_2 / ||r_0||_2`; it starts at one, or zero for an exact
initial field. Every solver uses the selected shared stopping rule; changing
the rule does not change the diagnostics. Final fields are defensively copied
and read-only, histories contain no field snapshots, and boundary cells are
never updated.

`solve_cg`, `solve_pcg`, and `solve_bicgstab` solve the interior Dirichlet
system using the conservative diffusion operator. Their operator is matrix-free and supports
unequal grid spacing. All three report true PDE residuals and explicit numerical
breakdown or nonfinite statuses.

## Geometric Multigrid

`solve_multigrid` implements a correction-form geometric V-cycle for the
constant-conductivity problem. The public field still includes physical
Dirichlet nodes, but the hierarchy stores only interior unknowns. Consequently,
physical boundaries cannot be mutated by recursion and correction boundaries
are zero by construction.

At each noncoarsest level, one V-cycle applies configurable lexicographic
Gauss-Seidel pre-smoothing, computes the algebraic residual `r = f - A*x`,
restricts it by two-dimensional full weighting, recursively solves for a
coarse correction, prolongs that correction by bilinear interpolation, adds it,
and applies post-smoothing. The default is two pre-sweeps and two post-sweeps.
The `3 x 3` coarsest grid has one interior unknown and is solved exactly. One
reported multigrid iteration means one complete V-cycle; stopping always uses a
fresh true fine-grid residual.

The correction equation is `A_H e_H = R r_h`, followed by
`x_h <- x_h + P e_H`. Full weighting assigns coefficients `4/16` to the
coincident center, `2/16` to each axial neighbor, and `1/16` to each diagonal
neighbor. Prolongation injects coincident coarse nodes, averages two coarse
values at edge midpoints, and averages four values at cell centers.
Every coarse operator is a rediscretization of the same constant-coefficient
negative Laplacian on the coarser regular grid; this implementation does not
form a Galerkin `R A P` operator.

```text
V(level, x, f):
    if level is 3 x 3: solve its one interior unknown exactly; return
    apply pre-smoothing GS sweeps to A*x = f
    r = f - A*x
    e_H = zeros; V(coarse, e_H, full_weight(r))
    x = x + bilinear(e_H)
    apply post-smoothing GS sweeps to A*x = f
```

The first implementation deliberately accepts only equal nested dimensions
`nx = ny = 2^m + 1` and spatially constant conductivity. Rectangular physical
domains remain supported, so `lx != ly` and `hx != hy` are valid. Unequal node
counts, semi-coarsening, variable-conductivity coarse operators, and Galerkin
operators are explicit future extensions rather than silently approximated
features.

The GS-versus-multigrid experiment is opt-in:

```bash
./.venv/bin/python -m HeatEquation.main --multigrid-study \
  --mg-grid 65x65 --mg-pre-sweeps 2 --mg-post-sweeps 2 \
  --mg-repetitions 3 --tolerance 1e-8
```

Benchmark mode runs both solvers independently to the same relative-L2
tolerance and reports the median total solver time, including hierarchy setup,
over the requested repetitions. A separate fixed-step diagnostic executes 80
GS sweeps and 80 V-cycles and retains true residual fields only at steps
`5, 10, 20, 40, 80`; it does not duplicate an early converged field under later
labels.

Residual heatmaps always share one zero-centered scale across both methods and
all checkpoints. A linear scale is used unless the nonzero residual dynamic
range exceeds `1e4`; then all panels use one symmetric-log normalization with
`linthresh = max(smallest_nonzero, largest_absolute * 1e-12)`.

Work-normalized curves use estimated fine-grid equivalents (FGE). One work unit
is charged per interior GS update, residual stencil evaluation, restriction
output, prolongation/correction output, or scalar coarse solve. Cumulative work
is divided by the number of fine-grid interior unknowns. Setup is included in
wall-clock timing but not in stencil work, and one V-cycle is never presented as
equivalent to one GS sweep.

The study writes `heat_multigrid_metrics.csv`,
`heat_multigrid_histories.csv`, `heat_multigrid_timings.csv`, and
`heat_multigrid_snapshots.npz`. Figures contain shared-scale signed residual
snapshots, convergence against algorithmic iteration/time/FGE, and same-scale
temperature fields with their difference.

An observed single-run `65 x 65` study (`N=3969`, relative-L2 tolerance
`1e-8`, two pre/post sweeps) produced:

| method | status | sweeps/cycles | time, s | FGE work | final relative L2 residual |
|---|---|---:|---:|---:|---:|
| Gauss-Seidel | converged | 4843 sweeps | 56.158 | 9687.0 | 9.989e-9 |
| Multigrid | converged | 12 V-cycles | 0.904 | 111.334 | 2.420e-9 |

The maximum temperature difference was `2.802e-5`. These measurements are
machine- and load-dependent and are not promised speedups. They show that this
case reached the same residual target and a numerically consistent discrete
temperature field with substantially less measured work; repeated median runs
remain the primary experiment output.

## All-Solver Comparison

The all-solver benchmark is opt-in because repeated pure-Python stationary
solves on its fixed `65 x 65` grid may take minutes:

```bash
./.venv/bin/python -m HeatEquation.main --all-solvers-comparison \
  --all-solvers-repetitions 3 --tolerance 1e-8 --omega 1.7 \
  --mg-pre-sweeps 2 --mg-post-sweeps 2
```

It compares seven methods: Jacobi, Gauss-Seidel, SOR, CG,
Jacobi-preconditioned CG (PCG), BiCGSTAB, and geometric multigrid. The study
uses a constant-conductivity `65 x 65` problem with the CLI geometry and wall
temperatures. Programmatic callers of `run_all_solver_comparison` may supply a
different supported nested grid; `65 x 65` is the reproducible CLI profile.
Every method receives a copy of one common initial field and the
same relative-L2 residual tolerance and iteration limit. SOR uses `--omega`;
multigrid uses the requested pre- and post-smoothing sweep counts.

Timing runs use a rotating-start round-robin and report the median of the
requested independent solves. The CLI executes this benchmark before unrelated
legacy studies to avoid workload-dependent warm-up. Each timing includes solver
setup, including multigrid hierarchy setup,
but excludes plotting and serialization. Iteration counts are not equivalent
work units: they mean stationary sweeps for Jacobi, Gauss-Seidel, and SOR,
Krylov iterations for CG, PCG, and BiCGSTAB, and complete V-cycles for
multigrid. The terminal table retains every solver status; field differences
are reported only for pairs in which both methods converged.

Starting positions are spread across the seven-method order to reduce drift
bias. The default three repetitions cannot eliminate positional bias entirely;
use a repetition count divisible by seven when complete position balancing is
more important than benchmark duration.

The opt-in run adds `heat_all_solver_metrics.csv`,
`heat_all_solver_histories.csv`, `heat_all_solver_timings.csv`, and
`heat_all_solver_fields.npz`, which contains the common initial and final
temperature fields. It also writes `heat_all_solver_residual_histories.png` and
`heat_all_solver_runtime_iterations.png`; metadata is included in
`heat_summary.json`.

Multigrid-preconditioned CG is not yet implemented. The current V-cycle uses
forward lexicographic Gauss-Seidel smoothing and is therefore nonsymmetric;
using it directly as a PCG preconditioner would violate PCG's assumptions. A
valid implementation requires an adjoint smoother pair, typically forward GS
before coarse correction and backward GS afterward, compatible transfer
operators, an SPD coarse solve, and verification that the complete
preconditioner is symmetric positive definite (SPD).

## Convergence Studies

`run_grid_convergence` studies the user problem on nested sizes
`2 * (N - 1) + 1`, restricts fine solutions to shared physical nodes, and
reports `E(h)` with independently derived observed order.

Different constant values on adjacent walls are discontinuous at corners, so
their maximum-norm ordinary-grid differences need not display second-order
decay on practical grids. That ordinary result is reported as-is rather than
mislabelled as a verification result.

`run_smooth_harmonic_verification` is deliberately separate. It uses the
non-polynomial harmonic function `exp(x) cos(y)` and reports both nested-grid
differences and true exact error, avoiding polynomial exactness and corner
discontinuities. Its default grids are `5`, `9`, `17`, `33`, and `65` nodes
per side, solved by matrix-free CG with a strict absolute residual tolerance.

`run_solver_scaling` times Jacobi, Gauss-Seidel, SOR, CG, and BiCGSTAB from
equivalent initial fields on `5 x 5`, `9 x 9`, `17 x 17`, and `33 x 33` smooth
harmonic grids. All runs share the default relative-L2 tolerance `1e-8`; SOR
uses the fixed documented default `omega=1.7`. The reported size is the number
of interior unknowns `N=(nx-2)(ny-2)`. The criterion is included in scaling CSV
and JSON output together with both the relative L2 residual used for stopping
and the final absolute maximum residual used by the original assignment.

## Outputs

The CLI writes method/history/SOR tables, scaling and convergence CSV files, a
JSON summary, and an NPZ field archive. PNG figures include individual and
combined relative-L2 residual histories, combined absolute and relative
update histories, SOR heatmap/contours/sections, the status-aware SOR scan,
solver iterations/runtime versus interior unknowns, ordinary grid error/order,
smooth exact error/order with second-order references, and consistently scaled
field and contour images for every ordinary nested-grid level under
`results/grid_fields/ordinary/`.

## Layout

- `model.py`: immutable input, stopping, status, and result models
- `discrete_problem.py`: boundaries, matrix-free operator, and residual evaluation
- `solvers.py`: stationary, multigrid, CG, PCG, and BiCGSTAB solver lifecycles
- `multigrid.py`: hierarchy, transfer operators, V-cycle, and work accounting
- `experiments.py`: timing, legacy comparisons, solver scaling, and opt-in studies
- `convergence.py`: ordinary nested-grid study and smooth verification
- `serialization.py`, `plotting.py`: legacy and opt-in study result consumers
- `main.py`: CLI composition root

Run tests with `python -m unittest tests.test_heat_equation`.
