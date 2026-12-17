# Two-Dimensional Steady Heat Equation

This experiment solves steady heat conduction on a rectangle with prescribed wall temperatures. It uses a conservative, matrix-free five-point stencil and compares stationary sweeps, Krylov methods, and geometric multigrid. A smooth exact solution verifies spatial accuracy separately from the solver benchmarks.

## Model and discretization

On $[0,L_x]\times[0,L_y]$, solve $-\nabla\cdot(k\nabla T)=0$ with Dirichlet data $T=g$. The ordinary case uses $L_x=2$, $L_y=1$, $k=1$, and left/right/bottom/top temperatures $0/100/20/60$. Lengths and temperatures are in model units (no physical unit system is specified). On an $n_x\times n_y$ nodal grid, $h_x=L_x/(n_x-1)$, $h_y=L_y/(n_y-1)$ and $N=(n_x-2)(n_y-2)$ is the number of interior unknowns. Arrays have shape `(ny, nx)` and rows run from bottom to top. Each corner averages its two side values for display; corners are not direct neighbors of an interior node.

Heat flux is $\mathbf q=-k\nabla T$. Balancing the four face fluxes and approximating normal gradients by two-node differences gives, at an interior node $P$,

$$
\sum_{Q\in\{W,E,S,N\}} w_{PQ}(T_P-T_Q)=0,\qquad
w_{PQ}=\frac{k_{PQ}}{h_d^2},\quad d=x\text{ for }W,E,\quad d=y\text{ for }S,N.
$$

For constant $k$, this is $k(2T_P-T_W-T_E)/h_x^2+k(2T_P-T_S-T_N)/h_y^2$. For variable $k$, the two half-distances across a face contribute resistances in series, giving $k_{PQ}=[(1/k_P+1/k_Q)/2]^{-1}$. A shared face weight gives equal and opposite fluxes to adjacent nodes. In smooth material, expanding the divergence adds $-\nabla k\cdot\nabla T$ to $-k\Delta T$; at a jump the divergence form enforces normal flux continuity instead.

In $Au=b$, all four weights contribute to $A_{PP}$; interior neighbors give entries $-w_{PQ}$ and fixed neighbors add $w_{PQ}g_Q$ to $b_P$. For a vector $v$ extended by zero to the boundary,

$$
v^TAv=\sum_{\{P,Q\}\text{ interior edge}}w_{PQ}(v_P-v_Q)^2
      +\sum_{P\text{ interior},\ Q\text{ boundary neighbor}}w_{PQ}v_P^2.
$$

The first sum counts each edge once. Shared weights give symmetry, and zero energy forces every connected interior value to equal its boundary value of zero. Thus $A$ is symmetric positive definite (SPD) for positive face weights.

[`model.py`](model.py) validates inputs and samples positive scalar or callable conductivity. [`discrete_problem.py`](discrete_problem.py) owns boundary assembly, stencil application, and residual evaluation. [`solvers.py`](solvers.py) evolves a private field and returns a read-only result and scalar history. [`experiments.py`](experiments.py) and [`convergence.py`](convergence.py) choose inputs and collect measurements; [`serialization.py`](serialization.py) and [`plotting.py`](plotting.py) consume those results via the [`main.py`](main.py) CLI.

## Iterations and error measures

- **Jacobi, Gauss–Seidel (GS), successive over-relaxation (SOR):** the local equilibrium is $u_i^*=(b_i-\sum_{j\ne i}A_{ij}u_j)/A_{ii}$. Jacobi takes all values from the previous sweep and replaces $u_i$ by $u_i^*$. GS uses the latest values in row-major order; SOR uses the same ordering and sets $u_i\leftarrow u_i+\omega(u_i^*-u_i)$. Here Jacobi's error matrix has nonnegative entries, row sums at most one, and a path from every row to a row with boundary leakage, so its spectral radius is below one. SPD suffices for GS and for SOR with $0<\omega<2$.
- **Conjugate gradient (CG) and Jacobi-preconditioned CG (PCG):** given a fixed SPD preconditioner $M$, start with $p_0=z_0$, where $z_j=M^{-1}r_j$. Use $\rho_j=r_j^Tz_j$, $\alpha_j=\rho_j/(p_j^TAp_j)$, $u_{j+1}=u_j+\alpha_jp_j$, $r_{j+1}=r_j-\alpha_jAp_j$, and $p_{j+1}=z_{j+1}+(\rho_{j+1}/\rho_j)p_j$. CG takes $M=I$; PCG takes $M=D=\operatorname{diag}(A)$ and divides elementwise. In exact arithmetic the energy-norm error is bounded by $2[(\sqrt\kappa-1)/(\sqrt\kappa+1)]^j$ times its initial value, with $\kappa=\kappa_2(M^{-1/2}AM^{-1/2})$. This is an upper bound, not an iteration prediction.
- **BiCGSTAB (biconjugate gradient stabilized):** with fixed shadow vector $\hat r=r_0$, start with $p=r_0$. For later steps set $p\leftarrow r+(\rho/\rho_{\rm old})(\alpha_{\rm old}/\eta_{\rm old})(p-\eta_{\rm old}v)$, where $\rho=\hat r^Tr$. Set $v=Ap$, $\alpha=\rho/(\hat r^Tv)$, and $s=r-\alpha v$. If the intermediate iterate $u+\alpha p$ has not passed the stop test, use $t=As$, $\eta=t^Ts/(t^Tt)$, $u\leftarrow u+\alpha p+\eta s$ and $r\leftarrow s-\eta t$. It can handle nonsymmetric systems, but small denominators can cause breakdown. A full step uses two operator products before counting the true-residual checks.

The stop tests use the **true** interior residual $r_j=b-Au_j$, recomputed from the field even when a Krylov recurrence maintains its own residual. The legacy absolute test is $\|r_j\|_\infty\le\mathrm{tol}$; the relative test is $\|r_j\|_2/\|r_0\|_2\le\mathrm{tol}$, with zero ratio for an exact initial field. Histories include step zero. Update size $\|u_j-u_{j-1}\|_\infty$ and its ratio to the current field max norm (floored at machine epsilon) are diagnostics. `max_iter` means the step limit was reached; `nonfinite` and `breakdown` are separate failure statuses.

For the exact discrete solution $u_h$, $u_h-u_j=A^{-1}r_j$; for example $\|u_h-u_j\|_2\le\|r_j\|_2/\lambda_{\min}(A)$. This algebraic error is distinct from $u_h-T|_h$, the discretization error. A small relative residual does not fix a common temperature-error tolerance across grids or contrasts.

## Ordinary problem: field, solvers, and SOR scan

The [base comparison](results/heat_methods.csv) uses $11\times9$ nodes ($h_x=0.2$, $h_y=0.125$), fixed walls, and an interior constant equal to the arithmetic mean of the distinct boundary nodes, counting each averaged corner once ($44.444\ldots$). Every study below uses this same initialization **rule** with its own boundary samples. All five runs converged with the absolute max residual test at $10^{-8}$ (limit 100,000), and their largest pairwise field difference was $1.48\times10^{-9}$ temperature units.

| Method | Sweeps or Krylov steps | Final $\lVert r\rVert_\infty$ (model units) | Wall time (s) |
|---|---:|---:|---:|
| Jacobi | 314 | 9.791e-9 | 0.0204 |
| GS | 162 | 9.092e-9 | 0.0373 |
| SOR ($\omega=1.7$) | 78 | 9.530e-9 | 0.0184 |
| CG | 37 | 2.424e-9 | 0.0048 |
| BiCGSTAB | 26 | 8.931e-9 | 0.0062 |

![SOR temperature on the 11 by 9 grid, with the hottest wall at the right](results/heat_field.png)

The [isotherms](results/heat_contours.png) and [sections](results/heat_sections.png) show the same SOR field, including the corner averages on the outer sections. The [residual histories](results/heat_residual_all.png) show the relative $L_2$ diagnostic even though the stop test here is absolute. Jacobi's array-wide NumPy updates cost less per sweep than GS's sequential Python updates on this machine. BiCGSTAB takes fewer steps than CG but has more operator and diagnostic work per full step.

![SOR scan: the lowest measured sweep count occurs at omega 1.5](results/heat_sor_scan.png)

The [scan](results/heat_sor_scan.csv) restarts from the same field for each $\omega=1.0,1.1,\ldots,1.9$, with the same absolute stop test and limit. All points converged; $1.5$ took 43 sweeps versus 78 at $1.7$. This is a minimum on the sampled set for this problem, not an optimum over $(0,2)$.

## Spatial accuracy: nested grids and a smooth reference

For $h=\max(h_x,h_y)$ the [ordinary study](results/heat_grid_convergence.csv) halves both spacings, independently solving by SOR ($\omega=1.7$, absolute tolerance $10^{-9}$, limit 200,000). It compares $E(h)=\|u_h^{\rm computed}-u_{h/2}^{\rm computed}|_h\|_\infty$, using coincident nodes (`[::2, ::2]`); no exact reference is assumed. The CSV lists `ny,nx` in array order; this report uses $n_x\times n_y$.

| Grid | $h$ (length units) | $E(h)$ (temperature units) | $\log_2(E(h)/E(h/2))$ |
|---|---:|---:|---:|
| 11 × 9 | 0.20 | 0.980316 | −0.02246 |
| 21 × 17 | 0.10 | 0.995701 | — |
| 41 × 33 | 0.05 | — | — |

The [two grid differences](results/heat_grid_convergence.png) yield a [single order estimate](results/heat_grid_order.png), which does not establish a trend. Adjacent walls prescribe different values at each corner; averaging an individual corner node does not remove the incompatible one-sided limits. The max-norm difference can remain large near corners as the grid is refined.

In the [smooth verification](results/heat_smooth_verification.csv), $T=e^x\cos y$ is harmonic on the unit square with $k=1$. The walls are exact traces of $T$, and CG uses an absolute max residual of at most $3\times10^{-10}$ (limit 100,000). Taylor expansion for a smooth field gives directional truncation terms $-k h_x^2T_{xxxx}/12$ and $-k h_y^2T_{yyyy}/12$ in the full stencil, with fourth-order remainders for bounded sixth derivatives. With exact boundary traces, discrete max-norm stability gives second-order global discretization error: the nonnegative barrier $x(1-x)/2$ satisfies $-\Delta_h[x(1-x)/2]=1$ exactly and bounds the zero-boundary error by the discrete maximum principle. The same bound puts algebraic error below $3.75\times10^{-11}$ here in exact arithmetic using the residual target. The table measures max error over nodes against the analytic field, including remaining solve error.

| Grid | $h$ (length units) | Exact max error (temperature units) | $\log_2(e(h)/e(h/2))$ |
|---|---:|---:|---:|
| 5 × 5 | 1/4 | 1.060e-3 | 1.939 |
| 9 × 9 | 1/8 | 2.764e-4 | 1.966 |
| 17 × 17 | 1/16 | 7.071e-5 | 1.994 |
| 33 × 33 | 1/32 | 1.775e-5 | 1.998 |
| 65 × 65 | 1/64 | 4.442e-6 | — |

![Smooth exact error vs spacing with a second-order reference slope](results/heat_smooth_exact_error.png)

The [order plot](results/heat_smooth_exact_order.png) shows the estimates approaching two. The slope reference in the error plot describes a rate, not an error bound.

## Solver scaling on smooth grids

The [scaling series](results/heat_solver_scaling.csv) uses the same smooth domain, boundary traces, and initialization, on $5^2,9^2,17^2,33^2$ nodes with relative $L_2$ tolerance $10^{-8}$, limit 100,000, and fixed SOR $\omega=1.7$. All runs converged. The largest grid ($N=961$) took 2,027 Jacobi, 1,200 GS, and 228 SOR sweeps versus 94 CG and 80 BiCGSTAB steps. The respective single-run times were 0.154, 3.369, 0.681, 0.0126, and 0.0236 s.

![Measured sweep or Krylov step counts vs number of interior unknowns](results/heat_iterations_vs_unknowns.png)
![Measured solver times in seconds vs number of interior unknowns](results/heat_runtime_vs_unknowns.png)

For the standard constant-coefficient 2D grid at fixed aspect ratio, $h\asymp N^{-1/2}$. The usual work model for fixed error reduction gives $O(N)$ sweeps for Jacobi, GS and fixed-$\omega$ SOR, $O(\sqrt N)$ for grid-optimally tuned SOR and as an upper bound for CG (since $\kappa_2(A)=O(N)$), and $O(1)$ multigrid cycles if convergence is grid-independent. A sweep, Krylov step, or geometrically coarsened V-cycle uses $O(N)$ stencil/vector work, with different constants. These are conditional estimates, not fits to these four grids or guarantees for other materials or residual tolerances. Wall times include stencil setup, solver initialization and diagnostics, and reflect vectorization and interpreter overhead as well as iteration counts.

## Two materials: CG versus PCG

The [contrast study](results/heat_cg_pcg_metrics.csv) uses the ordinary domain and walls on $17\times9$ nodes ($N=105$, $h_x=h_y=0.125$), with $k=1$ at $x<1$ and $k=\gamma$ at $x\ge1$. The transition is represented by the face halfway between the bracketing nodes, at $x=0.9375$ here. Because the nominal interface is between those nodes or coincides with the right one, the displacement is at most $h_x/2$ for this construction. For $\gamma=1$ there is no material jump. CG and PCG start from the same field, with relative $L_2$ tolerance $10^{-8}$ and limit 100,000. Each time is one solver call including stencil assembly, excluding sampling, common initial-field construction, and spectral diagnostics. For $N\le225$ the study can build a dense diagnostic matrix by applying the stencil to basis vectors and estimate both spectral condition numbers; larger or spectrally unresolved cases omit them.

| $\gamma$ | $\kappa_2(A)$ | $\kappa_2(D^{-1/2}AD^{-1/2})$ | Steps CG / PCG | Time CG / PCG (ms) | $\lVert T_{\rm CG}-T_{\rm PCG}\rVert_\infty$ (temperature units) |
|---:|---:|---:|---:|---:|---:|
| 1 | 40.96 | 40.96 | 37 / 37 | 4.36 / 4.37 | 0 |
| 10 | 246.80 | 40.15 | 73 / 36 | 8.06 / 4.14 | 1.418e-6 |
| 100 | 2380.93 | 39.66 | 123 / 36 | 13.29 / 4.36 | 5.556e-6 |
| 1000 | 23729.26 | 39.60 | 158 / 36 | 16.62 / 4.16 | 6.102e-5 |

![True CG and PCG residual histories for four conductivity contrasts](results/heat_cg_pcg_residuals_nx17_ny9.png)
![Temperatures and materials at contrasts 1 and 1000, and their signed temperature difference](results/heat_cg_pcg_maps_nx17_ny9.png)

All runs reached the shared residual target. At constant $k$, $D$ is a scalar multiple of the identity, so preconditioning does not change $\kappa_2$. At higher contrast the diagonal scaling reduces both the [measured step count](results/heat_cg_pcg_iterations.png) and the [time](results/heat_cg_pcg_runtime.png) in this geometry; it need not do so for other coefficient fields. The signed map compares two **material cases**. The strongest temperature change from the material contrast is near the interface; the imposed top and bottom temperatures still force variation in both materials. Continuity constrains the flux, so a larger conductivity requires a smaller normal gradient for the same normal flux.

## Geometric multigrid and the seven-solver benchmark

[`multigrid.py`](multigrid.py) implements a correction V-cycle. Forward GS pre-sweeps damp oscillatory error. With $r_h=b_h-A_hu_h$, the coarse correction solves $A_He_H=Rr_h$ with homogeneous Dirichlet data, so adding $Pe_H$ leaves the physical walls unchanged. Full weighting uses coefficients $4/16$ at the center, $2/16$ at each axial neighbor and $1/16$ at each diagonal neighbor. Bilinear prolongation injects coincident nodes and averages neighbors at intervening nodes. Forward GS post-sweeps damp error introduced by interpolation. The $3\times3$ base grid solves its one interior equation exactly. Coarse stencils are rediscretized, not formed as Galerkin products $RA_hP$.

This hierarchy requires constant conductivity and equal node counts $n_x=n_y=2^m+1$; the physical rectangle can still have $h_x\ne h_y$. The dedicated MG CLI experiment also requires more than 1,000 interior nodes, and the all-solver CLI benchmark fixes the grid at $65\times65$. Forward GS on both sides does not guarantee a symmetric positive definite V-cycle, so this cycle must not be used directly as a PCG preconditioner.

The two full profiles use the ordinary walls, $65\times65$ nodes ($N=3969$), $k=1$, shared starts (interior $45$), two pre- and two post-sweeps, relative $L_2$ tolerance $10^{-8}$, limit 100,000, and three independent timings per method. Times are medians, include solver/hierarchy setup, and exclude writing and plotting. Each all-solver repetition rotates its starting position in the solver order; three repeats do not fully balance all seven positions. The dedicated GS/MG study takes time histories from the first observed solve and runs a separate fixed-step diagnostic through step 80, sampling at 5, 10, 20, 40, and 80 even after the benchmark tolerance would have been met.

### Gauss–Seidel versus multigrid

One fine-grid equivalent (FGE) is $N$ work units. The estimator charges one unit per interior GS update, stencil residual evaluation, restriction output, prolongation/correction output, or scalar coarse solve. It includes the initial residual and one fine-grid stop check per step. Setup is timed but not counted as stencil work. One V-cycle on this hierarchy costs about 9.19 FGE, while one GS sweep plus its residual check costs 2 FGE.

| Method | Status | Steps | Final relative $L_2$ residual | Total FGE | Median wall time (s) |
|---|---|---:|---:|---:|---:|
| GS | converged | 4,843 sweeps | 9.989e-9 | 9,687.00 | 54.512 |
| Multigrid | converged | 12 V-cycles | 2.420e-9 | 111.33 | 0.808 |

![GS and multigrid true residuals by estimated work, elapsed time, and method-specific step count](results/heat_multigrid_convergence.png)
![Signed residual snapshots of GS and multigrid at steps 5 through 80 on a common symmetric-log scale](results/heat_multigrid_residual_snapshots.png)
![Final GS and multigrid temperature fields on one scale; signed multigrid-minus-GS difference on a separate scale](results/heat_multigrid_temperatures.png)

The GS residual persists on large spatial scales well beyond the early sweeps. Multigrid reaches the target with roughly $87\times$ less estimated work and $67\times$ less median time than this GS implementation, with a max field difference of $2.802\times10^{-5}$ temperature units. The near-neutral residual panels at late V-cycles denote very small residuals on the shared signed scale. See the [metrics](results/heat_multigrid_metrics.csv) and [timing repetitions](results/heat_multigrid_timings.csv).

### Seven solvers at the same relative residual target

The [metrics](results/heat_all_solver_metrics.csv) and [timing repetitions](results/heat_all_solver_timings.csv) use the all-solver profile, including SOR at $\omega=1.7$. Sweeps, Krylov steps, and V-cycles represent different amounts of work. The open marker at step zero preserves the common initial residual, and the dotted PCG trace can overlap CG on the constant-conductivity problem. Runtime markers encode the recorded status; only converged runs reached the target.

| Method | Status | Steps | Final relative $L_2$ residual | Median wall time (s) |
|---|---|---:|---:|---:|
| Jacobi | converged | 10,007 sweeps | 9.995e-9 | 1.100 |
| GS | converged | 4,843 sweeps | 9.989e-9 | 54.134 |
| SOR | converged | 862 sweeps | 9.898e-9 | 9.566 |
| CG | converged | 232 Krylov steps | 8.639e-9 | 0.0431 |
| PCG | converged | 232 Krylov steps | 8.639e-9 | 0.0461 |
| BiCGSTAB | converged | 173 Krylov steps | 9.513e-9 | 0.0718 |
| Multigrid | converged | 12 V-cycles | 2.420e-9 | 0.806 |

![All seven true relative residual histories, with step zero visible and later steps spread logarithmically](results/heat_all_solver_residual_histories.png)
![Median wall time and method-specific step count, with convergence status](results/heat_all_solver_runtime_iterations.png)

The largest pairwise field difference was $5.467\times10^{-5}$ temperature units. CG was the fastest here: its vectorized stencil beat the current Python-loop multigrid smoother in elapsed time, despite multigrid's lower step count. The results show the benefit of multigrid over GS on this grid, not a measured multigrid scaling rate or a general solver ranking.

## Reproduce from the repository root

Use the repository's `.venv` and [requirements](requirements.txt). The published runs used Linux x86-64 on an AMD Ryzen 5 7520U, Python 3.12.3, NumPy 2.5.4 and Matplotlib 3.11.2. Timings are local measurements and will vary. The default CLI uses $\omega=1.5$ and absolute tolerance $10^{-6}$ for the base profile; the commands below override both. The ordinary refinement, smooth verification, scaling, and contrast studies have their own criteria as listed above. Each opt-in CLI call also runs the base workflow; separate destinations protect the corresponding outputs.

```bash
python3.12 -m venv .venv  # Skip if the environment already exists.
.venv/bin/python -m pip install -r HeatEquation/requirements.txt
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=(--nx 11 --ny 9 --lx 2 --ly 1 --left 0 --right 100 --bottom 20 --top 60
      --omega 1.7 --tolerance 1e-8 --max-iterations 100000)

mkdir -p /tmp/opencode
.venv/bin/python -m HeatEquation.main "${base[@]}" \
  --output-dir /tmp/opencode/heat-canonical-base
.venv/bin/python -m HeatEquation.main "${base[@]}" \
  --cg-pcg-experiment --cg-pcg-grid 17x9 \
  --cg-pcg-gamma 1 --cg-pcg-gamma 10 --cg-pcg-gamma 100 --cg-pcg-gamma 1000 \
  --output-dir /tmp/opencode/heat-canonical-cg-pcg
.venv/bin/python -m HeatEquation.main "${base[@]}" \
  --multigrid-study --mg-grid 65x65 --mg-pre-sweeps 2 --mg-post-sweeps 2 \
  --mg-repetitions 3 --output-dir /tmp/opencode/heat-canonical-mg
.venv/bin/python -m HeatEquation.main "${base[@]}" \
  --all-solvers-comparison --all-solvers-repetitions 3 --mg-pre-sweeps 2 --mg-post-sweeps 2 \
  --output-dir /tmp/opencode/heat-canonical-all

.venv/bin/python -m unittest tests.test_heat_equation tests.test_heat_multigrid HeatEquation.test_plotting
```

[`results/`](results/) contains the compact CSV summaries and PNGs. The same commands generate full residual/update traces in CSV, the JSON run summary, field/snapshot NPZ archives, and per-grid field and contour plots under `grid_fields/ordinary/`. The large traces and reusable field arrays need not be checked in. The full MG and seven-solver commands ran serially and took about 188 s and 211 s end to end, respectively. An earlier one-repeat layout smoke run used relative tolerance $10^{-6}$; no smoke measurements enter these tables or figures.
