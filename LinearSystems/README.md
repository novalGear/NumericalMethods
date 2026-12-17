# Linear Systems

This experiment solves one dense linear system with nine direct and iterative methods. It compares solution accuracy, residual histories, and computational work, and tests how the relaxation parameter affects successive over-relaxation (SOR).

## Problem and matrix properties

For variant `l`, solve $Ax=b$ with $N=20$ and one-based indices:

$$
a_{ii}=10,\qquad a_{ij}=\frac{1}{i+j}\ (i\ne j),\qquad b_i=\frac{1}{i}.
$$

We use the Euclidean vector norm $\|\cdot\|_2$ and the induced spectral matrix norm $\|\cdot\|_2$ unless stated otherwise. [The generator and diagnostics](systems.py) use NumPy `float64`; [the model](model.py) validates and stores read-only copies of the matrix and right-hand side.

The off-diagonal entries are symmetric. With $R_i=\sum_{j\ne i}|a_{ij}|$, the largest radius is about $2.14536$, so the strict row diagonal dominance margin is $m=\min_i(10-R_i)\approx7.85464>0$. By Gershgorin's theorem, the eigenvalues, real by symmetry, are in $[m,20-m]$; hence $A$ is symmetric positive definite (SPD) and $\kappa_2(A)\le(20-m)/m\approx1.54627$. The [computed diagnostics](results/matrix_diagnostics.json) give $\lambda_{\min}\approx9.65780$, $\lambda_{\max}\approx11.30013$, and $\kappa_2(A)=\lambda_{\max}/\lambda_{\min}\approx1.17005$: the matrix is well conditioned.

## Methods

### Direct solvers

- **Gaussian elimination with partial pivoting.** In each active column $k$, swap the row with the largest $|a_{ik}|$ for $i\ge k$ into the pivot position, including the corresponding right-hand-side entries. For each row below it, subtract $a_{ik}/a_{kk}$ times the pivot row. Back substitution solves the resulting upper triangular system. A nonsingular system permits nonzero pivots in exact arithmetic; the implementation checks for unsafe divisions in finite precision.
- **Doolittle LU without pivoting.** Write $A=L_f U_f$ with $(L_f)_{ii}=1$. Compute $u_{ij}=a_{ij}-\sum_{k<i}\ell_{ik}u_{kj}$ for $j\ge i$, then $\ell_{ji}=(a_{ji}-\sum_{k<i}\ell_{jk}u_{ki})/u_{ii}$ for $j>i$. Solve $L_f y=b$, then $U_f x=y$. Nonzero leading principal minors suffice in exact arithmetic; here SPD guarantees this, and the implementation restricts this solver to SPD matrices.

Both algorithms take $O(N^3)$ work for a dense matrix, including $O(N^2)$ for triangular substitution. See [direct.py](solvers/direct.py).

### Stationary iterations

Split $A=D+L+U$, where $L$ and $U$ are the strict lower and upper parts of $A$ with their original signs. With $x^+=x_{k+1}$ and $x=x_k$, [the stationary solvers](solvers/stationary.py) implement:

| Method | Update | Iteration matrix $B$ |
| --- | --- | --- |
| Jacobi | $D x^+=b-(L+U)x$ | $-D^{-1}(L+U)$ |
| Gauss–Seidel | $(D+L)x^+=b-Ux$ | $-(D+L)^{-1}U$ |
| SOR | $(D+\omega L)x^+=\omega b+[(1-\omega)D-\omega U]x$ | $(D+\omega L)^{-1}[(1-\omega)D-\omega U]$ |

Jacobi uses only old components, Gauss–Seidel uses already updated components in each sweep, and SOR blends the old component with the Gauss–Seidel update using weight $\omega$ on the update. At $\omega=1$ the last two methods coincide. For $x^+=Bx+c$ with fixed point $x_*$, the error is multiplied by $B$ at each step. In exact arithmetic convergence to $x_*$ from every start is equivalent to $\rho(B)<1$, where $\rho$ is the spectral radius. For this variant, $\|B_{\rm J}\|_\infty=\max_i R_i/10\approx0.21454<1$ (maximum absolute row sum). Strict diagonal dominance also suffices for Gauss–Seidel. The SPD property guarantees SOR convergence for $0<\omega<2$; it does not prescribe a fast $\omega$.

### Residual directions and Krylov methods

Write $r_k=b-Ax_k$, and define the SPD energy $\phi(x)=\tfrac12x^TAx-b^Tx$. Its gap above the minimum at $x_*$ equals $\tfrac12\|x-x_*\|_A^2$, where $\|e\|_A=(e^TAe)^{1/2}$.

- **Steepest descent (SD):** move along the negative gradient $r_k$ and minimize $\phi(x_k+\alpha r_k)$, giving $\alpha=(r_k^Tr_k)/(r_k^TAr_k)$.
- **One-step minimal residual (MR):** move along the same $r_k$, but minimize $\|r_k-\alpha Ar_k\|_2$, giving $\alpha=(Ar_k)^Tr_k/\|Ar_k\|_2^2$. This minimizes over one line, not over the full Krylov space. The formula requires $Ar_k\ne0$ when $r_k\ne0$; for general matrices it can stagnate, for example if $(Ar_k)^Tr_k=0$.

Both [residual-direction methods](solvers/gradient.py) update $x_{k+1}=x_k+\alpha r_k$. For SPD $A$ in exact arithmetic, $q=(\kappa_2-1)/(\kappa_2+1)$ bounds the per-step contraction in the energy norm for SD and in the residual 2-norm for MR. For MR, the optimal step is no worse than the fixed trial step $2/(\lambda_{\min}+\lambda_{\max})$, whose residual update matrix has spectral norm $q$.

- **Conjugate gradients (CG):** for SPD $A$, start with $p_0=r_0$ and use

  $$
  \alpha_k=\frac{r_k^Tr_k}{p_k^TAp_k},\quad x_{k+1}=x_k+\alpha_k p_k,\quad r_{k+1}=r_k-\alpha_k Ap_k,\quad
  p_{k+1}=r_{k+1}+\frac{r_{k+1}^Tr_{k+1}}{r_k^Tr_k}p_k.
  $$

  In exact arithmetic the directions are $A$-conjugate ($p_i^TAp_j=0$ for $i\ne j$); CG minimizes the energy over $x_0+\operatorname{span}(r_0,Ar_0,\ldots,A^{k-1}r_0)$ after $k$ steps. The error bound is $\|x_k-x_*\|_A\le 2[(\sqrt{\kappa_2}-1)/(\sqrt{\kappa_2}+1)]^k\|x_0-x_*\|_A$. It is a bound in the energy norm, not a prediction of the plotted residual.
- **Biconjugate gradient stabilized (BiCGSTAB):** allows nonsymmetric systems and does not require SPD. Fix the shadow residual $\hat r=r_0$ and start with $p_0=r_0$. With $\rho_k=\hat r^Tr_k$, one outer step is

  $$
  v_k=Ap_k,\quad \alpha_k=\frac{\rho_k}{\hat r^T v_k},\quad
  x_{1/2}=x_k+\alpha_kp_k,\quad s_k=r_k-\alpha_k v_k.
  $$

  If the true residual at $x_{1/2}$ passes the stopping test, accept it. Otherwise use

  $$
  t_k=As_k,\quad \omega_k=\frac{t_k^Ts_k}{t_k^Tt_k},\quad
  x_{k+1}=x_{1/2}+\omega_ks_k,\quad r_{k+1}=s_k-\omega_k t_k,
  $$

  followed, if needed, by $p_{k+1}=r_{k+1}+\beta_k(p_k-\omega_k v_k)$ with $\beta_k=(\rho_{k+1}/\rho_k)(\alpha_k/\omega_k)$. The stabilization minimizes $\|s_k-\omega t_k\|_2$ over a scalar $\omega$ unrelated to the SOR parameter. A zero or numerically unsafe scalar (such as $\hat r^T v_k$ or $\omega_k$) can cause `breakdown`; nonsingularity alone does not guarantee success.

See [krylov.py](solvers/krylov.py) for the two recurrences. In floating-point arithmetic they may drift from $b-Ax_k$; the stopping test uses a fresh residual instead.

## Experimental protocol

All iterative runs start at $x_0=0$ and test the initial guess and subsequent candidates using the [shared monitor](solvers/_common.py):

$$
\|b-Ax_k\|_2\le \mathrm{atol}+\mathrm{rtol}\,\|b\|_2,
\qquad \mathrm{atol}=10^{-14},\quad \mathrm{rtol}=10^{-10}.
$$

Here $\|b\|_2\approx1.26339$, so the relative threshold is about $1.000079\times10^{-10}$. A hit at the limit of 10,000 iterations without satisfying the test is reported as `max_iter`, which does not establish divergence. Direct solvers report `converged` on completing the solve with finite solution and residual; they do not use the iterative stopping rule.

[The experiment driver](experiment.py) computes $x_{\rm ref}$ with `numpy.linalg.solve` in `float64`. This reference is used only for evaluation. For a computed $x_k$, the table reports relative residual $\|b-Ax_k\|_2/\|b\|_2$, relative reference error $\|x_k-x_{\rm ref}\|_2/\|x_{\rm ref}\|_2$, and the normwise relative backward error

$$
\eta_2=\frac{\|b-Ax_k\|_2}{\|A\|_2\|x_k\|_2+\|b\|_2}.
$$

For the exact solution $x_*$, $x_*-x_k=A^{-1}(b-Ax_k)$, so the true relative error is at most $\kappa_2(A)$ times the relative residual. The small $\kappa_2$ helps explain why the iterative reference errors and residuals are close; values near rounding precision depend on the reference and the arithmetic.

The SOR scan covers $0.10,0.15,\ldots,0.95$ plus $0.97,0.98,0.99$ and retains $1.00,1.01,1.05,1.10,\ldots,1.95$. The nine-method comparison uses the best converged **over-relaxed** point ($\omega>1$) by sweep count, with ties resolved by scan order. The scan minimum is reported separately over the entire grid. Timing is the median of 30 solver calls after one warm-up per setting, measured with `perf_counter`. It includes per-call setup, updates and in-solver diagnostics. It excludes the cached first SPD check, reference construction, post-run metrics, output generation, and the cost of tuning SOR.

## Results

Values from [slau_metrics.csv](results/slau_metrics.csv); all three error columns are dimensionless. One stationary iteration is one full sweep, an SD or MR iteration is one line step, and a Krylov iteration is one outer recurrence (including a possible final BiCGSTAB half-step).

| Method | Status | Iterations | Relative residual | Relative reference error | $\eta_2$ | Matvecs (update / diagnostic) | Median (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaussian elimination | `converged` | — | 1.273e−16 | 1.641e−16 | 6.228e−17 | 0 / 1 | 0.596 |
| Doolittle LU | `converged` | — | 1.109e−16 | 1.345e−16 | 5.429e−17 | 0 / 1 | 0.571 |
| Jacobi | `converged` | 12 | 1.963e−11 | 1.881e−11 | 9.607e−12 | 12 / 13 | 0.354 |
| Gauss–Seidel | `converged` | 7 | 3.016e−12 | 3.351e−12 | 1.476e−12 | 0 / 8 | 0.768 |
| SOR ($\omega=1.01$) | `converged` | 7 | 5.838e−11 | 6.067e−11 | 2.857e−11 | 0 / 8 | 0.770 |
| Steepest descent | `converged` | 9 | 4.150e−11 | 4.444e−11 | 2.031e−11 | 9 / 10 | 0.434 |
| One-step minimal residual | `converged` | 9 | 3.598e−11 | 3.883e−11 | 1.761e−11 | 9 / 10 | 0.379 |
| CG | `converged` | 6 | 1.049e−12 | 1.145e−12 | 5.133e−13 | 6 / 7 | 0.337 |
| BiCGSTAB | `converged` | 4 | 2.015e−13 | 2.217e−13 | 9.859e−14 | 7 / 8 | 0.438 |

![Relative true residual by iteration for the seven iterative solvers](results/slau_residual_vs_iteration.png)

All seven iterative methods in the table pass the common test in 4–12 iterations, consistent with the strong diagonal dominance and clustered spectrum. SD and MR nearly overlap despite minimizing different objectives. The plot starts at $k=0$ and shows measured points and the stopping threshold. If zero residuals occur, the logarithmic plot leaves gaps and the CSV retains the zeros; none occurred in this run.

BiCGSTAB takes fewer outer steps than CG but uses **7 update and 8 diagnostic matvecs** versus CG's **6 and 7**. BiCGSTAB checks the half-step and checks again after stabilization when needed; the final half-step skips the second update matvec. The counts cover explicitly monitored matrix–vector products (including Jacobi's off-diagonal product) and in-solver residual checks, not all work. Gauss–Seidel and SOR perform $O(N^2)$ row work per sweep: zero counted update matvecs does not make the sweeps free. Factorization, substitution, LU's factorization check, dot products, and vector updates have a cost too. Jacobi's vectorized update was faster than the sequential sweeps in this run despite taking more steps. These sub-millisecond medians are implementation- and machine-dependent and do not establish a general speed ranking.

![SOR sweep counts over the full tested grid and in a detail panel near omega equals one](results/slau_sor_iterations_vs_omega.png)

All 42 values in [slau_sor_scan.csv](results/slau_sor_scan.csv) converged. The sweep counts near one were:

| $\omega$ | 0.95 | 0.97 | 0.98 | **0.99** | 1.00 | 1.01 | 1.05 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sweeps | 8 | 7 | 7 | **6** | 7 | 7 | 9 |

The former grid tied at $1.00$ and $1.01$; the extended grid has a unique measured minimum at $0.99$ (six sweeps). This is a minimum on the tested grid for this right-hand side, start, and tolerance, not a continuous optimum or a minimum of the spectral radius. The two extremes tested required 217 sweeps at $0.10$ and 465 at $1.95$; convergence can be slow even within the guaranteed interval. Circles highlight all sweep-count minimizers; runs that do not converge would be marked by status at the top rather than plotted as successful sweep counts.

## Reproduce from the repository root

Requires Python 3.12+ with the dependencies in [requirements.txt](requirements.txt) (the reported run used Python 3.12.3, NumPy 2.5.4 and Matplotlib 3.11.2).

```bash
python3 -m venv .venv  # if the shared environment does not exist
.venv/bin/python -m pip install -r LinearSystems/requirements.txt
MPLBACKEND=Agg .venv/bin/python -m LinearSystems.main
MPLBACKEND=Agg .venv/bin/python -m unittest discover -s tests -p test_linear_systems.py
```

[The entry point](main.py) runs the canonical profile above and passes its results to [the serializer](serialization.py) and [the plotting module](plotting.py). The default output is `LinearSystems/results/`. To reproduce without overwriting the report data:

```bash
MPLBACKEND=Agg .venv/bin/python -m LinearSystems.main --output-dir /tmp/linear-results
```

The report includes the diagnostics JSON, both PNGs, and four CSVs: the summary, the [per-iteration history](results/slau_history.csv), the SOR scan including statuses, and the [reference and computed solution vectors](results/slau_solution.csv). A run also generates PDF versions of the figures and `system.npz` with `A` and `b` locally. The tests cover the matrix diagnostics, pivoting, update rules, true residuals, and generation of the report artifacts. Conclusions here concern one small dense SPD system; the experiment does not measure scaling or performance on ill-conditioned or nonsymmetric systems.
