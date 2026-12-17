# Nonlinear Equations and Systems

Lab 3 compares bisection, fixed-point iteration, Newton, and modified Newton on two scalar equations and two systems of two equations. It proves that there are nine roots in the stated domains, then measures accuracy, sensitivity to starting points, and the cost of recomputing a Jacobian versus reusing its factorization.

## Architecture and method comparison

- [`solvers/`](solvers/) implements the iterations. The `solve` interface takes only a residual callback, a method configuration, and stopping options. It handles iteration bookkeeping, operation counts, and numerical failures without knowing about lab problems, reference values, or plots.
- [`problems/`](problems/) supplies analytic derivatives and Jacobians, isolating brackets, starting points, fixed-point maps, and independent high-precision reference solutions. It also supplies each system's scalar residual and the map back to the original coordinates so bisection stays a scalar algorithm.
- `integration.py` checks the curated runs against their intended roots: bisection on all nine brackets and three open methods on five selected roots, for 24 runs. `experiments/` uses solver results for the wider comparison. `main.py` handles arguments, output paths, and process status; integration-only runs do not load the experiment suite.

| Method | Input specific to the method | What the comparison measures |
| --- | --- | --- |
| Bisection | Sign-changing bracket, or an endpoint root | The bracket provides an error bound, even when residual magnitude is not a good proxy for solution error. |
| Fixed-point iteration | Starting point and iteration map | The map determines whether iterates converge. A justified contraction factor provides a diagnostic error bound. |
| Newton | Starting point and analytic derivative or Jacobian | A fresh linearization at each step costs more per system step but can give locally quadratic convergence. |
| Modified Newton | Same inputs as Newton | The initial derivative or Jacobian is reused, including its LU factors for systems. This saves linearizations at the cost of potentially more steps. |

The iterations are implemented here; SciPy supplies the LU factorization and triangular solves, and mpmath is used for independent references. Basin maps show outcomes for sampled starts under finite iteration limits; the root counts come from analytic isolation, not from those samples.

## Problems and root isolation

Let $F(z)$ be the left-hand sides minus the right-hand sides, and $J=F'$ be the derivative or Jacobian. Coordinates and residuals have no specified physical units. Vectors use the infinity norm (absolute value for scalars); matrices use the maximum absolute row sum.

| Problem and domain | Roots (rounded, in `r1`, `r2`, … order) | Bisection brackets in the scalar parameter | Targets for all four methods |
| --- | --- | --- | --- |
| P1 · IV.12.3(g): $(x-3)\cos x=1$, $[-2\pi,2\pi]$ | **3:** $-4.580078524$, $-1.781491513$, $5.187232028$ | $[-4.70,-4.45]$, $[-1.90,-1.70]$, $[5.00,5.40]$ | `r3` |
| P2 · IV.12.3(i): $x^2=e^{x/5}$, $\mathbb{R}$ | **3:** $-0.912765272$, $1.118325592$, $35.771520640$ | $[-1,-0.8]$, $[1,1.3]$, $[35,37]$ | `r2` |
| P3 · IV.12.4(a): $\sin(x+1)-y=1.2$, $2x+\cos y=2$ | **1:** $(0.510150157,-0.201838415)$ | $x\in[0.50,0.65]$ | `r1` |
| P4 · IV.12.6(b): $(x-1.4)^2-(y-0.6)^2=1$, $4.2x^2+8.8y^2=1.42$ | **2:** $(-0.015318147,-0.401561510)$, $(0.360264291,0.315306577)$ | $y\in[-0.41,-0.39]$, $[0.30,0.33]$ | `r1`, `r2` |

The [root table](results/tables/roots.csv) records the working brackets, starts and reference coordinates. The following arguments establish completeness independently of the numerical runs.

### P1 · Linear factor times cosine

Write $P(x)=(x-3)\cos x$ and $f_1=P-1$. The product can be positive only on $(-3\pi/2,-\pi/2)$, $(\pi/2,3)$, and $(3\pi/2,2\pi]$ in the given domain.

1. On the first lobe, $P$ is zero at the ends and $P(-\pi)=3+\pi>1$, so there is a crossing on each side of $-\pi$. For $\ell=\ln P$, we have $\ell''=-1/(3-x)^2-\sec^2 x<0$. Three zeros of $\ell$ would force two zeros of its strictly decreasing derivative by Rolle's theorem. The secant slopes from the roots to $-\pi$ also bound the root slopes away from zero (positive on the left, negative on the right).
2. On $(\pi/2,3)$, set $t=x-\pi/2$ and $a=3-\pi/2<2$. Then $P=(a-t)\sin t\le(a-t)t\le a^2/4<1$.
3. On $[3\pi/2,2\pi]$, the product increases from $0$ to $2\pi-3>1$, with $f_1'(x)=\cos x-(x-3)\sin x>0$ in the interior.

Thus all three roots are simple. For fixed-point iteration the implementation uses $\varphi(x)=x-\lambda f_1(x)$ on the narrower working brackets:

| Bracket | Endpoint signs of $f_1$ | Bounds on $f_1'$ | $\lambda$ | $q$ |
| --- | --- | --- | ---: | ---: |
| $[-4.70,-4.45]$ | $(-,+)$ | $[6.9,8]$ | $1/8$ | $0.14$ |
| $[-1.90,-1.70]$ | $(+,-)$ | $[-5.3,-4.5]$ | $-1/5.3$ | $0.16$ |
| $[5.00,5.40]$ | $(-,+)$ | $[1.8,3]$ | $1/3$ | $0.40$ |

The cosine ranges, rounded outward, are $[-0.260,-0.012]$, $[-0.324,-0.128]$, and $[0.283,0.635]$; the sine ranges are $[0.965,1]$, $[-0.992,-0.946]$, and $[-0.959,-0.772]$. These enclosures and the endpoint signs follow from the trigonometric extrema on each interval and the degree-28 Taylor polynomials at zero with remainder at most $5.4^{29}/29!<10^{-9}$. Substituting into $f_1'$ gives the table. Since $0\le1-\lambda f_1'\le q<1$, the mean value theorem places $\varphi(x)$ between $x$ and the bracket's root, proving invariance as well as contraction.

### P2 · Quadratic and exponential

For $f_2(x)=x^2-e^{x/5}$, the derivative $f_2'(x)=2x-e^{x/5}/5$ is negative on $x\le0$. Since $f_2(-1)>0$ and $f_2(0)=-1$, there is exactly one negative root. For $x>0$, the equation is equivalent to $H(x)=\ln x-x/10=0$. Since $H'=1/x-1/10$, it increases up to $10$ and decreases thereafter. The signs $H(1)<0$, $H(2)>0$, $H(20)>0$, $H(40)<0$ give exactly two positive roots. At either positive root, $f_2'(x_*)=2x_*(1-x_*/10)\ne0$, so all three roots are simple.

| Working bracket | Implemented map $\varphi(x)$ | Upper bound on derivative magnitude | Used $q$ |
| --- | --- | --- | ---: |
| $[-1,-0.8]$ | $-e^{x/10}$ | $e^{-0.08}/10$ | $0.10$ |
| $[1,1.3]$ | $e^{x/10}$ | $e^{0.13}/10$ | $0.12$ |
| $[35,37]$ | $10\ln x$ | $10/35$ | $0.29$ |

Each map is equivalent to the original equation on its bracket. The images lie strictly inside their brackets: use $e^{-0.1}>0.8$, $e^{0.13}<1.2$, and $e^{3.5}<35<37<e^{3.7}$, along with monotonicity. Hence $x-\varphi(x)$ changes sign on each bracket; the original residual does too, by the difference of squares for the exponential maps and the sign of $H$ for the log map. The sign of $H$ at $40$ follows from $e^4>40$ (already true for the Taylor sum through degree 5); the inequalities near $35$ and $37$ follow by bounding the exponential series tail after degree 20 by a geometric series with ratio $3.7/22$.

![P2 root isolation, close-up and overview showing the large positive root](results/figures/isolation_p2.png)

### P3 · Trigonometric system

Every solution lies in $[0.5,1.5]\times[-2.2,-0.2]$ by the ranges of cosine and sine. The first equation gives $y=Y(x)=\sin(x+1)-1.2$ exactly. The second becomes

$$
g_3(x)=2x+\cos Y(x)-2,\qquad g_3'(x)=2-\sin Y(x)\cos(x+1)\ge1.
$$

On $[0.5,0.65]$, $|x+1-\pi/2|<0.1$, so $\sin(x+1)\ge 1-0.1^2/2$ and $Y(x)\in[-0.30,-0.20]$. Thus $g_3(0.5)=\cos Y(0.5)-1<0$ and $g_3(0.65)\ge1-0.30^2/2-0.7>0$. Strict monotonicity on the whole real axis rules out any other solution. Bisection lifts the result to $(x,Y(x))$; this map is 1-Lipschitz in the infinity norm because $|Y'|\le1$.

The implemented map is $\Phi_3(x,y)=(1-\tfrac12\cos y,Y(x))$. On $D_3=[0.5,0.65]\times[-0.30,-0.20]$, its image is contained in $[0.5,0.5+0.30^2/4]\times[-0.30,-0.20]\subset D_3$. The two absolute row sums of $\Phi_3'$ are at most $\tfrac12|\sin y|\le0.15$ and $|\cos(x+1)|<0.1$, giving $q=0.15$. Newton uses the original system, with

$$
J_3(x,y)=\begin{pmatrix}\cos(x+1)&-1\\2&-\sin y\end{pmatrix},
\qquad \det J_3=2-\cos(x+1)\sin y\ge1.
$$

### P4 · Hyperbola and ellipse

The ellipse implies $|x|\le\sqrt{1.42/4.2}<0.6$ and $|y|\le B=\sqrt{1.42/8.8}$, where $0.4<B<0.41$. This excludes the right hyperbola branch ($x\ge2.4$). The left branch and the reduced residual are

$$
h(y)=1.4-\sqrt{1+(y-0.6)^2},\qquad g_4(y)=4.2h(y)^2+8.8y^2-1.42.
$$

The roots of $g_4$ correspond exactly to intersections via $(h(y),y)$. At $\pm B$ the residual equals $4.2h(\pm B)^2>0$: $h(-B)<0$ since $0.6+B>1$, while $h(B)>0$ since $0.6-B<0.2$. At zero, $0<h(0)<0.4$, hence $g_4(0)<4.2\cdot0.4^2-1.42<0$. There is therefore one crossing on each side of zero. To rule out further crossings, differentiate:

$$
\begin{aligned}
h'(y)&=\frac{0.6-y}{\sqrt{1+(y-0.6)^2}}, & h''(y)&=-\bigl(1+(y-0.6)^2\bigr)^{-3/2},\\
g_4''(y)&=17.6+8.4\bigl((h'(y))^2+h(y)h''(y)\bigr)\ge 17.6-8.4\cdot0.4=14.24.
\end{aligned}
$$

The bound uses $h\le0.4$ and $-1\le h''<0$, so $hh''\ge-0.4$ even if $h<0$. Three distinct zeros would force two zeros of the strictly increasing derivative. Comparing the derivative at each root with the secant to $(0,g_4(0))$ shows that $g_4'$ is strictly negative at the lower root and strictly positive at the upper one. The working bracket signs are $(+,-)$ on $[-0.41,-0.39]$ and $(-,+)$ on $[0.30,0.33]$: use $0.41>B$, $|h(-0.39)|<0.03$, and $0<h(0.30)<0.36<h(0.33)$. The lift is 1-Lipschitz because $|h'|<1$. Thus for both P3 and P4, the scalar radius bounds the error in the original coordinates in exact arithmetic.

For fixed-point iteration use $Y_s(x)=s\sqrt{(1.42-4.2x^2)/8.8}$ and $\Phi_{4,s}(x,y)=(h(y),Y_s(x))$, where $s=-1$ for the lower intersection and $s=+1$ for the upper. A fixed point satisfies both original equations on the selected branches.

| $s$ | Working rectangle | Enclosure of its image | $q$ |
| --- | --- | --- | ---: |
| $-1$ | $[-0.04,0.02]\times[-0.41,-0.39]$ | $[-0.022,-0.007]\times[-0.402,-0.400]$ | $0.72$ |
| $+1$ | $[0.35,0.37]\times[0.30,0.33]$ | $[0.355,0.365]\times[0.309,0.323]$ | $0.59$ |

The enclosures follow by substituting the extrema of $|y-0.6|$ and $|x|$ in the square roots; each image stays inside its rectangle. The absolute row sums are $|h'|$ and $|Y_s'|=4.2|x|/(8.8|Y_s(x)|)$. In the lower rectangle they are bounded by $1.01/\sqrt{1+1.01^2}<0.72$ and $4.2\cdot0.04/(8.8\cdot0.400)<0.72$. In the upper rectangle they are at most $0.30$ and $4.2\cdot0.37/(8.8\cdot0.309)<0.59$.

For Newton the original Jacobian is

$$
J_4(x,y)=\begin{pmatrix}2(x-1.4)&-2(y-0.6)\\8.4x&17.6y\end{pmatrix}.
$$

Writing $F_1,F_2$ for the components of the P4 residual, differentiation of $F_1(h(y),y)=0$ gives $F_{1,y}=-F_{1,x}h'$, while $g_4'=F_{2,x}h'+F_{2,y}$. Thus $\det J_4(h(y),y)=2(h(y)-1.4)g_4'(y)$, which is nonzero at both roots.

![P4 ellipse and hyperbola intersections, including the excluded right branch](results/figures/isolation_p4.png)

## Methods and stopping rules

- **[Bisection](solvers/bisection.py):** on a continuous scalar residual with opposite endpoint signs, evaluate the midpoint and retain the sign-changing half. A computed zero at an endpoint or midpoint ends the search early. Numbering the first midpoint $k=1$ gives the ideal radius $w_k=(b-a)/2^k$ and budget $\max(1,\lceil\log_2((b-a)/\varepsilon)\rceil)$ to reach $w_k\le\varepsilon$. The radius halves in exact arithmetic; the actual midpoint error can rise or fall. Opposite signs suffice for existence, not uniqueness.
- **[Fixed-point iteration](solvers/open_methods.py):** rewrite $F(z)=0$ as $z=\Phi(z)$ on the chosen region and iterate $z_{k+1}=\Phi(z_k)$. A nonempty closed convex invariant region with $\sup\|\Phi'\|_\infty\le q<1$ suffices for convergence within the region. The a priori bound is $q^k\|z_1-z_0\|_\infty/(1-q)$, and for $k\ge1$ the a posteriori bound is $q\|z_k-z_{k-1}\|_\infty/(1-q)$. These diagnostic bounds do not control the solver's stopping rule.
- **[Newton and modified Newton](solvers/newton.py):** solve $J(z_k)\Delta_k=-F(z_k)$ and take $z_{k+1}=z_k+\Delta_k$. For a nonsingular $J(z_*)$ that is Lipschitz nearby, a sufficiently close start gives $e_{k+1}\le C e_k^2$ locally. Modified Newton instead uses $A=J(z_0)$ throughout; $\sup\|I-A^{-1}J(z)\|_\infty<1$ on a closed ball about the root containing the start suffices for local convergence, typically linear. SciPy supplies lower–upper (LU) factorization and solves with those factors for systems. Modified Newton reuses the factors with a new right-hand side at each step; scalar Newton steps use division.

### Why the open methods converge locally

For fixed-point iteration, integrating $\Phi'$ along line segments gives $\|\Phi(z)-\Phi(w)\|_\infty\le q\|z-w\|_\infty$. Invariance keeps the iterates in the region, so the Banach fixed-point theorem gives a unique fixed point there. Summing the geometrically decreasing step bounds gives the two error estimates above. The factor $q$ is an upper bound, not a prediction of the observed error ratio. Outside the invariant region these estimates need not hold.

Newton's update zeros the linear model $F(z)+J(z)\Delta$. Let $u=z-z_*$ and suppose $J$ is Lipschitz with constant $M$ near the root. Since $J(z_*)$ is nonsingular, on a sufficiently small ball there is a uniform inverse bound $\|J(z)^{-1}\|_\infty\le K$. Using $F(z_*)=0$ and integrating $J$ gives the error after one step:

$$
z-J(z)^{-1}F(z)-z_* = J(z)^{-1}\int_0^1 \bigl[J(z)-J(z_*+tu)\bigr]u\,dt.
$$

The integrand is bounded in norm by $M(1-t)\|u\|_\infty^2$, hence $e_{k+1}\le (KM/2)e_k^2$. Choosing the ball's radius $r$ with $KMr/2<1$ keeps every step in the ball and gives the local quadratic bound. For modified Newton, the map $T(z)=z-A^{-1}F(z)$ fixes the root and has derivative $T'(z)=A^{-1}(A-J(z))$. For a sufficiently close $z_0$, the inverse of $A=J(z_0)$ is bounded and $A-J(z)$ is uniformly small on a small ball containing $z_0$ and $z_*$. Then $\sup\|T'\|_\infty\le q<1$, and $\|T(z)-z_*\|_\infty\le q\|z-z_*\|_\infty$ makes the ball invariant. In general the linear term $I-A^{-1}J(z_*)$ does not cancel, so the convergence is typically linear. Neither Newton guarantee applies to arbitrary starts.

### What the solver stops on and what the experiments measure

The open methods stop when the original residual norm meets the configured tolerance. The quantities below measure different things: reference error $e_k=\|z_k-z_*\|_\infty$, original residual $r_k=\|F(z_k)\|_\infty$, outgoing step $d_k=\|z_{k+1}-z_k\|_\infty$, and the bisection bound $w_k$. Near a simple root, Taylor expansion gives $z-z_*=J(z_*)^{-1}F(z)+O(\|z-z_*\|_\infty^2)$, so even locally the conversion from residual to error depends on the inverse Jacobian. A small step may also indicate stagnation.

## Experiment protocol and results

The shared point starts for the open methods on P1/r3, P2/r2, P3/r1, P4/r1 and P4/r2 are respectively $5.35$, $1.25$, $(0.63,-0.29)$, $(0.02,-0.39)$ and $(0.35,0.33)$. Each start is in its fixed-point contraction region. This is not a guarantee for Newton; if needed, bisection and the 1-Lipschitz lifts can bring the start closer with a known error bound. None of the point-start comparisons charges an extra bisection run to initialize an open method.

**Control runs: 24/24 passed.** The [integration CSV](results/tables/integration_metrics.csv) contains nine bisection runs and 15 open-method runs. The required solution error is $10^{-8}$ for P1/P2, $10^{-3}$ for P3 and $10^{-5}$ for P4. Bisection uses these as bracket tolerances; open methods use residual tolerance $10^{-10}$. The cap is 500 steps, and passing also requires a converged status and finite original residual. The final errors below are in the original coordinates and use the stored float64 references; a dash means the method was not run for that target.

| Target | Bisection | Fixed point | Newton | Modified Newton |
| --- | ---: | ---: | ---: | ---: |
| P1/r1 | `7.42e-9` | — | — | — |
| P1/r2 | `5.50e-10` | — | — | — |
| P1/r3 | `4.29e-9` | `2.26e-11` | `8.97e-14` | `2.58e-12` |
| P2/r1 | `1.14e-9` | — | — | — |
| P2/r2 | `3.48e-9` | `4.06e-11` | `0` | `2.45e-11` |
| P2/r3 | `2.60e-9` | — | — | — |
| P3/r1 | `1.89e-4` | `1.33e-11` | `9.13e-11` | `1.30e-11` |
| P4/r1 | `8.78e-6` | `3.01e-12` | `5.26e-12` | `1.11e-11` |
| P4/r2 | `6.28e-6` | `1.19e-11` | `3.04e-14` | `2.58e-12` |

Newton's recorded zero error on P2/r2 means float64 agreement, versus about $9.33\times10^{-17}$ against the high-precision root. Because the stopping criteria differ, this table checks accuracy; the tolerance sweep below compares work at equal reference error.

**Histories and bracket width.** The experiment references solve the original equations independently with mpmath (both components at once for systems); 60- and 80-digit results agree within $10^{-50}$. The histories use the 80-digit references and a cap of 200 with internal tolerance $10^{-14}$ (bracket or residual, as appropriate). Step 0 is the point start; the first bisection midpoint is step 1. In P3, for example, at bisection step 8 the error is $1.89\times10^{-4}$, the original residual $3.81\times10^{-4}$ and the radius $5.86\times10^{-4}$. Exact zeros stay in the CSV; the log plots leave gaps at zeros and at the undefined final outgoing step. The radius is a mathematical bound under the sign assumptions, subject near machine precision to rounding in evaluations and endpoints.

![P3 histories comparing true error, residual and outgoing step](results/figures/convergence_p3.png)

**System errors without Newton methods.** The plots below compare bisection and fixed-point iteration against the same high-precision reference in the original coordinates. The dashed curve is the bisection error bound, not a measured error. Both P4 roots share the same vertical scale.

![P3: reference error for bisection and fixed-point iteration](results/figures/system_errors_p3.png)

![P4: reference error for bisection and fixed-point iteration at both roots](results/figures/system_errors_p4.png)

At $\varepsilon=10^{-8}$, all 18 working and widened sign-changing brackets matched the theoretical budget (21–28 and 26–31 steps, respectively). Widening added 2–5 steps per root. Every recorded error in these runs was within the radius plus a rounding allowance of $8uS$, where $u=2^{-52}$ and $S=\max(1,\|z_*\|_\infty)$. The five endpoint zeros and 14 rejections at zero steps are shown separately in the [width study](results/tables/bisection_intervals.csv). One rejected same-sign interval, $[-3\pi/2,-\pi/2]$ in P1, contains two roots: rejection is a failure of the sign test, not proof of no root. A zero of the float residual does not certify an exact real root.

 ! [Measured midpoint counts and theoretical staircase versus initial width](results/figures/bisection_intervals.png)

**Observed order.** For three positive sizes $a,b,c$ sampled at equal iteration strides, use $\ln(c/b)/\ln(b/a)$. Use the bisection radius for that method and the reference error otherwise. Accept only strictly decreasing triples above $64uS$, with $|\ln(b/a)|\ge0.1$. For open methods require $a\le\min(0.01S,0.1e_0)$ to exclude early transients. In the system fixed-point maps, the derivative has zero diagonal and its square is a scalar multiple of the identity. One-step ratios can alternate as the coordinates exchange roles; stride 2 compares like phases. The full generated data retain both strides. The [order summary](results/tables/convergence_order_summary.csv) gives bisection-radius and fixed-point medians near 1, and modified Newton medians from 0.960 to 1.073, consistent with linear convergence. Ordinary Newton has only one accepted sample per case (1.892–1.999); the hollow diamonds show those values without a median or a range. This is consistent with the local quadratic bound but too sparse to measure the asymptotic order reliably.

![Filtered order comparison with five individually labeled Newton samples](results/figures/convergence_order.png)

**Tolerance and work.** All 220 cases in the [tolerance sweep](results/tables/tolerance.csv) reach the target. An entry is the first index with $e_k\le\varepsilon$ on an existing history, not a new solve using that tolerance. Counts below sum the first-hit indices across the five targets. One step means one midpoint, map application or Newton update, depending on the method.

| Target error | Bisection | Fixed point | Newton | Modified Newton |
| --- | ---: | ---: | ---: | ---: |
| $10^{-2}$ | 13 | 8 | 5 | 5 |
| $10^{-6}$ | 67 | 35 | 13 | 22 |
| $10^{-10}$ | 146 | 63 | 16 | 38 |
| $10^{-12}$ | 171 | 75 | 18 | 47 |

![First-hit iteration counts versus tolerance for both P4 roots](results/figures/tolerance_p4.png)

The [benchmark CSV](results/tables/benchmark.csv) records a replay of each case to its calibrated $10^{-12}$ first-hit cap, with one warm-up and 31 timed repeats. All 20 warm-ups hit the target even though 17 report `max_iter` at the deliberate cap before satisfying the stricter internal criterion. The cap depends on a known reference, so it is not a stopping rule for new problems. The operation counts below sum one replay per case across the five targets:

| Method | Steps | Direct residual calls | Original residual evaluations | Map calls | Derivative/Jacobian calls | LU factorizations | System solves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bisection | 171 | 181 | 76 | 0 | 0 | 0 | 0 |
| Fixed point | 75 | 80 | 96 | 75 | 0 | 0 | 0 |
| Newton | 18 | 23 | 23 | 0 | 18 | 11 | 11 |
| Modified Newton | 47 | 52 | 52 | 0 | 5 | 3 | 27 |

For bisection, 105 of the direct calls evaluate the reduced system residuals, not the original ones. For fixed-point iteration, the original-residual total includes 16 evaluations inside the P1 map, so map calls and original residual evaluations are not disjoint counts. Timing uses `perf_counter_ns`, includes solver history and bookkeeping, and excludes references, post-solve checks, plotting, and file output. The CSV gives medians and interquartile ranges in nanoseconds. For these small systems, Python and library-call overhead limit what can be inferred from absolute timings; operation counts expose the trade-off directly.

**Starting points.** Basin maps sample 41 equally spaced starts per axis: P1 $[-2\pi,2\pi]$, P2 $[-4,40]$, P3 $[0,1.75]\times[-0.8,0.1]$, P4 $[-0.65,0.65]\times[-0.48,0.48]$. Every fixed-point branch and both Newton variants use the same grid per problem, up to 100 steps and residual tolerance $10^{-10}$. Identification requires solver success, distance at most $10^{-6}$ to a known root, and a final point in the problem domain. The table counts identified outcomes per map or method:

| Problem | Starts per method | Fixed-point map for `r1` | For `r2` | For `r3` | Newton | Modified Newton |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | 41 | 39 | 31 | 26 | 24 | 22 |
| P2 | 41 | 41 | 37 | 36 | 41 | 14 |
| P3 | 1681 | 1681 | — | — | 1681 | 1586 |
| P4 | 1681 | 1435 | 1435 | — | 1680 | 871 |

On P1, only 15 of the 39 successful starts for the `r1` map went to `r1`; the other 24 went to `r3`. The map label names the root for which contraction was proved, not the outcome outside that region. On P4 the origin has a singular Jacobian and stops both Newton variants. Gray means no identified success; the step panels include unsuccessful runs. These are finite-grid outcomes, not a proof of global convergence or of divergence on reaching the cap.

![P4 basin map: root or failure on the left, steps to stop on the right](results/figures/basins_p4.png)

**Repelling maps.** For P1/r3 use $\psi_1(x)=x+f_1(x)/3$; for P2/r2 use $\psi_2(x)=2x-e^{x/10}$. They preserve the respective fixed points, but there $\psi_1'=1+f_1'(x_*)/3>1$ and $\psi_2'=2-x_*/10>1$. By continuity and the mean value theorem, an initial error grows while the iterates stay in a sufficiently small neighborhood. With the same starts as the contracting maps and the same history settings, the experiment gave:

| Target and start | Contracting map: final error | Repelling map: observed outcome |
| --- | ---: | --- |
| P1/r3, $5.35$ | $1.94\times10^{-15}$ | Left $[-2\pi,2\pi]$ at step 4, then the map reported `domain_error`. |
| P2/r2, $1.25$ | $7.59\times10^{-16}$ | Hit `max_iter` at step 200 with error $38.78$ relative to `r2`. |

The derivative test proves local repulsion; the traces show what happened for these two starts. The full run generates `tables/divergence.csv` and `figures/divergence.png` for this comparison.

## Conclusions

All nine roots were isolated analytically and all 24 control runs met their accuracy requirements. Bisection gives a predictable bound, even though its actual midpoint error can fluctuate. Fixed-point convergence depends on the map as well as the start. Ordinary Newton needed the fewest steps in total at the common error target; the data were consistent with quadratic convergence but too sparse to measure its order reliably. Freezing the Jacobian saved factorizations but required more steps and system solves. The open-method cost and order comparisons cover only the five listed targets, not all nine roots.

## Public Python API

```python
from NonLinearEq import Newton, SolverStatus, solve

result = solve(lambda x: x * x - 2, Newton(1.0, lambda x: 2 * x))
assert result.status is SolverStatus.CONVERGED
print(result.solution, result.iterations, result.counts)
```

- `solve(residual, method, *, residual_tol=1e-10, max_iter=500)` returns a `SolverResult` with the last fully evaluated point (or `None`), status, reason, completed iteration count, history, and operation counts. History records the iterate, residual norm, step norm when available, and error bound when available. Counts include attempted operations that failed.
- Method configurations are `Bisection(a, b, x_tol=1e-10)`, `FixedPoint(x0, mapping, contraction=None)`, `Newton(x0, derivative)`, and `ModifiedNewton(x0, derivative)`. Scalar callbacks receive a float. System callbacks receive a tuple of floats, and Newton's derivative callback returns the Jacobian for systems. Open methods stop on the residual infinity norm; bisection stops on the bracket bound or an exact zero. Check `status` before treating the returned point as a solution.
- `NonLinearEq.problems.PROBLEMS` holds the lab cases; `reference_solutions(dps=80)` recomputes the references with mpmath, keyed by problem ID and ordered as in each case's `roots`.
- `NonLinearEq.integration` exposes `run_integration()` (returns a tuple of `IntegrationRow` records with `PASS` or `FAIL` verdicts), `format_integration(rows)` (returns a printable table), and `write_integration_metrics(rows, path)` (writes the CSV and returns its `Path`).
- `NonLinearEq.experiments.run_experiments(output_dir, *, grid_size=41)` runs the experiment suite. `grid_size` is the number of starting points per basin axis and must be at least 2.

## Run and reproduce

Use Python 3.12 in `.venv` and run from the repository root. Dependencies are listed in [`requirements.txt`](requirements.txt). The published snapshot was generated with Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1, Matplotlib 3.11.2, and mpmath 1.4.1; the requirements file pins NumPy 2.5.5 for new installs. Benchmark timings depend on the machine and environment.

```bash
python3.12 -m venv .venv  # Skip if the environment already exists.
.venv/bin/python -m pip install -r NonLinearEq/requirements.txt
.venv/bin/python -m NonLinearEq.main --integration-only
.venv/bin/python -m NonLinearEq.main
```

Both CLI modes print the integration table and write `tables/integration_metrics.csv` beneath the output directory. A failed integration verdict exits nonzero after writing the diagnostics. The full suite also generates the isolation, convergence, tolerance, basin, and cost data and plots. Use the default grid for the full comparison or override it for a faster exploratory run:

```bash
.venv/bin/python -m NonLinearEq.main --output-dir /tmp/nonlinear-preview --grid-size 15
```

The full command generates 22 plots under `NonLinearEq/results/figures/`: four each for isolation, histories, tolerance, and basins, two for bisection and fixed-point system errors, plus the order, bracket-width, repelling-map, and benchmark plots. Ten CSVs go under `NonLinearEq/results/tables/`. Git allowlists the nine embedded PNGs and six linked CSVs. The full histories, raw order samples, basin samples, and repelling-map traces are generated locally. The plotting code also exports a standalone PDF copy of each plot.

## Tests

```bash
.venv/bin/python -m pytest tests/test_nonlinear_solvers.py tests/test_nonlinear_equations.py
.venv/bin/python -m NonLinearEq.main --integration-only
```

The solver tests cover stopping rules, operation counts, factorization reuse, and failure cases such as invalid brackets, singular Jacobians, and nonfinite values. The integration tests check root and method coverage, accuracy against recomputed high-precision references, and CSV serialization of solutions in the original coordinates.
