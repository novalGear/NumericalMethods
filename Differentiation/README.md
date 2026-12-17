# Numerical Differentiation

This experiment compares five finite-difference formulas for the first
derivative. A fixed grid of 21 step sizes shows where Taylor truncation controls
the error and where smaller steps stop improving the result in `float64`.

## Task and protocol

The original task does not specify the evaluation point; this report assumes
$x_0=1$. The argument $x$ and all tabulated quantities are dimensionless.

| ID | Function | Analytical derivative |
| --- | --- | --- |
| 1 | $\sin(x^2)$ | $2x\cos(x^2)$ |
| 2 | $\cos(\sin x)$ | $-\sin(\sin x)\cos x$ |
| 3 | $\exp(\sin(\cos x))$ | $-\exp(\sin(\cos x))\cos(\cos x)\sin x$ |
| 4 | $\ln(x+3)$ | $1/(x+3)$ |
| 5 | $\sqrt{x+3}$ | $1/(2\sqrt{x+3})$ |

For every function and method, the [sweep engine](diff_engine.py) uses
$h_n=2^{1-n}$ for $n=1,\ldots,21$, i.e. $h=1$ through $2^{-20}$.
There is no adaptive stopping rule. The widest stencil samples $x_0\pm3h$;
its default range $[-2,4]$ lies in the smooth domain $x>-3$ of both the
logarithm and square root. The error metric is scalar absolute error,
$E_j(h)=|D_j(h)-f'(x_0)|$, using the analytical derivative evaluated in
`float64` as the reference. In the CSV, `derivative_exact` refers to this
floating-point evaluation, not an arbitrary-precision value. Work is counted
as function calls per approximation; the reference derivative is evaluated
once per function, and function samples are not cached across approximations.

## Formulas and truncation error

Let $C(t)=(f(x_0+t)-f(x_0-t))/(2t)$. The table gives the formulas from
[diff_methods.py](diff_methods.py) and the leading **signed** truncation terms
in real arithmetic. All derivatives in the last column are at $x_0$.

| Method | Formula | Calls | $D_j(h)-f'(x_0)$ |
| --- | --- | ---: | --- |
| $D_1$, forward | $(f(x_0+h)-f(x_0))/h$ | 2 | $\tfrac12 f''h+O(h^2)$ |
| $D_2$, backward | $(f(x_0)-f(x_0-h))/h$ | 2 | $-\tfrac12 f''h+O(h^2)$ |
| $D_3$, central | $C(h)$ | 2 | $\tfrac16 f^{(3)}h^2+O(h^4)$ |
| $D_4$, fourth-order central | $\tfrac43 C(h)-\tfrac13 C(2h)$ | 4 | $-\tfrac1{30}f^{(5)}h^4+O(h^6)$ |
| $D_5$, sixth-order central | $\tfrac32 C(h)-\tfrac35 C(2h)+\tfrac1{10} C(3h)$ | 6 | $\tfrac1{140}f^{(7)}h^6+O(h^8)$ |

One-sided Taylor expansions at $x_0$ give the opposite signs for $D_1$ and
$D_2$. In $C(t)$, the even Taylor terms cancel before division by $2t$:

$$
C(t)=f'(x_0)+\frac{f^{(3)}(x_0)}{3!}t^2+\frac{f^{(5)}(x_0)}{5!}t^4
+\frac{f^{(7)}(x_0)}{7!}t^6+O(t^8).
$$

In both central combinations the weights sum to one. In $D_4$, the weighted
sum of squared offsets is $(4-2^2)/3=0$, and the fourth-power sum is $-4$.
In $D_5$ the squared and fourth-power sums are zero, while the sixth-power sum
is $3/2-(3/5)2^6+(1/10)3^6=36$. Dividing those surviving sums by the respective
factorials gives the coefficients above. A sufficient condition for all these
expansions is $f\in C^9$ on a neighborhood containing the stencil as $h\to0$.
If a leading derivative vanishes, the actual truncation error may fall faster
than its nominal order.

For $h>0$, nearby function values are subtracted and the evaluation errors in
the numerator are then amplified by division by $h$. A qualitative model is

$$
E(h)\approx C_T h^p+C_R\frac{\varepsilon}{h},\qquad
\varepsilon=2^{-52}\approx2.22\times10^{-16}.
$$

For positive $C_T,C_R,p$, differentiating the model gives
$pC_T h^{p-1}-C_R\varepsilon/h^2$. Multiplying by $h^2$ shows that its sign
changes once, from negative to positive, at
$h_{\mathrm{opt}}=(C_R\varepsilon/(pC_T))^{1/(p+1)}$.
This is the minimum of the model. Actual truncation and rounding contributions
can have either sign and can cancel, and the sweep samples only dyadic steps;
the model therefore does not predict the exact measured minimum.

## Observed order

The [report generator](reporting.py) computes $p_{\mathrm{obs}}(h)=
\log_2(E(h)/E(h/2))$ for neighboring dyadic steps. It uses the same rule for
every pair, without comparing slopes to the theoretical order:

1. Both errors must exceed $32\varepsilon\max(1,|f'(x_0)|)/h$ at their
   respective steps. This round-off proxy is a heuristic for these functions at
   $x_0=1$, not a bound; it excludes zero and near-round-off errors from the fit.
2. Require three consecutive positive slopes (four samples) whose largest and
   smallest slopes differ by at most $1/8$. This screens out unstable
   transitions and isolated slopes, though a stable slope alone cannot prove
   asymptotic behavior.
3. Use the finest qualifying window and report its median slope and inclusive
   step range. If no window qualifies, leave the corresponding CSV fields
   blank.

## Experimental results

The [raw sweep](results/diff_errors.csv) contains 525 measurements; the
[summary](results/diff_summary.csv) contains all 25 function–method pairs.
Both files are sorted by function label and method, then by increasing $n$ for
the raw sweep. Values retain round-trip float precision; only the table below
rounds for display. If several samples share the minimum error, the table
reports the largest tied step.

| Function ID | Method | Theoretical order | Observed order | Fit range $[h_{\min},h_{\max}]$ | Best tested $h$ | Min. absolute error |
| ---: | --- | ---: | ---: | --- | ---: | ---: |
| 1 | $D_1$ | 1 | 1.000 | $[2^{-20},2^{-17}]$ | $2^{-20}$ | $1.090\times10^{-6}$ |
| 1 | $D_2$ | 1 | 1.000 | $[2^{-20},2^{-17}]$ | $2^{-20}$ | $1.090\times10^{-6}$ |
| 1 | $D_3$ | 2 | 2.000 | $[2^{-16},2^{-13}]$ | $2^{-19}$ | $1.492\times10^{-11}$ |
| 1 | $D_4$ | 4 | 4.000 | $[2^{-9},2^{-6}]$ | $2^{-13}$ | $6.661\times10^{-15}$ |
| 1 | $D_5$ | 6 | 5.993 | $[2^{-7},2^{-4}]$ | $2^{-9}$ | $6.439\times10^{-15}$ |
| 2 | $D_1$ | 1 | 1.000 | $[2^{-20},2^{-17}]$ | $2^{-20}$ | $2.063\times10^{-7}$ |
| 2 | $D_2$ | 1 | 1.000 | $[2^{-20},2^{-17}]$ | $2^{-20}$ | $2.064\times10^{-7}$ |
| 2 | $D_3$ | 2 | 2.000 | $[2^{-14},2^{-11}]$ | $2^{-18}$ | $2.600\times10^{-12}$ |
| 2 | $D_4$ | 4 | 4.000 | $[2^{-8},2^{-5}]$ | $2^{-11}$ | $4.236\times10^{-14}$ |
| 2 | $D_5$ | 6 | 5.979 | $[2^{-6},2^{-3}]$ | $2^{-8}$ | $6.051\times10^{-15}$ |
| 3 | $D_1$ | 1 | 1.000 | $[2^{-20},2^{-17}]$ | $2^{-20}$ | $2.448\times10^{-7}$ |
| 3 | $D_2$ | 1 | 1.000 | $[2^{-20},2^{-17}]$ | $2^{-20}$ | $2.448\times10^{-7}$ |
| 3 | $D_3$ | 2 | 1.999 | $[2^{-15},2^{-12}]$ | $2^{-18}$ | $7.008\times10^{-12}$ |
| 3 | $D_4$ | 4 | 4.000 | $[2^{-9},2^{-6}]$ | $2^{-11}$ | $7.816\times10^{-14}$ |
| 3 | $D_5$ | 6 | 5.976 | $[2^{-6},2^{-3}]$ | $2^{-8}$ | $2.442\times10^{-15}$ |
| 4 | $D_1$ | 1 | 1.000 | $[2^{-20},2^{-17}]$ | $2^{-20}$ | $2.980\times10^{-8}$ |
| 4 | $D_2$ | 1 | 1.000 | $[2^{-20},2^{-17}]$ | $2^{-20}$ | $2.980\times10^{-8}$ |
| 4 | $D_3$ | 2 | 2.000 | $[2^{-13},2^{-10}]$ | $2^{-16}$ | $0$ |
| 4 | $D_4$ | 4 | 4.000 | $[2^{-7},2^{-4}]$ | $2^{-17}$ | $0$ |
| 4 | $D_5$ | 6 | 6.012 | $[2^{-5},2^{-2}]$ | $2^{-17}$ | $0$ |
| 5 | $D_1$ | 1 | 1.000 | $[2^{-20},2^{-17}]$ | $2^{-20}$ | $1.490\times10^{-8}$ |
| 5 | $D_2$ | 1 | 1.000 | $[2^{-20},2^{-17}]$ | $2^{-20}$ | $1.490\times10^{-8}$ |
| 5 | $D_3$ | 2 | 2.000 | $[2^{-12},2^{-9}]$ | $2^{-15}$ | $0$ |
| 5 | $D_4$ | 4 | 4.001 | $[2^{-6},2^{-3}]$ | $2^{-9}$ | $0$ |
| 5 | $D_5$ | 6 | Insufficient data | — | $2^{-12}$ | $0$ |

The 24 accepted windows agree with the nominal orders to within 0.025. For
the square root with $D_5$, the last three slopes above the round-off proxy
are about 6.17, 6.04 and 6.01, too spread out under the stability rule; finer
samples fall below the proxy. The data are compatible with sixth-order
truncation, but do not support an estimate under this protocol.

The smallest tested step is best **within the tested range** for every
one-sided curve. The central curves eventually become irregular as $h$
decreases. For example, on $f_1$, reducing $h$ from the $D_5$ minimum at
$2^{-9}$ to $2^{-20}$ increases its error from $6.44\times10^{-15}$ to
$1.49\times10^{-11}$, where all three central formulas give the same result.
Higher order yields lower measured minima on $f_1$–$f_3$, but does not
guarantee smaller error at a fixed step. The 13 zero samples on the logarithm
and 22 on the square root are matches to the rounded reference, not evidence
of exactness in real arithmetic.

### Error curves

The markers show the actual samples. Exact zeros remain in the CSV and leave
gaps in the lines on the log-log axes. The separate right-hand panel shows
theoretical slopes normalized at an arbitrary $h_*$ in the truncation regime:
with $E_*=C_T h_*^p$, the leading-term model gives $E/E_*=(h/h_*)^p$. These
dashed lines compare slopes without obscuring samples or implying error bounds.

![Error for sin(x²): central methods level off at small steps](plots/diff_f01.png)

![Error for cos(sin x): sixth order reaches its minimum at a coarser step than fourth order](plots/diff_f02.png)

![Error for exp(sin(cos x)): forward error is nonmonotone at coarse steps](plots/diff_f03.png)

![Error for ln(x+3): 13 zero samples omitted](plots/diff_f04.png)

![Error for sqrt(x+3): 22 zero samples omitted, leaving gaps](plots/diff_f05.png)

## Reproduce from the repository root

The published run used Python 3.12.3 and Matplotlib 3.11.2. Run the default sweep
and the targeted [artifact tests](test_differentiation_artifacts.py):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r Differentiation/requirements.txt pytest
MPLBACKEND=Agg .venv/bin/python -m Differentiation.main
MPLBACKEND=Agg .venv/bin/python -m pytest -q Differentiation/test_differentiation_artifacts.py
```

The [CLI](main.py) defines the samples and writes both CSVs to
`Differentiation/results/`; the [plotter](plotting.py) writes PNG and PDF
figures to `Differentiation/plots/`. PDFs are generated locally. To try another
evaluation point without replacing the published artifacts:

```bash
MPLBACKEND=Agg .venv/bin/python -m Differentiation.main --x0 2 --output-dir /tmp/diff-x2
```

The CLI rejects non-finite points, points whose widest stencil violates the
logarithm's domain, and points too large to resolve the finest step. Last-bit
errors and exact-zero counts can depend on the platform math library; the
reported minima and slope windows describe only this precision and grid.
