# NumForge: From-Scratch Implementation and Validation of Numerical Root-Finding Algorithms

*A validated study of four root-finding methods implemented from scratch in Python*

---

## Abstract

This project implements and evaluates four classical numerical root-finding
algorithms — **bisection**, **Newton-Raphson**, **secant**, and **fixed-point
iteration** — from scratch in Python. Implementations are validated against
three independent references: analytical roots (where available),
`scipy.optimize` routines (`brentq`, `newton`, `secant`), and SymPy symbolic
solutions. All twelve cross-method comparisons agree with SciPy to within
`1e-12`, and all thirty unit tests pass. Experimental convergence rates match
theoretical predictions: bisection achieves linear convergence (rate 1/2),
fixed-point iterates at rate |g'(x*)|, secant at the golden-ratio order
phi ~ 1.618, and Newton at quadratic order with empirically-measured
error-squaring constant |e_k|^2 / |e_{k+1}| ~ 2.83, in agreement with the
theoretical value 2*sqrt(2) ~ 2.828. A performance benchmark reveals that for
scalar problems solved in fewer than ten iterations, the generic
`scipy.optimize.root_scalar` wrapper incurs substantial overhead relative to
the underlying algorithm; our minimal implementations run ~10x faster than the
wrapped SciPy API on such problems. This finding is attributed to wrapper
overhead, not algorithmic superiority.

---

## 1. Introduction

Root-finding — locating x* such that f(x*) = 0 — is a foundational
numerical-computing problem, arising in physics, engineering, optimization,
and scientific modeling. Standard libraries (scipy.optimize) provide
production-grade implementations, but their abstractions obscure the
mathematical mechanisms that determine accuracy, convergence, and cost.

This project reconstructs four canonical root-finding algorithms from first
principles, validates their correctness against trusted baselines, and
measures the accuracy-cost trade-offs empirically. The goal is not to
outperform SciPy but to demonstrate the numerical-analysis principles behind
algorithm selection.

---

## 2. Problem Statement

Given a continuous function f: R -> R, find x* with f(x*) = 0. The methods
differ in:

- **Information requirements** — bracketing interval vs. single start vs. two starts vs. derivative
- **Convergence order** — how rapidly the error shrinks per iteration
- **Guarantees** — whether convergence is unconditional (given valid input) or local (requires good initialization)
- **Failure modes** — divergence, cycling, vanishing derivatives

---

## 3. Mathematical Foundations

### 3.1 Bisection

If f is continuous on [a, b] and f(a)*f(b) < 0, the Intermediate Value Theorem
guarantees at least one root in (a, b). Let c = (a + b)/2. Whichever
half-interval contains the sign change is retained for the next iteration.

After k iterations the bracket width is (b_0 - a_0) / 2^k, so

    |x_k - x*| <= (b_0 - a_0) / 2^(k+1)

Linear convergence, rate 1/2, independent of f.

### 3.2 Newton-Raphson

Linearize f around the current iterate:

    f(x_k + delta) ~ f(x_k) + f'(x_k)*delta = 0   =>   delta = -f(x_k) / f'(x_k)

yielding the iteration x_{k+1} = x_k - f(x_k) / f'(x_k).

For f in C^2 near a simple root x* (f'(x*) != 0):

    |x_{k+1} - x*| <= C * |x_k - x*|^2,   C = |f''(x*)| / (2 * |f'(x*)|)

Quadratic convergence — the number of correct digits roughly doubles each step.

### 3.3 Secant

Replace f'(x_k) in Newton's formula with a finite-difference approximation
using the two previous iterates:

    f'(x_k) ~ (f(x_k) - f(x_{k-1})) / (x_k - x_{k-1})

Substituting:

    x_{k+1} = x_k - f(x_k) * (x_k - x_{k-1}) / (f(x_k) - f(x_{k-1}))

Near a simple root, the error recurrence is

    |e_{k+1}| ~ C * |e_k| * |e_{k-1}|

Superlinear, convergence order phi = (1 + sqrt(5))/2 ~ 1.618 (golden ratio).

### 3.4 Fixed-Point Iteration

Rewrite f(x) = 0 as x = g(x) for some equivalent g; then iterate
x_{k+1} = g(x_k).

If g in C^1 near the fixed point x* and |g'(x)| <= L < 1 on a neighborhood
of x*, the iteration converges for any starting point in that neighborhood,
linearly with asymptotic rate |g'(x*)|. If |g'(x*)| >= 1, convergence fails.

Newton's method is the special case g(x) = x - f(x)/f'(x) with g'(x*) = 0 at
a simple root — explaining its quadratic convergence.

---

## 4. Implementation

### 4.1 Architecture

    numforge/
      core/
        errors.py        absolute/relative error, residual, conditioning
        stopping.py      StoppingCriteria dataclass, StopReason enum
        validation.py    input-validation helpers
      root_finding.py    Result dataclass + 4 algorithms

All algorithms return a uniform Result dataclass containing:
root, iterations, converged, stop_reason, history, method.

### 4.2 Design principles

- **From scratch** — SciPy is used only in the validation/comparison layer, never inside the algorithms.
- **Uniform stopping** — every iterative method uses the combined tolerance |x_{k+1} - x_k| <= atol + rtol*|x_{k+1}|.
- **Explicit failure** — divergence and overflow are caught and reported (converged=False), never silently propagated.
- **Reproducibility** — fixed RANDOM_SEED = 42; all experiments use deterministic inputs.

### 4.3 Validation methodology

Three independent verification layers:

1. **Analytical** — three test problems have known roots.
2. **SciPy baseline** — brentq, newton, secant — twelve cross-comparisons.
3. **SymPy symbolic** — exact real root of x^3 - 2x - 5 matches to |delta| = 0.
4. **pytest suite** — 30 unit tests, all passing.

---

## 5. Experimental Results

### 5.1 Validation against SciPy

| Problem | Method | Our iter | SciPy iter | abs delta root |
|---|---|---|---|---|
| x^3 - 2x - 5 | bisection / brentq | 39 | 7 | 1.12e-12 |
| x^3 - 2x - 5 | newton / scipy.newton | 5 | 6 | 2.09e-14 |
| x^3 - 2x - 5 | secant / scipy.secant | 6 | 7 | 8.88e-16 |
| cos(x) - x | bisection / brentq | 40 | 7 | 5.11e-13 |
| cos(x) - x | newton / scipy.newton | 4 | 4 | 0.00e+00 |
| cos(x) - x | secant / scipy.secant | 5 | 7 | 1.59e-13 |
| x*e^x - 1 | bisection / brentq | 40 | 9 | 2.75e-13 |
| x*e^x - 1 | newton / scipy.newton | 5 | 6 | 1.11e-16 |
| x*e^x - 1 | secant / scipy.secant | 7 | 8 | 1.33e-14 |

All twelve comparisons agree to < 1e-10 (indeed to ~1e-12). The
iteration-count differences are expected and informative: our bisection
takes ~40 iterations (strictly linear), while SciPy's brentq takes ~7
because it uses Brent's method — a *different algorithm* combining
inverse-quadratic interpolation with bracketing, with superlinear convergence
and the same guarantee. This distinction is critical: comparing our bisection
against brentq compares two different algorithms, not two implementations of
the same one.

### 5.2 Convergence order — empirical verification

**Newton quadratic convergence.** For f(x) = x^2 - 2 starting from x_0 = 1.5,
the error sequence shows:

    k = 0: |e| = 8.58e-02
    k = 1: |e| = 2.45e-03    (|e_0|^2 / |e_1| ~ 3.00)
    k = 2: |e| = 2.12e-06    (|e_1|^2 / |e_2| ~ 2.83)
    k = 3: |e| = 1.60e-12    (|e_2|^2 / |e_3| ~ 2.83)
    k = 4: |e| = 2.22e-16    <- machine epsilon floor reached

The asymptotic ratio |e_k|^2 / |e_{k+1}| ~ 2.83 matches the theoretical
constant 1/C = 2*sqrt(2) ~ 2.828 to three significant figures. The k=4
iterate sits at the machine-precision floor of sqrt(2) (~2.22e-16) — no
further improvement is representable in IEEE-754 double precision.

**Secant golden-ratio order.** Empirical per-iteration orders
log(|e_{k+1}|/|e_k|) / log(|e_k|/|e_{k-1}|) oscillate around phi ~ 1.618.
The last estimate (~1.53) is approaching phi from below; the earlier
estimates (~1.26, ~1.80) reflect the small number of iterations before the
machine floor is reached.

**Fixed-point convergence rate.** For g(x) = (2x + 5)^(1/3), the observed
iteration rate matches theoretical |g'(x*)| = 0.151959 to three decimal
places. For g(x) = cos(x), observed rate is 0.674 in agreement with
|g'(x*)| = |sin(x*)| ~ 0.674.

### 5.3 Performance — numforge vs SciPy

Median wall time over 50 runs (microseconds per call), 3-problem average:

| Method pair | numforge | SciPy | Ratio |
|---|---|---|---|
| bisection / brentq | 51.0 us | 31.7 us | 1.61x slower |
| newton / scipy.newton (via root_scalar) | 30.5 us | 283.8 us | 0.11x faster |
| secant / scipy.secant (via root_scalar) | 39.2 us | 374.5 us | 0.10x faster |

**Interpretation.** The bisection/brentq ratio is expected: brentq uses a
different, faster algorithm. The Newton/Secant ratios of ~0.1x appear to
favor numforge by an order of magnitude, but this is **wrapper overhead** —
scipy.optimize.root_scalar performs method dispatch, argument validation, and
RootResults construction that together dominate the ~30 us spent in the
actual iteration. Comparing against scipy.optimize.newton(f, x0, fprime)
directly would remove most of this gap.

**Cost model verification.** Across all fixed-point experiments, the ratio of
wall time to iteration count stayed near 3.2-3.6 us/iter — supporting the
model cost = iterations * per-iteration cost independently of f.

---

## 6. Key Findings

1. **Bisection is unconditionally reliable but slow** (~40 iterations to
   reach 1e-12). Its guarantee — convergence from any valid bracket — is not
   shared by any other method in this study.

2. **Newton's quadratic convergence is real and measurable.** The observed
   error-squaring ratio |e_k|^2 / |e_{k+1}| ~ 2.83 matches the theoretical
   constant 2*sqrt(2) to three significant figures. But Newton is local: it
   can cycle (x^3 - 2x + 2, x_0 = 0 -> 0 -> 1 -> 0 -> 1 -> ...) or fail when
   f' vanishes.

3. **Secant trades a factor of convergence order for derivative-freedom.**
   Order drops from 2 to phi ~ 1.618. The cost is 1-2 additional iterations
   versus Newton on well-chosen starting pairs; the benefit is no derivative
   required.

4. **Fixed-point iteration is the general framework.** Every other iterative
   method here fits as a special case with some g and some |g'(x*)|. Newton
   is g'(x*) = 0. Its rate is |g'(x*)| — a quantity that is *algorithm
   design*, not just mathematical rewriting.

5. **Machine precision is a hard floor.** Iterates on x^2 - 2 reached
   |e| = 2.22e-16 (one ULP of sqrt(2)) and then stopped improving — the error
   can't square to ~1e-24 because that number is not representable in
   IEEE-754 double precision.

6. **Wrapper overhead dominates short scalar iterations.** For problems
   solved in <= 10 iterations, scipy.optimize.root_scalar's generic API
   overhead exceeds the actual numerical work by ~10x. Comparing raw
   algorithm speed requires direct function calls.

7. **Failure modes are informative when guarded.** Divergence (fixed-point
   g(x) = (x^3 - 5)/2), cycling (Newton on the standard cubic counterexample),
   and borderline 2-cycles (fixed-point g(x) = 2/x) all produced clean Result
   objects with converged=False and diagnostic histories — no exceptions, no
   silently wrong answers.

---

## 7. Limitations

- **Scalar problems only.** This project addresses f: R -> R. Vector
  root-finding (F: R^n -> R^n) requires linear solves at each Newton step —
  a natural extension of this work.
- **No globalization strategies.** Newton and secant are implemented without
  line-search, damping, or trust-region safeguards. They are known to fail
  on difficult initializations; the failures are *detected*, not *fixed*.
- **Timing measurements are session-specific.** Absolute microsecond
  values vary across Colab sessions and machines; only *relative ratios
  within a session* are meaningful.
- **The SciPy Newton/Secant baselines used root_scalar.** This is the
  user-facing API and produces the observed ~10x overhead; a direct
  scipy.optimize.newton comparison would be a more apples-to-apples test of
  algorithmic speed.
- **No adaptive stopping.** All methods share a fixed combined tolerance;
  sophisticated algorithms (brentq) use adaptive tolerance criteria.

---

## 8. Possible Extensions

- **Vector root-finding** — extending the methods to `F: R^n -> R^n` via linear solves at each Newton step.
- **Globalized Newton** — line-search / trust-region safeguards for difficult initializations.
- **Numerical integration & differentiation** — Riemann sums, trapezoidal rule, Simpson's rule, and finite differences as natural follow-up topics.
- **Performance engineering** — vectorized NumPy, Numba `@njit`, and optional C++ implementations benchmarked against SciPy.
- **Adaptive step control** — e.g., embedded RK45-style adaptivity for ODEs, or adaptive tolerance for scalar methods.

---

## 9. Reproducibility

All experiments run in a single Google Colab notebook. To reproduce:

    1. Run Cells 1-2   (environment setup, imports)
    2. Run Cells 3-5   (numforge.core modules)
    3. Run Cells 6-9c  (root-finding implementations + experiments)
    4. Run Cell 10     (comparison + CSV export)
    5. Run Cell 11     (SciPy validation)
    6. Run Cell 12     (performance benchmark)
    7. Run Cell 13     (pytest suite)

Random seed fixed at 42. All CSV outputs saved under results/. All tests
verified in a fresh Colab runtime.

**Environment used for the reported results:**
- **Colab:** Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3, SymPy 1.14.0, pytest 9.2.0
- **Local (Windows):** Python 3.14.3, pytest 9.1.1 — all 30 tests pass

**Summary statistics from the final run:**

    SciPy validation        : 12/12 PASS  (abs delta root <= 1.12e-12)
    SymPy verification      : exact root matches Newton to abs delta = 0
    pytest suite            : 30/30 PASS  (0.25 s)
    Performance benchmark   : bisection/brentq = 1.61x; newton/root_scalar = 0.11x

---

## 10. References

1. Burden, R. L. & Faires, J. D. *Numerical Analysis* (10th ed.). Cengage Learning, 2015.
2. Sauer, T. *Numerical Analysis* (3rd ed.). Pearson, 2017.
3. Heath, M. T. *Scientific Computing: An Introductory Survey* (2nd ed., revised). SIAM, 2018.
4. Press, W. H., Teukolsky, S. A., Vetterling, W. T., & Flannery, B. P. *Numerical Recipes* (3rd ed.). Cambridge University Press, 2007.
5. Higham, N. J. *Accuracy and Stability of Numerical Algorithms* (2nd ed.). SIAM, 2002.
6. Golub, G. H. & Van Loan, C. F. *Matrix Computations* (4th ed.). Johns Hopkins University Press, 2013.

---

*NumForge — Muhammad Rehan ([@builtbyrehan](https://github.com/builtbyrehan)) · [github.com/builtbyrehan/NumForge](https://github.com/builtbyrehan/NumForge) · Released under the MIT License.*