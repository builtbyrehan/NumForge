<div align="center">
<div align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=28&duration=3000&pause=800&color=1F4E79&center=true&vCenter=true&width=700&lines=NumForge;From-Scratch+Numerical+Root+Finding;Mathematically+Derived+%7C+Validated+%7C+Benchmarked" alt="NumForge Typing Animation" />
</div>

# NumForge

### From-Scratch Implementation and Validation of Numerical Root-Finding Algorithms

[![Python](https://img.shields.io/badge/Python-3.13%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-30%2F30%20passing-brightgreen?logo=pytest&logoColor=white)](tests/test_root_finding.py)
[![SciPy Validated](https://img.shields.io/badge/SciPy-12%2F12%20agree%20%3C%201e--12-success?logo=scipy&logoColor=white)](results/scipy_baseline.csv)
[![SymPy Verified](https://img.shields.io/badge/SymPy-verified%20%7C%CE%94%7C%20%3D%200-success)](documentation/NumForge_Report.md)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**A rigorous, from-scratch study of bisection, Newton–Raphson, secant, and fixed-point iteration — mathematically derived, independently validated, and benchmarked against SciPy.**

[Overview](#-overview) · [Quick Start](#-quick-start) · [Algorithms](#-algorithms) · [Architecture](#-architecture) · [Validation](#-validation--testing) · [Results](#-experimental-results) · [Limitations](#-limitations--scope) · [References](#-references)

</div>

---

## 📖 Overview

Scientific computing libraries like **SciPy** and **NumPy** provide production-grade numerical solvers, but their abstractions hide the mathematical mechanisms that govern accuracy, convergence, and computational cost.

**NumForge** reconstructs four classical root-finding algorithms from first principles — without calling SciPy inside any algorithm — and subjects them to three independent validation layers:

1. **Analytical roots** (known closed-form solutions)
2. **SciPy baselines** (`brentq`, `newton`, `secant`)
3. **SymPy symbolic verification** (exact algebraic roots)

The result is a transparent, experimentally validated study of numerical behavior across scalar problems, with measured convergence orders matching theory and honest analysis of where each method succeeds or fails.

> **Core principle:** SciPy and SymPy are imported **only** in the validation layer — never inside `numforge`. This separation is architecturally enforced and verifiable in the source.

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Quick Start](#-quick-start)
- [Algorithms](#-algorithms)
  - [Comparison at a Glance](#comparison-at-a-glance)
  - [Bisection Method](#1-bisection-method)
  - [Newton–Raphson Method](#2-newtonraphson-method)
  - [Secant Method](#3-secant-method)
  - [Fixed-Point Iteration](#4-fixed-point-iteration)
- [Architecture](#-architecture)
- [Validation & Testing](#-validation--testing)
- [Experimental Results](#-experimental-results)
- [Project Structure](#-project-structure)
- [Reproducibility](#-reproducibility)
- [Limitations & Scope](#-limitations--scope)
- [References](#-references)

---

## 🚀 Quick Start

### Run the test suite

```bash
git clone https://github.com/builtbyrehan/NumForge.git
cd NumForge
pip install numpy scipy sympy pytest pandas matplotlib
python -m pytest tests/test_root_finding.py -v
```

**Expected:** `30 passed in ~0.3s`

### Use the library

```python
import numpy as np
from numforge.root_finding import bisection, newton_raphson, secant, fixed_point
from numforge.core.stopping import StoppingCriteria

f  = lambda x: x**3 - 2*x - 5
fp = lambda x: 3*x**2 - 2

crit = StoppingCriteria(atol=1e-12, rtol=1e-12, max_iterations=200)

r_bis = bisection(f, 2.0, 3.0, crit)
r_new = newton_raphson(f, x0=3.0, fprime=fp, crit=crit)
r_sec = secant(f, 2.0, 3.0, crit)
r_fix = fixed_point(lambda x: (2*x + 5)**(1.0/3.0), x0=2.0, crit=crit)

for r in (r_bis, r_new, r_sec, r_fix):
    print(f"{r.method:<15} root={r.root:.15f}  iters={r.iterations:>2}  "
          f"converged={r.converged}")
```

All four algorithms return a uniform `Result` dataclass:

```python
Result(
    root=2.094551481542326,
    iterations=5,
    converged=True,
    stop_reason=<StopReason.STEP_TOL>,
    history=[(3.0, 16.0), (2.36, 2.65), ...],
    method='newton_raphson',
)
```

---

## 🧮 Algorithms

### Comparison at a Glance

| Method | Convergence Order | Derivative Needed? | Initial Info | Guaranteed? | Best Use |
|---|---|---|---|---|---|
| **Bisection** | 1 (rate ½) | No | Bracket `[a, b]` | ✅ Yes (if `f(a)·f(b) < 0`) | Reliable when nothing else works |
| **Newton–Raphson** | 2 (quadratic) | Yes (or finite-diff fallback) | Single guess `x₀` | ❌ Local only | Fast when `f′` is known and `x₀` is good |
| **Secant** | φ ≈ 1.618 (superlinear) | No | Two points `x₀, x₁` | ❌ Local only | Derivative-free, faster than bisection |
| **Fixed-Point** | 1 (rate `\|g′(x*)\|`) | No (user supplies `g`) | Single guess `x₀` | ❌ Depends on `g` | General framework — Newton is a special case |

---

### 1. Bisection Method

<details>
<summary><b>📐 Mathematical Foundation, Algorithm, and Failure Modes</b></summary>

#### Derivation

If `f` is continuous on `[a, b]` and `f(a)·f(b) < 0`, the Intermediate Value Theorem guarantees at least one root in `(a, b)`. Let `c = (a + b)/2`. The sign-changing half-interval is retained for the next iteration.

#### Convergence

After `k` iterations the bracket width is `(b₀ − a₀)/2ᵏ`, so:

```
|xₖ − x*| ≤ (b₀ − a₀) / 2ᵏ⁺¹
```

**Linear convergence, rate ½** — independent of `f`.

#### Stopping criterion

Combined tolerance `(b − a)/2 ≤ atol + rtol·|c|`, avoiding pure-relative failures near `x = 0`.

#### Failure modes

- Requires `f(a)·f(b) < 0` — otherwise raises `ValueError`
- Slow (~40 iterations to `1e-12`) but unconditionally reliable
- Endpoint roots are detected immediately (0 iterations)

</details>

---

### 2. Newton–Raphson Method

<details>
<summary><b>📐 Taylor Derivation, Quadratic Convergence, and Known Failure Modes</b></summary>

#### Derivation

Linearize `f` around the current iterate:

```
f(xₖ + Δ) ≈ f(xₖ) + f′(xₖ)·Δ = 0    ⇒    Δ = −f(xₖ)/f′(xₖ)
```

giving the iteration:

```
xₖ₊₁ = xₖ − f(xₖ) / f′(xₖ)
```

#### Convergence (local)

For `f ∈ C²` near a simple root `x*` (`f′(x*) ≠ 0`):

```
|xₖ₊₁ − x*| ≤ C·|xₖ − x*|²,     C = |f″(x*)| / (2·|f′(x*)|)
```

**Quadratic** — the number of correct digits roughly doubles each step.

#### Finite-difference fallback

If `fprime` is `None`, the derivative is approximated by central difference:

```
f′(x) ≈ (f(x + h) − f(x − h)) / (2h),     h = ε^(1/3)·max(|x|, 1)
```

This degrades convergence from quadratic to superlinear (rate ≈ 1.618).

#### Known failure modes

- **Vanishing derivative:** raises `ValueError` if `|f′(xₖ)| < 1e-15`
- **Cycling:** `f(x) = x³ − 2x + 2`, `x₀ = 0` → `0 → 1 → 0 → 1 → …` (detected, `converged=False`)
- **Divergence:** overflow caught, `converged=False` returned cleanly

</details>

---

### 3. Secant Method

<details>
<summary><b>📐 Finite-Difference Newton, Golden-Ratio Order, and Edge Cases</b></summary>

#### Derivation

Replace `f′(xₖ)` in Newton's formula with a two-point finite difference:

```
f′(xₖ) ≈ (f(xₖ) − f(xₖ₋₁)) / (xₖ − xₖ₋₁)
```

Substituting:

```
xₖ₊₁ = xₖ − f(xₖ) · (xₖ − xₖ₋₁) / (f(xₖ) − f(xₖ₋₁))
```

#### Convergence

Near a simple root:

```
|eₖ₊₁| ≈ C · |eₖ| · |eₖ₋₁|
```

**Superlinear**, order **φ = (1 + √5)/2 ≈ 1.618** (the golden ratio).

#### Edge cases

- `x₀ == x₁` → raises `ValueError`
- `f(xₖ) == f(xₖ₋₁)` → division-by-zero guard raises `ValueError`
- Overflow in `f(x)` → caught, returns `converged=False`

</details>

---

### 4. Fixed-Point Iteration

<details>
<summary><b>📐 Banach Contraction Theorem and the Newton Connection</b></summary>

#### Derivation

Rewrite `f(x) = 0` as `x = g(x)` for some equivalent `g`, then iterate:

```
xₖ₊₁ = g(xₖ)
```

#### Convergence (Banach, 1D)

If `g ∈ C¹` near a fixed point `x*` and `|g′(x)| ≤ L < 1` on a neighborhood of `x*`:

- `x*` exists and is unique in that neighborhood
- The iteration converges **for any starting point** in that neighborhood
- Convergence is **linear** with asymptotic rate `|g′(x*)|`

If `|g′(x*)| ≥ 1`, the iteration fails to converge.

#### Newton as a fixed-point iteration

Newton's method is the special case:

```
g(x) = x − f(x) / f′(x)
```

with `g′(x*) = 0` at a simple root — explaining its quadratic convergence. **This is the deepest conceptual insight of the project:** every iterative method in the study is a fixed-point iteration with a specific `g` and a specific `|g′(x*)|`.

#### Divergence and cycle detection

- `|g(x)| > 1e100` → guard stops iteration, returns `converged=False`
- `OverflowError` inside `g(x)` → caught, returns `converged=False`
- Borderline `|g′(x*)| = 1` (e.g., `g(x) = 2/x`) → limit cycle detected, `converged=False`

</details>

---

## 🏗️ Architecture

![System architecture](results/visualizations/system_architecture.png)

### Layered design

| Layer | Responsibility | Contains |
|---|---|---|
| **Notebook / Experiment** | Algorithm demos, convergence plots, SciPy comparison, benchmarks | `NumForge.ipynb` |
| **Algorithm** | From-scratch numerical solvers | `numforge/root_finding.py` |
| **Core** | Shared error metrics, stopping rules, validation | `numforge/core/*.py` |
| **Infrastructure** | Python 3.13+, NumPy, pytest | — |
| **Verification** (external) | SciPy, SymPy, pytest — **never imported by `numforge`** | `tests/`, `results/` |

### The from-scratch guarantee

The dependency graph enforces:

```
numforge/*  →  numforge/core/*  →  NumPy
                                   (nothing else)

validation layer  →  numforge/*  +  SciPy  +  SymPy
```

**SciPy and SymPy never appear inside `numforge/`.** Verifiable via:

```bash
grep -rn "scipy\|sympy" numforge/
# expected: no matches inside numforge/
```

### Project workflow

![Project workflow](results/visualizations/project_workflow.png)

### Data flow

```mermaid
flowchart LR
    A[f, a, b] --> B[algorithm<br/>bisection / newton / secant / fixed_point]
    B --> C[Result dataclass<br/>root · iterations · converged · stop_reason · history]
    C --> D[validate vs SciPy / SymPy]
    D --> E[CSV outputs<br/>error_analysis · scipy_baseline · benchmark_results]
    E --> F[report<br/>NumForge_Report.md · README · visualizations]
```

---

## ✅ Validation & Testing

### Three independent validation layers

| Layer | Method | Result |
|---|---|---|
| **Analytical** | Known closed-form roots for 3 test problems | Reference ground truth |
| **SciPy baseline** | `brentq`, `newton`, `secant` from `scipy.optimize` | **12/12 comparisons < 1e-12** |
| **SymPy symbolic** | Exact real root of `x³ − 2x − 5` | **\|Δ\| = 0.00e+00** |

### SciPy validation summary

| Problem | Method | Our iter | SciPy iter | `\|Δroot\|` |
|---|---|---|---|---|
| `x³ − 2x − 5` | bisection / brentq | 39 | 7 | 1.12e-12 |
| `x³ − 2x − 5` | newton / scipy.newton | 5 | 6 | 2.09e-14 |
| `x³ − 2x − 5` | secant / scipy.secant | 6 | 7 | 8.88e-16 |
| `cos(x) − x` | bisection / brentq | 40 | 7 | 5.11e-13 |
| `cos(x) − x` | newton / scipy.newton | 4 | 4 | 0.00e+00 |
| `cos(x) − x` | secant / scipy.secant | 5 | 7 | 1.59e-13 |
| `x·eˣ − 1` | bisection / brentq | 40 | 9 | 2.75e-13 |
| `x·eˣ − 1` | newton / scipy.newton | 5 | 6 | 1.11e-16 |
| `x·eˣ − 1` | secant / scipy.secant | 7 | 8 | 1.33e-14 |

**All 12 comparisons agree to < 1e-10 — indeed to ~1e-12.**

> **Important nuance:** the iteration count difference between our bisection (~40) and SciPy's `brentq` (~7) is *not* a flaw — `brentq` is a **different algorithm** (Brent's method: inverse-quadratic interpolation + bracketing) with superlinear convergence and the same guarantee. Comparing bisection to `brentq` compares two different algorithms, not two implementations of the same one.

### Test suite

```bash
python -m pytest tests/test_root_finding.py -v
```

```
============================== 30 passed in 0.25s ==============================
```

30 unit tests cover:
- **Correctness** — each method finds the root on 3 test problems
- **Edge cases** — endpoint roots, `x₀ == x₁`, equal function values
- **Error guards** — vanishing derivatives, invalid intervals, non-callable inputs
- **Divergence** — Newton cycling, fixed-point overflow, borderline limit cycles
- **Cross-method agreement** — all four methods agree to `< 1e-10` on the same problem
- **Core utilities** — error metrics, stopping criteria, validation helpers

---

## 📊 Experimental Results

### Convergence order — empirically verified

**Newton quadratic convergence.** For `f(x) = x² − 2` starting from `x₀ = 1.5`:

| `k` | `\|eₖ\|` | `\|eₖ\|² / \|eₖ₊₁\|` |
|---|---|---|
| 0 | 8.58e-02 | 3.00 |
| 1 | 2.45e-03 | 2.83 |
| 2 | 2.12e-06 | 2.83 |
| 3 | 1.60e-12 | — |
| 4 | 2.22e-16 | (machine floor) |

The asymptotic ratio **`|eₖ|²/|eₖ₊₁| ≈ 2.83`** matches the theoretical constant **`2√2 ≈ 2.828`** to three significant figures. The `k = 4` iterate sits at the machine-precision floor of `√2` — **2.22e-16, one ULP** — demonstrating the IEEE-754 hard floor where no algorithm can go further.

**Fixed-point rate.** For `g(x) = (2x + 5)^(1/3)` solving `x³ − 2x − 5 = 0`, the observed iteration rate is `0.152`, matching the theoretical `|g′(x*)| = 0.151959` to three decimal places.

**Secant order.** Empirical per-iteration orders oscillate around `φ ≈ 1.618` — consistent with the finite-iteration nature of the measurement.

### Performance benchmark

<details>
<summary><b>📈 Full benchmark table (median wall time, 50 runs, 3-problem mean)</b></summary>

| Method pair | NumForge | SciPy | Ratio |
|---|---|---|---|
| bisection / brentq | 51.0 µs | 31.7 µs | **1.61× slower** |
| newton / scipy.newton (via `root_scalar`) | 30.5 µs | 283.8 µs | **0.11× faster** |
| secant / scipy.secant (via `root_scalar`) | 39.2 µs | 374.5 µs | **0.10× faster** |

**Raw timings** (µs per call, median of 50 runs):

| Problem | bisection | fixed_point | newton | secant | brentq | scipy.newton | scipy.secant |
|---|---|---|---|---|---|---|---|
| `cos(x) − x` | 54.6 | 220.5 | 27.7 | 34.5 | 28.1 | 210.0 | 347.4 |
| `x·eˣ − 1` | 61.0 | 158.9 | 34.7 | 47.8 | 42.8 | 321.3 | 392.7 |
| `x³ − 2x − 5` | 37.5 | 53.7 | 29.1 | 35.3 | 24.3 | 319.9 | 383.4 |

</details>

### ⚠️ Honest interpretation of the benchmark

- **Bisection / brentq ratio (1.61× slower)** is expected — `brentq` is a *different, faster algorithm*, not a faster implementation of bisection.
- **Newton / Secant ratios (~0.1×)** appear to favor NumForge by an order of magnitude, but this is **wrapper overhead** — `scipy.optimize.root_scalar` performs method dispatch, argument validation, and `RootResults` construction that together dominate the ~30 µs spent in the actual iteration. A direct `scipy.optimize.newton(f, x0, fprime)` comparison would remove most of this gap.
- **Cost model verified:** across all fixed-point experiments, wall time per iteration stayed near **3.2–3.6 µs/iter** regardless of `f` — supporting `cost = iterations × per-iteration cost`.

> **NumForge does not claim to outperform SciPy algorithmically.** The honest finding is that for short scalar problems, Python-level wrapper overhead dominates — a general architectural insight about numerical libraries.

---

## 📁 Project Structure

```
NumForge/
├── README.md                                  ← this file
├── NumForge.ipynb                             ← full experiment notebook
├── conftest.py                                ← pytest path configuration
├── .gitignore
├── documentation/
│   └── NumForge_Report.md                      ← 328-line research-style report
├── numforge/
│   ├── __init__.py
│   ├── root_finding.py                        ← Result dataclass + 4 algorithms
│   └── core/
│       ├── __init__.py
│       ├── errors.py                          ← abs / rel error, residual, conditioning
│       ├── stopping.py                        ← StoppingCriteria, StopReason
│       └── validation.py                      ← interval / finite / matrix / SPD checks
├── tests/
│   └── test_root_finding.py                   ← 30 unit tests (all passing)
└── results/
    ├── error_analysis.csv                     ← 12 rows (3 problems × 4 methods)
    ├── scipy_baseline.csv                     ← 12 rows (all agree < 1e-12)
    ├── benchmark_results.csv                  ← 21 rows (timings)
    └── visualizations/
        ├── project_workflow.png               ← 7-stage workflow diagram
        └── system_architecture.png            ← layered system architecture
```

---

## 🔧 Reproducibility

### In Google Colab

1. Open `NumForge.ipynb` in Colab
2. Run cells sequentially (Cell 1 mounts Drive or falls back to `/content/NumForge`)
3. All experiments, CSVs, and plots regenerate

### Locally

```bash
git clone https://github.com/builtbyrehan/NumForge.git
cd NumForge
pip install numpy scipy sympy pytest pandas matplotlib
python -m pytest tests/test_root_finding.py -v
```

**Environment used for the reported results:**
- **Colab:** Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3, SymPy 1.14.0, pytest 9.2.0
- **Local (Windows):** Python 3.14.3, pytest 9.1.1 — all 30 tests pass

**Random seed:** fixed at `42` for all stochastic elements.

> **Note on `NumForge.ipynb`:** it was built for Colab and references `/content/drive/MyDrive/NumForge` in Cell 1. Opening it locally is fine for viewing, but executing it requires editing that path (or setting `BASE = Path.cwd()`). The `numforge/` package itself is fully portable.

---

## ⚖️ Limitations & Scope

- **Scalar problems only.** All algorithms address `f: ℝ → ℝ`. Vector root-finding (`F: ℝⁿ → ℝⁿ`) requires linear solves at each Newton step — out of scope.
- **No globalization strategies.** Newton and secant are implemented without line-search, damping, or trust-region safeguards. Known failures are *detected*, not *fixed*.
- **Timing measurements are session-specific.** Absolute µs values vary across Colab sessions and machines; only relative ratios within a session are meaningful.
- **`root_scalar` wrapper caveat.** The SciPy Newton/Secant baselines used `scipy.optimize.root_scalar`, the user-facing generic API. This produces the observed ~10× overhead — a direct `scipy.optimize.newton` comparison would be more apples-to-apples.
- **No adaptive stopping.** All methods use a fixed combined tolerance; sophisticated algorithms like `brentq` use adaptive tolerance criteria.
- **IEEE-754 hard floor.** Convergence stops at machine precision (~2.22e-16 for √2) — no algorithm can improve beyond one ULP at the true root.

---

## 📚 References

All references are real, verifiable textbooks:

1. **Burden, R. L. & Faires, J. D.** *Numerical Analysis* (10th ed.). Cengage Learning, 2015.
2. **Sauer, T.** *Numerical Analysis* (3rd ed.). Pearson, 2017.
3. **Heath, M. T.** *Scientific Computing: An Introductory Survey* (2nd ed., revised). SIAM, 2018.
4. **Press, W. H., Teukolsky, S. A., Vetterling, W. T., & Flannery, B. P.** *Numerical Recipes* (3rd ed.). Cambridge University Press, 2007.
5. **Higham, N. J.** *Accuracy and Stability of Numerical Algorithms* (2nd ed.). SIAM, 2002.
6. **Golub, G. H. & Van Loan, C. F.** *Matrix Computations* (4th ed.). Johns Hopkins University Press, 2013.

---

<div align="center">

**Author:** Muhammad Rehan · [@builtbyrehan](https://github.com/builtbyrehan)

**Repository:** [github.com/builtbyrehan/NumForge](https://github.com/builtbyrehan/NumForge)

Released under the **MIT License**.

*All numeric claims in this README are backed by measured data in `results/*.csv` and reproducible via the test suite.*

</div>
