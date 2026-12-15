# NumForge — Numerical Root Finding (Module 1)

A validated study of four classical numerical root-finding algorithms
implemented from scratch in Python.

## Quick start

    python -m pytest tests/test_root_finding.py -v

## Contents

- numforge/core/          — shared error metrics, stopping criteria, validation
- numforge/root_finding.py — bisection, Newton, secant, fixed-point
- tests/test_root_finding.py — 30 unit tests (all passing)
- results/error_analysis.csv  — per-method accuracy comparison
- results/scipy_baseline.csv  — SciPy validation (12 comparisons, all PASS)
- results/benchmark_results.csv — wall-clock timings
- documentation/Module1_Report.md — full project report

## Key findings

- All four methods validated against SciPy; roots agree to < 1e-12.
- Convergence orders confirmed empirically: bisection (linear), fixed-point
  (rate |g'(x*)|), secant (phi ~ 1.618), Newton (quadratic — error-squaring
  constant matches theoretical 2*sqrt(2) ~ 2.828 to 3 sig figs).
- For short scalar problems, wrapper overhead dominates: our minimal Newton
  runs ~10x faster than scipy.optimize.root_scalar(method="newton").

## Limitations

Scalar problems only. No vector root-finding, no globalization strategies
(line-search/trust-region). Timing measurements are session-specific;
relative ratios are meaningful, absolute microseconds are not.

## Full report

See documentation/Module1_Report.md.
