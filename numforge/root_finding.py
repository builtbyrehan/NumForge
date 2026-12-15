"""numforge.root_finding — Numerical root finding.

Methods:
  - bisection(f, a, b)                — guaranteed, linear convergence
  - newton_raphson(f, x0, fprime)     — quadratic (local)
  - secant(f, x0, x1)                 — superlinear (order ~1.618), no derivative
  - fixed_point(g, x0)                — linear, depends on g'(x*)

All return a Result dataclass for uniform diagnostics.
"""

from dataclasses import dataclass
from typing import Callable, List, Tuple, Optional
import numpy as np

from .core.stopping import StoppingCriteria, StopReason
from .core.validation import check_callable, check_interval, check_finite

__all__ = ["Result", "bisection", "newton_raphson", "secant", "fixed_point"]


@dataclass
class Result:
    root: float
    iterations: int
    converged: bool
    stop_reason: StopReason
    history: List[Tuple[float, float]]
    method: str

    @property
    def residual(self) -> float:
        if not self.history:
            return float("nan")
        return abs(self.history[-1][1])


# ---------------- Bisection (unchanged) ----------------
def bisection(f, a, b, crit=None):
    check_callable(f)
    a, b = check_interval(a, b)
    crit = crit or StoppingCriteria()
    fa, fb = float(f(a)), float(f(b))
    if fa == 0.0:
        return Result(a, 0, True, StopReason.RESIDUAL_TOL, [(a, fa)], "bisection")
    if fb == 0.0:
        return Result(b, 0, True, StopReason.RESIDUAL_TOL, [(b, fb)], "bisection")
    if fa * fb > 0:
        raise ValueError(
            f"f(a) and f(b) must have opposite signs: "
            f"f({a})={fa:.3e}, f({b})={fb:.3e}")
    history = [(a, fa), (b, fb)]
    for k in range(1, crit.max_iterations + 1):
        c = 0.5 * (a + b)
        fc = float(f(c))
        history.append((c, fc))
        if 0.5 * (b - a) <= crit.atol + crit.rtol * abs(c):
            return Result(c, k, True, StopReason.STEP_TOL, history, "bisection")
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return Result(0.5 * (a + b), crit.max_iterations, False, StopReason.MAX_ITER,
                  history, "bisection")


# ---------------- Newton-Raphson (unchanged) ----------------
def newton_raphson(f, x0, fprime=None, crit=None):
    check_callable(f)
    if fprime is not None:
        check_callable(fprime, "fprime")
    x = float(check_finite(x0, "x0"))
    crit = crit or StoppingCriteria()
    history = [(x, float(f(x)))]
    fx = history[-1][1]
    if abs(fx) <= crit.atol:
        return Result(x, 0, True, StopReason.RESIDUAL_TOL, history, "newton_raphson")
    for k in range(1, crit.max_iterations + 1):
        if fprime is not None:
            dfx = float(fprime(x))
        else:
            h = (np.finfo(float).eps ** (1.0 / 3.0)) * max(abs(x), 1.0)
            dfx = (f(x + h) - f(x - h)) / (2.0 * h)
        if abs(dfx) < 1e-15:
            raise ValueError(
                f"Newton: derivative vanishes at x={x:.6g}. "
                f"Choose a different initial guess or supply fprime.")
        x_new = x - fx / dfx
        if not np.isfinite(x_new):
            history.append((x_new, float("nan")))
            return Result(x_new, k, False, StopReason.MAX_ITER, history,
                          "newton_raphson")
        try:
            fx_new = float(f(x_new))
        except (OverflowError, FloatingPointError):
            history.append((x_new, float("nan")))
            return Result(x_new, k, False, StopReason.MAX_ITER, history,
                          "newton_raphson")
        history.append((x_new, fx_new))
        if abs(x_new - x) <= crit.atol + crit.rtol * abs(x_new):
            return Result(x_new, k, True, StopReason.STEP_TOL, history,
                          "newton_raphson")
        if abs(fx_new) <= crit.atol:
            return Result(x_new, k, True, StopReason.RESIDUAL_TOL, history,
                          "newton_raphson")
        x, fx = x_new, fx_new
    return Result(x, crit.max_iterations, False, StopReason.MAX_ITER, history,
                  "newton_raphson")


# ---------------- Secant ----------------
def secant(f, x0, x1, crit=None):
    """Secant root finder — no derivative required.

    x_{k+1} = x_k - f(x_k) * (x_k - x_{k-1}) / (f(x_k) - f(x_{k-1}))

    Convergence order is the golden ratio phi = (1 + sqrt(5)) / 2 ~ 1.618
    near a simple root, i.e. |e_{k+1}| ~ C * |e_k| * |e_{k-1}|.

    Parameters
    ----------
    f    : callable
    x0, x1 : float
        Two initial iterates. Should be reasonably close to a root and
        must not be equal (or give equal f values).
    crit : StoppingCriteria

    Raises
    ------
    ValueError
        If x0 == x1, or f(x_k) == f(x_{k-1}) at some iterate (division by zero).
    """
    check_callable(f)
    x0 = float(check_finite(x0, "x0"))
    x1 = float(check_finite(x1, "x1"))
    if x0 == x1:
        raise ValueError("Secant: initial iterates x0 and x1 must differ.")
    crit = crit or StoppingCriteria()

    f0, f1 = float(f(x0)), float(f(x1))
    history = [(x0, f0), (x1, f1)]

    if abs(f1) <= crit.atol:
        return Result(x1, 0, True, StopReason.RESIDUAL_TOL, history, "secant")

    for k in range(1, crit.max_iterations + 1):
        denom = f1 - f0
        if abs(denom) < 1e-30:
            raise ValueError(
                f"Secant: f(x_k) - f(x_{{k-1}}) = 0 at iter {k}; "
                f"division by zero. Choose different initial iterates.")
        x_new = x1 - f1 * (x1 - x0) / denom
        if not np.isfinite(x_new):
            history.append((x_new, float("nan")))
            return Result(x_new, k, False, StopReason.MAX_ITER, history, "secant")
        try:
            f_new = float(f(x_new))
        except (OverflowError, FloatingPointError):
            history.append((x_new, float("nan")))
            return Result(x_new, k, False, StopReason.MAX_ITER, history, "secant")
        history.append((x_new, f_new))

        if abs(x_new - x1) <= crit.atol + crit.rtol * abs(x_new):
            return Result(x_new, k, True, StopReason.STEP_TOL, history, "secant")
        if abs(f_new) <= crit.atol:
            return Result(x_new, k, True, StopReason.RESIDUAL_TOL, history, "secant")

        # shift
        x0, f0 = x1, f1
        x1, f1 = x_new, f_new

    return Result(x1, crit.max_iterations, False, StopReason.MAX_ITER, history,
                  "secant")


# ---------------- Fixed-Point Iteration ----------------
def fixed_point(g, x0, crit=None):
    """Fixed-point iteration solving g(x) = x.

    x_{k+1} = g(x_k)

    Convergence (Banach fixed-point theorem, 1D):
    If g is C^1 near x* and |g'(x*)| < 1, the iteration converges for
    any x0 in a neighborhood of x*, linearly with asymptotic rate
    |g'(x*)|. If |g'(x*)| >= 1, the iteration fails to converge.

    Newton's method is the special case g(x) = x - f(x)/f'(x), for which
    g'(x*) = 0 (hence quadratic convergence).

    Parameters
    ----------
    g : callable
        Iteration map. Fixed point satisfies g(x*) = x*.
    x0 : float
        Initial iterate.
    crit : StoppingCriteria

    Returns
    -------
    Result with method = "fixed_point".
    Stop criterion: combined step tolerance
        |x_{k+1} - x_k| <= atol + rtol*|x_{k+1}|.
    """
    check_callable(g)
    x = float(check_finite(x0, "x0"))
    crit = crit or StoppingCriteria()

    history = []

    DIVERGENCE_LIMIT = 1e100

    for k in range(crit.max_iterations):
        # --- evaluate g(x), guarding against overflow / inf / nan ---
        try:
            gx = float(g(x))
        except (OverflowError, FloatingPointError):
            history.append((x, float("inf")))
            return Result(float("inf"), k + 1, False, StopReason.MAX_ITER,
                          history, "fixed_point")

        # --- divergence guard ---
        if not np.isfinite(gx) or abs(gx) > DIVERGENCE_LIMIT:
            history.append((x, gx - x))
            return Result(gx, k + 1, False, StopReason.MAX_ITER,
                          history, "fixed_point")

        history.append((x, gx - x))

        if abs(gx - x) <= crit.atol + crit.rtol * abs(gx):
            return Result(gx, k + 1, True, StopReason.STEP_TOL,
                          history, "fixed_point")
        x = gx

    return Result(x, crit.max_iterations, False, StopReason.MAX_ITER,
                  history, "fixed_point")
