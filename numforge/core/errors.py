"""numforge.core.errors — Numerical error metrics.

Diagnostics used across NumForge modules to quantify the accuracy of
custom implementations against analytical or reference solutions.

Error definitions
-----------------
Absolute error:      |x_true - x_approx|
Relative error:      |x_true - x_approx| / |x_true|       (|x_true| > eps)
Residual norm:       ||A x - b||
Relative residual:   ||A x - b|| / ||b||
Condition number:    kappa(A) = ||A|| * ||A^{-1}||
"""

import numpy as np


__all__ = [
    "absolute_error",
    "relative_error",
    "residual_norm",
    "relative_residual",
    "condition_number",
]


def absolute_error(approx, true):
    """Absolute error |true - approx|. Scalar or element-wise array."""
    return np.abs(np.asarray(true) - np.asarray(approx))


def relative_error(approx, true, eps=1e-12, near_zero="abs"):
    """Relative error |true - approx| / |true|.

    Parameters
    ----------
    approx, true : scalar or array_like
    eps : float, default 1e-12
        Threshold below which |true| is treated as zero, since the
        relative error is ill-defined there.
    near_zero : {"abs", "nan", "raise"}, default "abs"
        Handling when |true| <= eps:
          - "abs":   return absolute error
          - "nan":   return NaN
          - "raise": raise ValueError
    """
    approx = np.asarray(approx, dtype=float)
    true = np.asarray(true, dtype=float)
    abs_err = np.abs(true - approx)

    if near_zero not in ("abs", "nan", "raise"):
        raise ValueError(f"near_zero must be 'abs'|'nan'|'raise', got {near_zero!r}")

    small = np.abs(true) <= eps
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = abs_err / np.abs(true)

    if np.any(small):
        if near_zero == "raise":
            raise ValueError(
                f"relative_error undefined: {int(small.sum())} entr(y|ies) "
                f"have |true| <= {eps}"
            )
        elif near_zero == "abs":
            rel = np.where(small, abs_err, rel)
        elif near_zero == "nan":
            rel = np.where(small, np.nan, rel)

    return rel.item() if rel.ndim == 0 else rel


def residual_norm(A, x, b, ord=None):
    """Residual norm ||A x - b||_ord."""
    A = np.asarray(A, dtype=float)
    x = np.asarray(x, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.linalg.norm(A @ x - b, ord=ord))


def relative_residual(A, x, b, ord=None):
    """Relative residual ||A x - b|| / ||b|| (NaN if ||b|| = 0)."""
    A = np.asarray(A, dtype=float)
    x = np.asarray(x, dtype=float)
    b = np.asarray(b, dtype=float)
    res = np.linalg.norm(A @ x - b, ord=ord)
    denom = np.linalg.norm(b, ord=ord)
    if denom == 0.0:
        return np.nan
    return float(res / denom)


def condition_number(A, ord=2):
    """Matrix condition number kappa(A) = ||A|| * ||A^{-1}||.

    Diagnostic only — not an algorithm being implemented from scratch.
    """
    A = np.asarray(A, dtype=float)
    return float(np.linalg.cond(A, p=ord))
