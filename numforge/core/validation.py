"""numforge.core.validation — Input validation helpers.

Numerical code fails silently: a bad interval or an ill-shaped matrix
can silently produce a wrong answer that propagates. These helpers
raise clear errors as early as possible.

Diagnostic note: check_spd() uses np.linalg.cholesky to test positive
definiteness. That is a diagnostic use of a library routine, not one of
the from-scratch algorithms NumForge implements.
"""

import numpy as np

__all__ = [
    "check_interval",
    "check_finite",
    "check_callable",
    "check_matrix",
    "check_symmetric",
    "check_spd",
]


def check_callable(f, name="f"):
    """Raise TypeError if f is not callable."""
    if not callable(f):
        raise TypeError(f"{name} must be callable, got {type(f).__name__}")
    return f


def check_finite(x, name="x", allow_scalar=True):
    """Raise ValueError if any entry is NaN or Inf. Returns array-like as float array."""
    arr = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(arr)):
        bad = int(np.sum(~np.isfinite(arr)))
        raise ValueError(f"{name} contains {bad} non-finite value(s) (NaN/Inf)")
    return arr if not allow_scalar else (arr.item() if arr.ndim == 0 else arr)


def check_interval(a, b):
    """Validate an integration / root-bracketing interval (a, b)."""
    a = float(a)
    b = float(b)
    if not (np.isfinite(a) and np.isfinite(b)):
        raise ValueError(f"Interval endpoints must be finite, got ({a}, {b})")
    if not a < b:
        raise ValueError(f"Interval requires a < b, got a={a}, b={b}")
    return a, b


def check_matrix(A, square=True, name="A"):
    """Validate a 2D finite numeric matrix; optionally require squareness."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError(f"{name} must be 2D, got ndim={A.ndim}")
    if A.size == 0:
        raise ValueError(f"{name} is empty")
    if square and A.shape[0] != A.shape[1]:
        raise ValueError(f"{name} must be square, got shape {A.shape}")
    if not np.all(np.isfinite(A)):
        raise ValueError(f"{name} contains non-finite values")
    return A


def check_symmetric(A, tol=1e-10, name="A"):
    """Validate that A is square and symmetric within tolerance."""
    A = check_matrix(A, square=True, name=name)
    scale = max(1.0, float(np.max(np.abs(A))))
    if not np.allclose(A, A.T, rtol=tol, atol=tol * scale):
        diff = float(np.max(np.abs(A - A.T)))
        raise ValueError(f"{name} is not symmetric (max |A - A^T| = {diff:.3e})")
    return A


def check_spd(A, name="A"):
    """Validate that A is symmetric positive definite.

    Positive definiteness is checked by attempting a Cholesky
    factorization — a standard necessary-and-sufficient test.
    (Diagnostic only; the from-scratch Cholesky lives in Module 3.)
    """
    A = check_symmetric(A, name=name)
    try:
        np.linalg.cholesky(A)
    except np.linalg.LinAlgError as e:
        raise ValueError(f"{name} is not positive definite ({e})")
    return A
