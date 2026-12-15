"""numforge.core.stopping — Unified stopping criteria.

Iterative numerical algorithms (root finding, iterative linear solvers,
optimization) terminate on one of three conditions:

  1. Step tolerance:    |x_new - x_old| <= atol + rtol * |x_new|
  2. Residual tolerance:|r(x_new)| <= atol
  3. Iteration cap:     iter >= max_iterations

The combined step test (atol + rtol*|x_new|) avoids the failure mode of
a pure relative test when x_new is close to zero, while still allowing
the relative criterion to dominate for large magnitudes.
"""

from dataclasses import dataclass
from enum import Enum
import numpy as np

__all__ = [
    "StoppingCriteria",
    "StopReason",
    "converged_step",
    "converged_residual",
]


class StopReason(Enum):
    """Reason an iterative algorithm stopped."""
    STEP_TOL     = "step_tolerance"
    RESIDUAL_TOL = "residual_tolerance"
    MAX_ITER     = "max_iterations"


@dataclass
class StoppingCriteria:
    """Stopping rules for an iterative algorithm.

    Attributes
    ----------
    atol : float
        Absolute tolerance (step and residual).
    rtol : float
        Relative tolerance (step only, scaled by |x_new|).
    max_iterations : int
        Hard cap on iterations; prevents non-terminating loops.
    """
    atol: float = 1e-10
    rtol: float = 1e-10
    max_iterations: int = 1000

    def __post_init__(self):
        if self.atol < 0:
            raise ValueError(f"atol must be >= 0, got {self.atol}")
        if self.rtol < 0:
            raise ValueError(f"rtol must be >= 0, got {self.rtol}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {self.max_iterations}")


def converged_step(x_new, x_old, crit: StoppingCriteria) -> bool:
    """True if |x_new - x_old| <= atol + rtol*|x_new| (all entries)."""
    x_new = np.asarray(x_new, dtype=float)
    x_old = np.asarray(x_old, dtype=float)
    step  = np.abs(x_new - x_old)
    thr   = crit.atol + crit.rtol * np.abs(x_new)
    return bool(np.all(step <= thr))


def converged_residual(r, crit: StoppingCriteria) -> bool:
    """True if |r| <= atol (all entries). `r` is scalar or array-like."""
    r = np.asarray(r, dtype=float)
    return bool(np.all(np.abs(r) <= crit.atol))
