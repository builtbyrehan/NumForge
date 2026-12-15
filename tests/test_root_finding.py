"""tests/test_root_finding.py — Module 1 test suite."""

import numpy as np
import pytest

from numforge.root_finding import (
    bisection, newton_raphson, secant, fixed_point
)
from numforge.core.stopping import StoppingCriteria
from numforge.core.errors import absolute_error, relative_error
from numforge.core.validation import (
    check_interval, check_matrix, check_symmetric
)


TRUE_CUBIC = 2.0945514815423265
TRUE_COSX  = 0.7390851332151607
TRUE_XEX   = 0.5671432904097839


@pytest.fixture
def crit():
    return StoppingCriteria(atol=1e-12, rtol=1e-12, max_iterations=200)


# ============================================================
# Bisection
# ============================================================
class TestBisection:
    def test_correct_root_cubic(self, crit):
        r = bisection(lambda x: x**3 - 2*x - 5, 2.0, 3.0, crit)
        assert r.converged
        assert abs(r.root - TRUE_CUBIC) < 1e-10

    def test_correct_root_cosx(self, crit):
        r = bisection(lambda x: np.cos(x) - x, 0.0, 1.0, crit)
        assert r.converged
        assert abs(r.root - TRUE_COSX) < 1e-10

    def test_endpoint_root(self, crit):
        r = bisection(lambda x: x - 1, 0.0, 1.0, crit)
        assert r.converged and r.iterations == 0 and r.root == 1.0

    def test_same_sign_raises(self, crit):
        with pytest.raises(ValueError):
            bisection(lambda x: x**2 + 1, 0.0, 2.0, crit)

    def test_invalid_interval_raises(self, crit):
        with pytest.raises(ValueError):
            bisection(lambda x: x, 2.0, 1.0, crit)

    def test_not_callable_raises(self, crit):
        with pytest.raises(TypeError):
            bisection(42, 0.0, 1.0, crit)


# ============================================================
# Newton-Raphson
# ============================================================
class TestNewton:
    def test_correct_root_cubic(self, crit):
        f  = lambda x: x**3 - 2*x - 5
        fp = lambda x: 3*x**2 - 2
        r = newton_raphson(f, x0=3.0, fprime=fp, crit=crit)
        assert r.converged
        assert abs(r.root - TRUE_CUBIC) < 1e-10

    def test_finite_diff_fallback(self, crit):
        f = lambda x: x**3 - 2*x - 5
        r = newton_raphson(f, x0=3.0, fprime=None, crit=crit)
        assert r.converged
        assert abs(r.root - TRUE_CUBIC) < 1e-10

    def test_cycling_function(self):
        # classic 0 -> 1 -> 0 -> 1 cycle: must NOT converge
        f  = lambda x: x**3 - 2*x + 2
        fp = lambda x: 3*x**2 - 2
        r = newton_raphson(f, x0=0.0, fprime=fp,
                           crit=StoppingCriteria(atol=1e-12, rtol=1e-12,
                                                 max_iterations=30))
        assert not r.converged

    def test_zero_derivative_raises(self, crit):
        with pytest.raises(ValueError):
            newton_raphson(lambda x: x**2 - 2, x0=0.0,
                           fprime=lambda x: 2*x, crit=crit)

    def test_faster_than_bisection(self, crit):
        f  = lambda x: x**3 - 2*x - 5
        fp = lambda x: 3*x**2 - 2
        rn = newton_raphson(f, x0=3.0, fprime=fp, crit=crit)
        rb = bisection(f, 2.0, 3.0, crit)
        assert rn.iterations < rb.iterations / 5


# ============================================================
# Secant
# ============================================================
class TestSecant:
    def test_correct_root(self, crit):
        r = secant(lambda x: x**3 - 2*x - 5, 2.0, 3.0, crit)
        assert r.converged
        assert abs(r.root - TRUE_CUBIC) < 1e-10

    def test_equal_initial_raises(self, crit):
        with pytest.raises(ValueError):
            secant(lambda x: x**3 - 2*x - 5, 2.0, 2.0, crit)

    def test_equal_f_values_raises(self, crit):
        with pytest.raises(ValueError):
            secant(lambda x: x**2, 1.0, -1.0, crit)

    def test_superlinear_faster_than_bisection(self, crit):
        f = lambda x: x**3 - 2*x - 5
        rs = secant(f, 2.0, 3.0, crit)
        rb = bisection(f, 2.0, 3.0, crit)
        assert rs.iterations < rb.iterations / 3


# ============================================================
# Fixed-Point
# ============================================================
class TestFixedPoint:
    def test_contractive_converges(self, crit):
        g = lambda x: (2*x + 5)**(1.0/3.0)
        r = fixed_point(g, x0=2.0, crit=crit)
        assert r.converged
        assert abs(r.root - TRUE_CUBIC) < 1e-10

    def test_divergent_returns_not_converged(self):
        g = lambda x: (x**3 - 5) / 2.0
        r = fixed_point(g, x0=2.0,
                        crit=StoppingCriteria(atol=1e-12, rtol=1e-12,
                                              max_iterations=20))
        assert not r.converged

    def test_overflow_guarded(self):
        # g(x) = x^100 blows up super fast — must not crash
        g = lambda x: x**100
        r = fixed_point(g, x0=2.0,
                        crit=StoppingCriteria(atol=1e-12, rtol=1e-12,
                                              max_iterations=20))
        assert not r.converged

    def test_newton_as_fixed_point_converges_fast(self, crit):
        # g(x) = (x + 2/x)/2 is Newton for x^2 - 2 -> quadratic
        g = lambda x: (x + 2.0/x) / 2.0
        r = fixed_point(g, x0=1.5, crit=crit)
        assert r.converged
        assert abs(r.root - np.sqrt(2)) < 1e-10
        assert r.iterations < 10


# ============================================================
# Cross-method agreement
# ============================================================
class TestCrossMethodAgreement:
    def test_all_methods_agree_on_cubic(self, crit):
        f  = lambda x: x**3 - 2*x - 5
        fp = lambda x: 3*x**2 - 2
        g  = lambda x: (2*x + 5)**(1.0/3.0)
        rb = bisection(f, 2.0, 3.0, crit)
        rn = newton_raphson(f, x0=3.0, fprime=fp, crit=crit)
        rs = secant(f, 2.0, 3.0, crit)
        rf = fixed_point(g, x0=2.0, crit=crit)
        roots = [rb.root, rn.root, rs.root, rf.root]
        assert max(roots) - min(roots) < 1e-10


# ============================================================
# Core errors
# ============================================================
class TestCoreErrors:
    def test_absolute_error(self):
        assert absolute_error(2.9, 3.0) == pytest.approx(0.1)

    def test_relative_error(self):
        assert relative_error(2.9, 3.0) == pytest.approx(0.1 / 3.0)

    def test_relative_error_zero_denominator_abs_mode(self):
        assert relative_error(1e-15, 0.0) == pytest.approx(1e-15)

    def test_relative_error_nan_mode(self):
        assert np.isnan(relative_error(1e-15, 0.0, near_zero="nan"))

    def test_relative_error_raise_mode(self):
        with pytest.raises(ValueError):
            relative_error(1e-15, 0.0, near_zero="raise")


# ============================================================
# Core validation
# ============================================================
class TestCoreValidation:
    def test_check_interval_valid(self):
        assert check_interval(0, 1) == (0.0, 1.0)

    def test_check_interval_reversed(self):
        with pytest.raises(ValueError):
            check_interval(1, 0)

    def test_check_interval_nan(self):
        with pytest.raises(ValueError):
            check_interval(0, float("nan"))

    def test_check_matrix_nonsquare(self):
        with pytest.raises(ValueError):
            check_matrix(np.ones((2, 3)))

    def test_check_symmetric_passes(self):
        S = np.array([[2.0, 1.0], [1.0, 3.0]])
        check_symmetric(S)   # no exception
