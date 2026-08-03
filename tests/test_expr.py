"""Tests for expression parsing, compilation, and sampling."""
import math

import numpy as np
import pytest

from sonify.expr import ExpressionError, parse, sample


# ----- parsing ---------------------------------------------------------------

def test_implicit_multiplication():
    curve = parse("2x")
    assert curve(3.0) == pytest.approx(6.0)


def test_caret_power():
    curve = parse("x^2 + 1")
    result = curve(np.array([0.0, 2.0]))
    assert result == pytest.approx([1.0, 5.0])


def test_pi_symbol_implicit_multiplication():
    curve = parse("πx")
    assert curve(1.0) == pytest.approx(math.pi)


def test_multidigit_superscript():
    curve = parse("x²³")
    assert curve(1.1) == pytest.approx(1.1**23)


def test_superscript_minus():
    curve = parse("x⁻¹")
    assert curve(2.0) == pytest.approx(0.5)


def test_unicode_minus_sign():
    curve = parse("−x")
    assert curve(3.0) == pytest.approx(-3.0)


def test_tau_constant():
    curve = parse("tau")
    assert float(curve(0.0)) == pytest.approx(2 * math.pi)


def test_unknown_symbol_rejected():
    with pytest.raises(ExpressionError, match="y"):
        parse("x + y")


def test_empty_expression_rejected():
    with pytest.raises(ExpressionError):
        parse("   ")


def test_syntax_error_rejected():
    with pytest.raises(ExpressionError):
        parse("sin(x")


def test_power_bomb_rejected():
    # Would otherwise freeze the UI computing an astronomically large integer.
    with pytest.raises(ExpressionError):
        parse("9^9^9^9")


def test_large_literal_power_rejected():
    # 9**387420489 evaluates at call time and hangs just as badly.
    with pytest.raises(ExpressionError):
        parse("9^9^9")


def test_reasonable_power_allowed():
    curve = parse("x^100")
    assert curve(1.0) == pytest.approx(1.0)


# ----- Curve call semantics --------------------------------------------------

def test_constant_curve_broadcasts_to_array():
    curve = parse("2")
    xs = np.array([0.0, 1.0, 2.0])
    result = curve(xs)
    assert isinstance(result, np.ndarray)
    assert result.shape == xs.shape
    assert result == pytest.approx([2.0, 2.0, 2.0])


# ----- sampling --------------------------------------------------------------

def test_sample_shapes_match():
    xs, ys = sample(parse("sin(x)"), 0.0, 2 * math.pi, n=500)
    assert xs.shape == ys.shape == (500,)


def test_sample_masks_division_pole_to_nan():
    # n=3 over [-1, 1] hits x=0 exactly; 1/0 must become NaN, not inf.
    xs, ys = sample(parse("1/x"), -1.0, 1.0, n=3)
    assert math.isnan(ys[1])
    assert np.isfinite(ys[[0, 2]]).all()


def test_sample_masks_domain_errors_to_nan():
    xs, ys = sample(parse("sqrt(x)"), -1.0, 1.0, n=5)
    assert np.isnan(ys[xs < 0]).all()
    assert np.isfinite(ys[xs >= 0]).all()


def test_sample_rejects_bad_domain_with_plain_valueerror():
    # A backwards domain is a range problem, not an expression problem.
    curve = parse("x")
    for lo, hi in [(1.0, 1.0), (2.0, 1.0)]:
        with pytest.raises(ValueError) as excinfo:
            sample(curve, lo, hi)
        assert not isinstance(excinfo.value, ExpressionError)
