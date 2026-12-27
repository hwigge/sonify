"""Tests for expression parsing, compilation, and sampling."""
import math
import random
import sys
import time
from fractions import Fraction

import numpy as np
import pytest

from sonify import expr as expr_module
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


@pytest.mark.parametrize(
    ("text", "x", "want"),
    [
        ("2x + sin(3x)", 0.5, 1.0 + math.sin(1.5)),
        ("2 pi x", 1.0, 2 * math.pi),
        ("1.5e2 + .5 + 2. + x", 0.0, 152.5),
        ("1e-300 + x", 1.0, 1.0),
        ("0." + "5" * 48 + " x", 1.0, float("0." + "5" * 48)),
    ],
)
def test_supported_notation_still_evaluates(text, x, want):
    assert parse(text)(x) == pytest.approx(want)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("x)", "Unmatched"),
        ("(x)) + 1", "Unmatched"),
        ("(x", "Missing"),
        ("sin(x", "Missing"),
        ("sqrt(x, 2)", "sqrt takes 1 argument"),
        ("sin()", "sin takes 1 argument"),
        ("atan2(x)", "atan2 takes 2 arguments"),
        ("log(x, 2, 3)", "log takes 1 or 2 arguments"),
        ("ln(x, 2)", "ln takes 1 argument"),
        ("sin(x,)", "Missing argument"),
        ("atan2(x, 1,)", "Missing argument"),
        ("atan2(x,)", "Missing argument"),
        ("log(,)", "Missing argument"),
        ("atan2(,x)", "Missing argument"),
        ("1e-4000", "Number .* too long"),
        ("0." + "1" * 60, "Number .* too long"),
        ("xx", r"space or \*"),
        ("xsin(x)", r"space or \*"),
        pytest.param("x^" * 3000 + "x", "too deeply nested", id="deep power"),
        pytest.param("-" * 3000 + "x", "too deeply nested", id="deep minus"),
        pytest.param("x+" * 16000 + "x", "too deeply nested", id="long sum"),
        pytest.param("(" * 150 + "x" + ")" * 150, "too deeply nested", id="deep brackets"),
        pytest.param("exp " * 300 + "x", "too deeply nested", id="300 nested exp"),
        pytest.param("sin " * 2000 + "x", "too deeply nested", id="2000 nested sin"),
        # Too deep for Python to compile the generated function.
        pytest.param("-x^" * 101 + "x", "too deeply nested", id="101 chained negative powers"),
        pytest.param("-x**" * 101 + "x", "too deeply nested", id="101 chained with **"),
        pytest.param("-(x+1)^" * 101 + "x", "too deeply nested", id="101 chained sums"),
        pytest.param("2^-x^" * 68 + "x", "too deeply nested", id="68 chained powers of 2"),
    ],
)
def test_rejection_message_says_what_to_fix(text, message):
    with pytest.raises(ExpressionError, match=message):
        parse(text)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("sin(-x^-" * 51 + "x" + ")" * 51, id="51 nested sin"),
        pytest.param("log(-x^-" * 50 + "x" + ", 2)" * 50, id="50 nested log"),
    ],
)
def test_deep_nesting_that_python_can_compile_accepted(text):
    sample(parse(text), -1.0, 1.0, n=5)


@pytest.mark.parametrize("text", ["-1/(0 x)", "-2/(0*exp(x))", "x - 1/(0 x)"])
def test_dividing_by_zero_times_x_gives_a_curve_with_no_values(text):
    # Infinite or undefined for every x. The UI reports a curve with no
    # finite values itself, so this is a curve, not an internal error.
    xs, ys = sample(parse(text), -1.0, 1.0, n=5)
    assert np.isnan(ys).all()


_XS = np.array([-2.5, -1.0, -0.5, 0.3, 0.5, 1.0, 2.0, 2.5])


@pytest.mark.parametrize(
    ("text", "reference"),
    [
        ("-2^2", lambda x: np.full_like(x, -4.0)),
        ("2^3^2", lambda x: np.full_like(x, 512.0)),
        ("x/2/2", lambda x: x / 4),
        ("x^2^3", lambda x: x**8),
        ("-x^2", lambda x: -(x**2)),
        ("x^-1", lambda x: 1 / x),
        ("(x+1)(x-1)", lambda x: (x + 1) * (x - 1)),
        ("2^-x", lambda x: 2.0 ** (-x)),
        ("x - (x - 1)", lambda x: np.ones_like(x)),
        ("x/(2x)", lambda x: np.full_like(x, 0.5)),
        ("-(-x)", lambda x: x),
        ("(-2)^2", lambda x: np.full_like(x, 4.0)),
        ("(-2)^x", lambda x: (-2.0) ** x),
        ("1/x/x", lambda x: 1 / x**2),
        ("2 pi x", lambda x: 2 * np.pi * x),
        ("e^-x^2", lambda x: np.exp(-(x**2))),
        ("sin**2(x)", lambda x: np.sin(x) ** 2),
        ("log(x, 2)", np.log2),
        ("tan(x)/2", lambda x: np.tan(x) / 2),
        ("sqrt(x)", np.sqrt),
        ("x-1-1", lambda x: x - 2),
        ("2/x/2", lambda x: 1 / x),
        ("3(x+1)", lambda x: 3 * (x + 1)),
        ("(x+1)/(x-1)", lambda x: (x + 1) / (x - 1)),
        ("x*-1", lambda x: -x),
        ("-x^-2", lambda x: -(x**-2.0)),
        ("-(x+1)", lambda x: -(x + 1)),
        ("exp(x)/x", lambda x: np.exp(x) / x),
        ("10^-x", lambda x: 10.0 ** (-x)),
        ("x^(1/3)", lambda x: np.where(x >= 0, np.cbrt(x), np.nan)),
        ("1/3", lambda x: np.full_like(x, 1 / 3)),
        # The parser drops these brackets; constants that stand next to each
        # other are folded together where they stand, before x is involved.
        ("x*(1e308*0)", lambda x: x * (1e308 * 0)),
        (
            "(log(100)^log(x) / 2.5e-3(1e308 * 0*x ^ 0/pi)/0.5 pi+(tau ** x)) * 2.5e-3",
            lambda x: (
                np.log(100.0) ** np.log(x) / 2.5e-3 * (1e308 * 0 * x**0 / np.pi) / 0.5 * np.pi
                + (2 * np.pi) ** x
            )
            * 2.5e-3,
        ),
        # Numpy overflows at 1e200*1e200; the fold computes 1e200*1e200/1e300
        # in one step, as it would for the constant on its own.
        ("x*(1e200*1e200)/1e300", lambda x: 1e100 * x),
        # Constants that cancel exactly fold to 0, not to a tiny or huge
        # leftover. Numpy loses x in (x + 1e308) - 1e308; the fold does not.
        ("x*(1-1)", lambda x: 0 * x),
        ("sin(1e308 - 1e308) + x", lambda x: x),
        ("x + 1e308 - 1e308", lambda x: x),
        # Numpy loses the 0.5 against 1e20, and the 1 against 1e308; constant
        # sums are exact however far apart their terms are.
        ("x*(0.5 - 1e20 + 1e20)", lambda x: 0.5 * x),
        ("x + 0.5 - 1e20 + 1e20", lambda x: x + 0.5),
        ("x*(1 + 1e308 - 1e308)", lambda x: x),
        ("x + 1 + 1e308 - 1e308", lambda x: x + 1),
        (
            "x + 9.99e194 - 1.2345678901234e6 - 1e308 - 7.5e0 + 1e308"
            " - 1.2345678901234e126 + 9.99e-298 - 9.99e194",
            lambda x: x - 1.2345678901234e126,
        ),
        # Folded constants print with every digit: the exponent stays
        # fractional, so at x = -1 the power is nan, and the largest double
        # does not round up to inf.
        ("x ** (e - 4 - 1e15 + x)", lambda x: x ** (np.e - 4 - 1e15 + x)),
        ("1.7976931348623157e308 x", lambda x: 1.7976931348623157e308 * x),
        # Negative exponents and bases; the base needs its brackets, as
        # (-2.5)**x is not -2.5**x.
        ("2^-0.5", lambda x: np.full_like(x, 2.0**-0.5)),
        ("x^-2.5", lambda x: x**-2.5),
        ("(-2.5)^x", lambda x: (-2.5) ** x),
        # Functions of a constant are folded.
        ("acos(0.5) + x", lambda x: np.arccos(0.5) + x),
        ("atan(-2) x", lambda x: np.arctan(-2.0) * x),
        ("abs(-2) x", lambda x: 2 * x),
        ("sinh(1.5) + x", lambda x: np.sinh(1.5) + x),
        ("cosh(1.5) + x", lambda x: np.cosh(1.5) + x),
        ("tanh(-1.5) x", lambda x: np.tanh(-1.5) * x),
        ("ln(2) x", lambda x: np.log(2.0) * x),
        ("floor(2.5) + x", lambda x: 2 + x),
        ("floor(-2.5) + x", lambda x: -3 + x),
        ("sign(-2.5) x", lambda x: -x),
    ],
)
def test_value_matches_numpy(text, reference):
    _assert_matches(text, reference, _XS)


def _assert_matches(text, reference, xs):
    with np.errstate(all="ignore"):
        want = np.broadcast_to(reference(xs), xs.shape)
        got = np.broadcast_to(parse(text)(xs), xs.shape)
    np.testing.assert_allclose(got, want, rtol=1e-12)


_POSITION_EXAMPLE = (
    "x*0.1*sin(-5.5882) * (7.7187502e254 ^ x*(1.8e292 - x)/(5 - 3.1839+3e157 * x))"
    " / 9.8569738e-291"
)


@pytest.mark.parametrize(
    ("text", "xs", "reference"),
    [
        # Neighbouring constants no double can hold together stay as typed.
        # Too large: numpy in the same order, which is finite for small x
        # (with the brackets, numpy overflows before x is involved).
        ("x*(1e200*1e200)", [1e-300, 1.0], lambda x: x * 1e200 * 1e200),
        ("x*pi / 1e-308", [0.5, 1.0], lambda x: x * np.pi / 1e-308),
        ("x + 1e308 + 1e308", [-1e308, 1.0], lambda x: x + 1e308 + 1e308),
        # Too small: 1e-100, 1e-140 and 1e-220, not 0 or a rounded subnormal.
        ("x^300/1e200/1e200", [10.0], lambda x: x**300 / 1e200 / 1e200),
        ("x^2*1e-170*1e-170", [1e100], lambda x: x**2 * 1e-170 * 1e-170),
        ("x^100*1e-200*1e-120", [10.0], lambda x: x**100 * 1e-200 * 1e-120),
        # Constants are merged where they stand, never moved past a term with
        # x in it: that would reorder the arithmetic. Moved to the front, the
        # merged constant made these 0, 0, inf and inf.
        ("x^20 - x^20 + 1 + 1", [10.0], lambda x: x**20 - x**20 + 1 + 1),
        (
            "exp(-x) * x^50 * 7.5e-119 * 1",
            [700.0],
            lambda x: np.exp(-x) * x**50 * 7.5e-119 * 1,
        ),
        ("2 / exp(-x) / x^3 * 3e8", [700.0], lambda x: 2 / np.exp(-x) / x**3 * 3e8),
        pytest.param(
            _POSITION_EXAMPLE,
            [-0.5],
            lambda x: x * 0.1 * np.sin(-5.5882)
            * (7.7187502e254**x * (1.8e292 - x) / (5 - 3.1839 + 3e157 * x))
            / 9.8569738e-291,  # 1.4030332089174606e+296
            id="constants spread through a product",
        ),
        # So constants with x between them are not combined, even where that
        # would help: numpy gives nan and 0 here too.
        ("1e308*x*0", [1.0, 2.5], lambda x: 1e308 * x * 0),
        ("1e308 + x - 1e308", [1.0], lambda x: 1e308 + x - 1e308),
        ("9 x 1e308", [0.01, 1.0], lambda x: 9 * x * 1e308),
        ("e/x/1e-308", [2.5, 1.0], lambda x: np.e / x / 1e-308),
    ],
)
def test_value_matches_numpy_in_typed_order(text, xs, reference):
    _assert_matches(text, reference, np.array(xs))


def test_known_limit_product_inside_a_product_loses_its_brackets():
    # A known limit, accepted on purpose. A product runs in stored order, and
    # sympy's parser drops the brackets round a product inside a product, so
    # this runs as 1e308*x*1e-308 and overflows; numpy, with them, gives about 2.
    # About 2 passes too: the release takes the newest sympy, and one that kept
    # the brackets would be an improvement, not a reason to fail the build.
    assert parse("1e308*(x*1e-308)")(2.0) in (math.inf, pytest.approx(2.0))


def test_exact_product_agrees_with_fractions():
    rng = random.Random(4)
    smallest_normal, largest = 2.2250738585072014e-308, 1.7976931348623157e308
    edge = [0.0, 5e-324, smallest_normal, 1e-308, 1.0, -1.0, 1e308, largest]
    kinds = set()
    for _ in range(400):
        values = [
            rng.choice(edge)
            if rng.random() < 0.2
            else rng.choice([-1, 1]) * rng.uniform(1, 10) * 10.0 ** rng.randint(-300, 300)
            for _ in range(rng.randint(2, 6))
        ]
        try:
            want = float(math.prod(map(Fraction, values)))
        except OverflowError:
            kinds.add("overflow")
            with pytest.raises(OverflowError):
                expr_module._product(values)
            continue
        got = expr_module._product(values)
        assert (got, math.copysign(1, got)) == (want, math.copysign(1, want)), values
        if 0.0 in values:
            kinds.add("zero factor")
        elif want == 0:
            kinds.add("underflow to zero")
        else:
            kinds.add("subnormal" if abs(want) < smallest_normal else "normal")
    assert kinds == {"overflow", "zero factor", "underflow to zero", "subnormal", "normal"}


# ----- every input is either a working curve or an ExpressionError -----------

def test_two_argument_log_uses_the_given_base():
    curve = parse("log(x, 2)")
    assert curve(np.array([1.0, 2.0, 8.0])) == pytest.approx([0.0, 1.0, 3.0])


@pytest.mark.parametrize("text", ["log(x, 1)", "log(x, 0)", "log(x, -2)"])
def test_log_with_an_invalid_base_rejected(text):
    with pytest.raises(ExpressionError):
        parse(text)


@pytest.mark.parametrize(
    "text",
    [
        "1/0",
        "x/0",
        "0^-0.5",
        "log(x, 1)",
        "log(0)",
        "ln(0)",
        "1/(1-1)",
        "log(1-1)",
        "log(1e308-1e308)",
        # A part without x is one constant, and must fit a double, when it is
        # not just more terms of the sum or factors of the product round it.
        "x + (1e200*1e200)",
        "x + (1e200*1e200)^2",
        "x*(1e308 + 1e308)",
        # Typed numbers beyond the float range.
        "1e999 x",
        "x + 1e999",
        "x^1e999",
    ],
)
def test_undefined_constant_rejected(text):
    with pytest.raises(ExpressionError, match="too large or undefined"):
        parse(text)


@pytest.mark.parametrize(
    "text", ["gamma(x)", "zeta(x)", "x, 1", "x + 10^400", "I*x"]
)
def test_unsupported_input_rejected_cleanly(text):
    with pytest.raises(ExpressionError):
        parse(text)


@pytest.mark.parametrize("text", ["sin", "log"])
def test_result_must_be_a_single_expression(text):
    with pytest.raises(ExpressionError, match="single formula"):
        parse(text)


@pytest.mark.parametrize("text", ["(x, 1)", "2(x, 1)", "sin((x, 1))", "sin x, 1"])
def test_comma_outside_a_function_call_rejected(text):
    with pytest.raises(ExpressionError) as excinfo:
        parse(text)
    assert repr(",") in str(excinfo.value)


@pytest.mark.parametrize("text", ["()", "x()", "2 ( )"])
def test_empty_brackets_rejected(text):
    with pytest.raises(ExpressionError, match="Empty brackets"):
        parse(text)


def test_comma_inside_nested_function_calls_allowed():
    curve = parse("atan2((sin(x)), cos(x))")
    assert curve(0.5) == pytest.approx(0.5)


@pytest.mark.parametrize("text", ["(-1)^0.5", "sqrt(-1) x", "asin(2) + x", "acos(2)", "ln(-1) x"])
def test_complex_results_rejected(text):
    with pytest.raises(ExpressionError, match="complex"):
        parse(text)


@pytest.mark.parametrize("text", ["x + 10^400", "x*(-1)^0.5"])
def test_trial_evaluation_catches_what_constant_folding_would(monkeypatch, text):
    monkeypatch.setattr(expr_module, "_fold_constants", lambda tree: tree)
    with pytest.raises(ExpressionError):
        parse(text)


# ----- typed text never runs as Python ---------------------------------------

@pytest.mark.parametrize(
    ("text", "offender"),
    [
        ("__import__('os')", "__import__"),
        ("x.__class__", "."),
        ('"abc"', '"abc"'),
        ("eval('1')", "eval"),
        ("getattr(x, 'real')", "getattr"),
        ("lambda: 1", "lambda"),
        ("[x]", "["),
        ("x if x else 1", "if"),
        ("x; 1", ";"),
        ("x = 1", "="),
        ("3j", "3j"),
        ("ｅｖａｌ(1)", "ｅｖａｌ"),
        ("sin(x) + 0*abs(__import__('math').floor(2.5))", "__import__"),
        ("x $ 1", "$"),
        # Python 3.12 joins the carriage return to the operator after it.
        ("x\r+1", "\r" if sys.version_info < (3, 12) else "\r+"),
        # Python 3.12's tokenizer cuts the é in two and raises UnicodeDecodeError.
        ("x\ré", "\r"),
        ("x\ud800", "\ud800"),
    ],
)
def test_hostile_input_rejected_naming_the_token(text, offender):
    with pytest.raises(ExpressionError) as excinfo:
        parse(text)
    assert repr(offender) in str(excinfo.value)


@pytest.mark.parametrize("text", ["0x1F", "0o17", "0b101", "1_000"])
def test_non_decimal_number_forms_rejected(text):
    with pytest.raises(ExpressionError):
        parse(text)


# Python 3.11 splits 05 into 0 and 5, and both versions split 1.2.3 into 1.2
# and .3; implicit multiplication would then multiply the parts.
@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("05", "without a leading 0"),
        ("x + 05", "without a leading 0"),
        ("x^02", "without a leading 0"),
        ("x⁰²", "without a leading 0"),
        ("05x", "without a leading 0"),
        ("007", "without a leading 0"),
        ("x + 00", "without a leading 0"),
        ("1.2.3", r"'1\.2\.3' is not a number"),
        ("1..2", r"'1\.\.2' is not a number"),
        ("1e5.5", r"'1e5\.5' is not a number"),
        ("x + 1.2.3.4", r"'1\.2\.3' is not a number"),
    ],
)
def test_malformed_number_rejected(text, message):
    with pytest.raises(ExpressionError, match=message):
        parse(text)


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("2 3", 6.0),
        ("2 .5", 1.0),
        ("00.5 x", 1.0),
        ("0.5", 0.5),
        (".5", 0.5),
        ("0", 0.0),
        ("0 x", 0.0),
        ("0e0", 0.0),
        ("2x", 4.0),
        ("2 pi x", 4 * math.pi),
        ("1e-3", 1e-3),
        ("10 x", 20.0),
        ("x^0", 1.0),
    ],
)
def test_well_formed_numbers_next_to_each_other_allowed(text, want):
    assert parse(text)(2.0) == pytest.approx(want)


def test_typed_text_is_not_executed(capsys):
    with pytest.raises(ExpressionError):
        parse("print('canary')")
    assert capsys.readouterr().out == ""


def test_namespace_given_to_sympy_has_no_builtins(monkeypatch):
    # Bypass the token allow-list so only the restricted namespace is left.
    seen = {}
    real_parse_expr = expr_module.parse_expr

    def spy(text, **kwargs):
        seen.update(kwargs)
        return real_parse_expr(text, **kwargs)

    monkeypatch.setattr(expr_module, "_check_tokens", lambda text: None)
    monkeypatch.setattr(expr_module, "parse_expr", spy)
    with pytest.raises(ExpressionError):
        parse("__import__('math')")
    with pytest.raises(NameError):
        eval("__import__('math')", seen["global_dict"])


# ----- no exact big-number arithmetic ----------------------------------------

# Some of these took 1 to 2 s before their fix, so the bound is 0.5 s; each
# takes under 0.05 s now.
@pytest.mark.parametrize(
    "text",
    [
        "9^9^9",
        "(9^9999)^9999",
        "x + (9^9999)^9999",
        "x + 10^400",
        "2^5000",
        "x^(9^9999)",
        # Beyond the audit's list. The call form, stopped by the token check
        # before sympy runs; a function sympy evaluates even under
        # evaluate=False; a function of a huge constant.
        "Pow(9, 387420489)",
        "atan2(x, 9^9^9)",
        "sin(9^9^9)",
        # Number literals that sympy turns into exact rationals.
        "1e-400000",
        "1e400000",
        pytest.param("0." + "1" * 20000, id="long fraction"),
        pytest.param("1" * 20000 + ".5", id="long mantissa"),
        # Coefficients sympy creates when it distributes a power over 2x,
        # whether while folding or while printing the compiled function.
        pytest.param("(" * 5 + "2x" + ")^1e308" * 5, id="5-level tower"),
        pytest.param("(" * 6 + "2x" + ")^1e308" * 6, id="6-level tower"),
        pytest.param("(" * 100 + "2x" + ")^1e308" * 100, id="100-level tower"),
        pytest.param("-" + "(" * 12 + "2 exp(x)" + ")^1e308" * 12, id="negative tower"),
        pytest.param("-x^" * 85 + "x", id="85 chained negative powers"),
        pytest.param("x - x^" + "-x^" * 85 + "x", id="chained powers in a sum"),
        # Long runs of constants, whose exact product has to stay cheap.
        pytest.param("x*" + "*".join(["1e308"] * 480), id="480 factors near 1e308"),
        pytest.param("x*" + "*".join(["1e-308"] * 480), id="480 factors near 1e-308"),
    ],
)
def test_huge_constants_fail_fast(text):
    parse("sin(x)")  # so one-off imports are not timed
    start = time.perf_counter()
    try:
        sample(parse(text), -1.0, 1.0, n=50)
    except ExpressionError:
        pass
    assert time.perf_counter() - start < 0.5


def test_repr_of_a_curve_does_not_print_the_tree():
    # Printing the tree evaluates it again, which took over 7 s here.
    curve = parse("-" + "(" * 12 + "2 exp(x)" + ")^1e308" * 12)
    start = time.perf_counter()
    text = repr(curve)
    assert time.perf_counter() - start < 0.5
    assert curve.source in text


def _seconds(product, values):
    start = time.perf_counter()
    try:
        product(values)
    except OverflowError:  # the result for factors near 1e308
        pass
    return time.perf_counter() - start


@pytest.mark.parametrize("factor", [1e308, 1e-308])
def test_long_product_is_far_faster_than_with_fractions(factor):
    # About 300 times faster. Timing both here, not against a fixed bound,
    # and taking the best of five keeps a slow or busy machine from failing it.
    values = [factor] * 480
    fractions = _seconds(lambda vs: float(math.prod(map(Fraction, vs))), values)
    ours = min(_seconds(expr_module._product, values) for _ in range(5))
    assert ours < fractions / 10


# ----- the function allow-list is honest -------------------------------------

_FUNCTION_EXAMPLES = {
    "sin": ("sin(x)", np.sin),
    "cos": ("cos(x)", np.cos),
    "tan": ("tan(x)", np.tan),
    "asin": ("asin(x)", np.arcsin),
    "atan2": ("atan2(x, -1)", lambda xs: np.arctan2(xs, -1.0)),
    "exp": ("exp(x)", np.exp),
    "log": ("log(x)", np.log),
    "sqrt": ("sqrt(x)", np.sqrt),
    "acos": ("acos(x)", np.arccos),
    "atan": ("atan(x)", np.arctan),
    "abs": ("abs(x - 0.5)", lambda xs: np.abs(xs - 0.5)),
    "sinh": ("sinh(x)", np.sinh),
    "cosh": ("cosh(x)", np.cosh),
    "tanh": ("tanh(x)", np.tanh),
    "ln": ("ln(x)", np.log),
    "floor": ("floor(4x - 2)", lambda xs: np.floor(4 * xs - 2)),
    "sign": ("sign(x - 0.5)", lambda xs: np.sign(xs - 0.5)),
}


def test_function_examples_cover_the_whole_allow_list():
    assert set(_FUNCTION_EXAMPLES) == set(expr_module._FUNCTIONS)


@pytest.mark.parametrize("name", sorted(_FUNCTION_EXAMPLES))
def test_allowed_function_evaluates_on_an_array(name):
    text, reference = _FUNCTION_EXAMPLES[name]
    xs = np.array([0.1, 0.5, 0.9])
    assert parse(text)(xs) == pytest.approx(reference(xs))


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


def test_sample_masks_values_too_large_to_plot_to_nan():
    xs, ys = sample(parse("exp(x)"), 0.0, 1000.0)
    finite = np.isfinite(ys)
    assert ys[finite].max() <= expr_module._MAX_PLOTTABLE
    # exp(690) is about 1e299.7 and exp(700) about 1e304, which is still finite.
    assert finite[xs <= 690].all()
    assert np.isnan(ys[xs >= 700]).all()


@pytest.mark.parametrize("text", ["1.7e308", "-1.7e308"])
def test_sample_of_a_constant_too_large_to_plot_is_all_nan(text):
    assert np.isnan(sample(parse(text), 0.0, 1.0, n=5)[1]).all()


@pytest.mark.parametrize(("text", "reference"), [("sin(x)", np.sin), ("x^2", np.square)])
def test_sample_leaves_ordinary_values_unchanged(text, reference):
    xs, ys = sample(parse(text), -10.0, 10.0)
    np.testing.assert_array_equal(ys, reference(xs))


def test_sample_rejects_bad_domain_with_plain_valueerror():
    # A backwards domain is a range problem, not an expression problem.
    curve = parse("x")
    for lo, hi in [(1.0, 1.0), (2.0, 1.0)]:
        with pytest.raises(ValueError) as excinfo:
            sample(curve, lo, hi)
        assert not isinstance(excinfo.value, ExpressionError)
