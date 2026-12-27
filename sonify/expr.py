"""Parse user-supplied math expressions into fast numpy callables.

Uses sympy for parsing so users get a familiar math syntax (^, implicit
multiplication, named constants, named functions) and helpful error
messages, then lambdifies to numpy for fast vectorised evaluation.
"""
from __future__ import annotations

import io
import itertools
import math
import re
import sys
import tokenize
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)
from sympy.printing.numpy import NumPyPrinter

_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

_X = sp.symbols("x", real=True)

_LOCAL_DICT = {
    "x": _X,
    "pi": sp.pi,
    "e": sp.E,
    "tau": 2 * sp.pi,
}


def _log(arg, base=None, **options):
    """``log(x)`` is the natural log; ``log(x, b)`` is ``log(x)/log(b)``."""
    if base is None:
        return sp.log(arg, **options)
    return sp.log(arg, **options) / sp.log(base, **options)


# The functions a user may call: exactly those the README documents, each of
# which lambdifies to numpy code that accepts a float array.
_FUNCTIONS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "atan2": sp.atan2,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": _log,
    "ln": sp.ln,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "floor": sp.floor,
    "sign": sp.sign,
}

# ASCII only and matched exactly: Python would NFKC-normalise a look-alike
# such as a full-width "ｅｖａｌ" into a real name, so it must not get through.
_NAMES = frozenset(_LOCAL_DICT) | frozenset(_FUNCTIONS)
_OPERATORS = frozenset({"+", "-", "*", "/", "^", "**", "(", ")", ","})
_DECIMAL = re.compile(r"(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?(?P<exponent>[0-9]+))?")
# sympy turns a literal such as 1e-400000 into an exact rational before
# rounding it, so long literals and long exponents would stall parse_expr.
_MAX_NUMBER_CHARS = 50
_MAX_EXPONENT_DIGITS = 3
# Python 3.12's tokenizer gives up at 200 open brackets and 3.11's never does;
# a lower limit of our own gives the same message on both.
_MAX_BRACKET_DEPTH = 100
# Argument counts other than one.
_ARITY = {"atan2": (2,), "log": (1, 2)}

# Everything the code parse_expr generates may look up: the classes its
# transformations emit for numbers and operators, and the allowed functions.
# "__builtins__" must be set: eval() inserts the real builtins when it is absent.
_GLOBAL_DICT = {
    "__builtins__": {},
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Add": sp.Add,
    "Mul": sp.Mul,
    "Pow": sp.Pow,
    **_FUNCTIONS,
}

# Real inputs, negative and fractional, every compiled curve is tried on.
_TRIAL_XS = np.array([-2.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5])

# Plotting values near the largest double (1.8e308) overflows and raises an error.
_MAX_PLOTTABLE = 1e300

_COMPLEX_MESSAGE = "Expression gives complex numbers; only real-valued curves can be played."
_TOO_COMPLEX_MESSAGE = "Expression is too long or too deeply nested."
_LEADING_ZERO_MESSAGE = "Write whole numbers without a leading 0: 5, not 05."

_SUPERSCRIPT_DIGITS = {
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
}

_UNICODE_REPLACEMENTS = {
    "−": "-",   # U+2212 minus sign
    "×": "*",
    "·": "*",
    "÷": "/",
    # Pad multi-letter replacements so implicit multiplication splits them:
    # "πx" must become " pi x", not "pix" (which sympy would read as p*i*x).
    "π": " pi ",
    "τ": " tau ",
}


def _normalize(text: str) -> str:
    """Translate common Unicode math symbols into ASCII sympy can parse.

    Superscripts become ``^N`` (multi-digit handled, so ``x²³`` → ``x^23``;
    a superscript minus works too, so ``x⁻¹`` → ``x^-1``).
    """
    out: list[str] = []
    in_super = False
    for ch in text:
        if ch in _SUPERSCRIPT_DIGITS or ch == "⁻":
            if not in_super:
                out.append("^")
                in_super = True
            out.append(_SUPERSCRIPT_DIGITS.get(ch, "-"))
        else:
            in_super = False
            out.append(ch)
    return "".join(out).translate(str.maketrans(_UNICODE_REPLACEMENTS))


class ExpressionError(ValueError):
    """Raised when the user's expression cannot be parsed or compiled."""


def _check_token(kind: int, string: str) -> None:
    """Reject a token that is not a short decimal number, an allowed
    operator or an allowed name."""
    if kind == tokenize.NAME:
        if string not in _NAMES:
            raise ExpressionError(
                f"Unknown name {string!r}. Use the variable x, the constants "
                f"e, pi and tau, and the functions {', '.join(sorted(_FUNCTIONS))}, "
                "with a space or * between names (x*x, not xx)."
            )
    elif kind == tokenize.NUMBER and (match := _DECIMAL.fullmatch(string)):
        exponent = match["exponent"] or ""
        if len(string) > _MAX_NUMBER_CHARS or len(exponent) > _MAX_EXPONENT_DIGITS:
            shown = string if len(string) <= 20 else string[:20] + "…"
            raise ExpressionError(
                f"Number {shown!r} is too long: use at most {_MAX_NUMBER_CHARS} "
                f"characters and an exponent of at most {_MAX_EXPONENT_DIGITS} digits."
            )
        if string.isdigit() and string[0] == "0" and len(string) > 1:
            raise ExpressionError(_LEADING_ZERO_MESSAGE)
    elif not (kind == tokenize.OP and string in _OPERATORS):
        raise ExpressionError(f"{string!r} is not allowed in an expression.")


def _check_argument_count(name: str, count: int) -> None:
    """Reject a call with the wrong number of arguments, e.g. sqrt(x, 2)."""
    allowed = _ARITY.get(name, (1,))
    if count not in allowed:
        expected = " or ".join(str(n) for n in allowed)
        noun = "argument" if allowed == (1,) else "arguments"
        raise ExpressionError(f"{name} takes {expected} {noun}, not {count}.")


def _check_tokens(text: str) -> None:
    """Layer one, before sympy (and with it eval) sees the text: every token
    must pass _check_token, numbers may not run together, brackets must
    balance, commas may only separate function arguments and each function must
    get the right number of them."""
    calls: list[list] = []  # one per open "(": [function name or None, commas]
    previous = ""
    number_end = None  # where the last number ended, as (row, column)
    try:
        for kind, string, start, end, _ in tokenize.generate_tokens(io.StringIO(text).readline):
            if kind in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER) and not string:
                continue  # end-of-input markers tokenize adds
            # Python 3.11 reports the space before a stray character. No other
            # whitespace may pass: Python's parser ends the line at a carriage
            # return, and sympy would evaluate the first line only.
            if kind == tokenize.ERRORTOKEN and string in {" ", "\t", "\f"}:
                continue
            _check_token(kind, string)
            if kind == tokenize.NUMBER:
                # 1.2.3 arrives as 1.2 and .3, and on Python 3.11 05 as 0 and 5;
                # implicit multiplication would multiply the parts.
                if start == number_end:
                    if previous == "0":
                        raise ExpressionError(_LEADING_ZERO_MESSAGE)
                    raise ExpressionError(
                        f"{previous + string!r} is not a number. To multiply two "
                        "numbers, put a space or * between them."
                    )
                number_end = end
            # Outside a function call, a comma or an empty "()" would build
            # a tuple, not a formula.
            if string == "(":
                if len(calls) == _MAX_BRACKET_DEPTH:
                    raise ExpressionError(_TOO_COMPLEX_MESSAGE)
                calls.append([previous if previous in _FUNCTIONS else None, 0])
            elif string == ")":
                if not calls:
                    raise ExpressionError("Unmatched ')'.")
                if previous == ",":
                    raise ExpressionError("Missing argument after ','.")
                name, commas = calls.pop()
                if name is None and previous == "(":
                    raise ExpressionError("Empty brackets '()' are not allowed.")
                if name is not None:
                    _check_argument_count(name, 0 if previous == "(" else commas + 1)
            elif string == ",":
                if not calls or calls[-1][0] is None:
                    raise ExpressionError(
                        "',' is only allowed between function arguments, as in atan2(y, x)."
                    )
                if previous in ("(", ","):
                    raise ExpressionError("Missing argument before ','.")
                calls[-1][1] += 1
            previous = string
    except (tokenize.TokenError, SyntaxError) as exc:
        reason = exc.args[0] if exc.args else exc
        # Both versions report brackets still open at the end as "... EOF ...".
        if calls and "EOF" in str(reason):
            raise ExpressionError("Missing ')'.") from exc
        raise ExpressionError(f"Could not parse expression: {reason}.") from exc
    except UnicodeEncodeError as exc:  # Python 3.12, for a lone surrogate
        bad = exc.object[exc.start:exc.end]
        raise ExpressionError(f"{bad!r} is not allowed in an expression.") from exc
    except UnicodeDecodeError as exc:
        # Python 3.12, for a carriage return before a non-ASCII character: it
        # reads only the first byte of that character, so name what precedes it.
        bad = exc.object[:exc.start].decode()
        raise ExpressionError(f"{bad!r} is not allowed in an expression.") from exc


def _fold_constants(node: sp.Expr) -> sp.Expr:
    """Replace every constant subexpression with an ordinary float.

    Works bottom-up, so each constant is computed from children that are
    already finite floats, and never as an exact number of unbounded size:
    9^9^9 is rejected as soon as its value is known, before anything is
    built on it. Nodes are rebuilt unevaluated, so sympy never makes new
    numbers either, as it would by turning (2x)^p into 2^p x^p.

    Constants are folded node by node in double precision, so any result,
    not only a quotient (a/b is stored as a * b^-1), can differ from
    typed-order arithmetic in the last bits, or by more where a sum cancels,
    or where typed order overflows or underflows on the way.
    """
    if node.args:
        args = [_fold_constants(arg) for arg in node.args]
        if (node.is_Add or node.is_Mul) and not all(arg.is_Number for arg in args):
            args = _merge_neighbours(node, args)
        with sp.evaluate(False):
            node = node.func(*args)
    if node.free_symbols:
        return node
    return _to_float(node)


def _merge_neighbours(node: sp.Expr, args: list[sp.Expr]) -> list[sp.Expr]:
    """Fold each run of constants that stand next to each other in a sum or
    product with x in it into one constant, left where the run stood.

    The arithmetic runs in stored order: typed order without the brackets
    round a product inside a product or a sum inside a sum, which the parser
    drops. So x*(1e308*0) is one product of three, and merging its constants
    makes it 0; but 1e308*(x*1e-308) meets x first and is inf at x = 2, where
    numpy gives about 2.

    A run is taken exactly and rounded once, which spares it overflow and
    underflow on the way: x*(1e200*1e200)/1e300 is about 1e100 x. The last
    bits can still come out better or worse than one constant at a time, and
    a merged sum is no longer exact where x cancels part of it, as in
    x - 0.1 - 0.2 at x = 0.3.

    A run is merged only when a double can hold its value: it must be finite,
    and a product must also be 0 because a factor is, or no smaller than the
    smallest normal double. Any other run is left in stored order, and so is
    every constant with x between it and the next: moving one past a term
    with x in it would reorder the arithmetic, and can lose a value that
    stored order keeps. So 1e308*x*0 is nan at x = 2.5 and 1e308 + x - 1e308
    is 0, as in numpy.
    """
    merged: list[sp.Expr] = []
    for constant, run in itertools.groupby(args, key=lambda arg: arg.is_Number):
        run = list(run)
        if constant and len(run) > 1:
            values = [float(number) for number in run]
            try:
                value = _sum(values) if node.is_Add else _product(values)
            except OverflowError:
                value = math.inf
            lost = node.is_Mul and abs(value) < sys.float_info.min and 0.0 not in values
            if math.isfinite(value) and not lost:
                run = [sp.Float(value)]
        merged += run
    return merged


def _sum(values: list[float]) -> float:
    """The exact sum of doubles, rounded once. Raises OverflowError when it
    is beyond the largest double."""
    return float(sum(map(Fraction, values)))


def _product(values: list[float]) -> float:
    """The exact product of doubles, rounded once. Raises OverflowError when
    it is beyond the largest double.

    Multiplies the 53-bit mantissas and adds the exponents. As Fractions,
    a few hundred factors near 1e308 take hundreds of times longer, because
    each one is a 1024-bit integer.
    """
    mantissa, exponent = 1, 0
    for value in values:
        fraction, power = math.frexp(value)
        mantissa *= int(fraction * 2**53)
        exponent += power - 53
    if exponent >= 0:
        return float(mantissa << exponent)
    return mantissa / (1 << -exponent)


def _to_float(node: sp.Expr) -> sp.Float:
    """Return a constant node's value as a Float, rejecting any value that is
    not a finite real number."""
    try:
        if node.is_Add:
            # Its arguments are Floats, so the sum is taken exactly and
            # rounded once. evalf would turn an exact cancellation such as
            # 1 - 1 into a "scaled zero" that converts to 2e-125.
            value = complex(_sum([float(arg) for arg in node.args]))
        else:
            value = complex(node)
    except ZeroDivisionError:  # mpmath's answer to 0^-1, which stays unevaluated
        value = complex(math.nan)
    except OverflowError:  # a sum beyond the largest double
        value = complex(math.inf)
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise ExpressionError("A constant in the expression is too large or undefined.")
    if value.imag:
        raise ExpressionError(_COMPLEX_MESSAGE)
    return sp.Float(value.real)


class _PlainNumPyPrinter(NumPyPrinter):
    """Print the folded tree exactly as it stands, bracketing every sum,
    product, power and negative number inside another part, and writing each
    number with every digit of the double the fold checked.

    The stock printer rebuilds parts of the tree with evaluation on, to print
    a negative coefficient as a subtraction or a negative power as a
    division, which can make huge numbers or ComplexInfinity. The sign
    checks it makes to choose brackets are slow on chained powers too.
    """

    def parenthesize(self, item, level, strict=False):
        text = self._print(item)
        # Only x, non-negative numbers and function calls may stand bare:
        # (-2.0)**x is not -2.0**x. Every bracket counts towards Python's
        # limit of 200 nested brackets when lambdify compiles the source.
        bare = item.is_Function or (item.is_Atom and not text.startswith("-"))
        return text if bare else f"({text})"

    def _print_Float(self, expr):
        # The shortest text that reads back as the same double; sympy's own
        # 15 digits can round 1.7976931348623157e308 up to inf. Every Float
        # here came from _to_float, so it is finite: never "inf" or "nan".
        return repr(float(expr))

    def _print_Add(self, expr, order=None):
        return " + ".join(self.parenthesize(arg, 0) for arg in expr.args)

    def _print_Mul(self, expr):
        return "*".join(self.parenthesize(arg, 0) for arg in expr.args)

    def _print_Pow(self, expr, rational=False):
        return f"{self.parenthesize(expr.base, 0)}**{self.parenthesize(expr.exp, 0)}"


def _check_real_valued(func: Callable[[np.ndarray], np.ndarray]) -> None:
    """Try the compiled function on real input. NaN and inf are fine (poles
    and domain edges); exceptions and complex values are not."""
    with np.errstate(all="ignore"):
        ys = np.asarray(func(_TRIAL_XS))
    if np.iscomplexobj(ys):
        raise ExpressionError(_COMPLEX_MESSAGE)
    try:
        np.broadcast_to(np.asarray(ys, dtype=float), _TRIAL_XS.shape)
    except (TypeError, ValueError) as exc:
        raise ExpressionError(
            "Expression does not give one real number for each x."
        ) from exc


@dataclass(frozen=True)
class Curve:
    """A compiled user expression ready for sonification."""

    source: str
    sympy_expr: sp.Expr = field(repr=False)  # printing it evaluates it again
    func: Callable[[np.ndarray], np.ndarray]

    def __call__(self, x: np.ndarray | float) -> np.ndarray | float:
        result = self.func(x)
        # lambdify of a constant expression returns a scalar even for array input.
        if np.isscalar(result) and not np.isscalar(x):
            result = np.full_like(np.asarray(x, dtype=float), float(result))
        return result


def parse(source: str) -> Curve:
    """Parse a user expression in `x` into a Curve.

    Examples of accepted input: ``sin(x)``, ``x^2 + 1``, ``2x + sin(3x)``,
    ``exp(-x^2)``, ``tan(x)/2``. Anything else raises ExpressionError.
    """
    text = _normalize(source).strip()
    if not text:
        raise ExpressionError("Expression is empty.")
    _check_tokens(text)

    # Security: sympy's parser runs the text through eval(). The token check
    # is the boundary that stops typed text from running as Python; the
    # restricted namespace is only a second line behind it.
    # 1. _check_tokens() admits only short decimal numbers, + - * / ^ ** ( ) ,
    #    and the allowed names, so strings, attribute access, names starting
    #    with "_", keywords and every other name fail before sympy runs.
    # 2. eval() sees only _GLOBAL_DICT (the sympy classes and functions the
    #    parser needs), _LOCAL_DICT and empty builtins, never sympy's default
    #    namespace. That stops a bare builtin name such as __import__.
    # Without layer 1, layer 2 would not hold: Python objects reach their
    # modules through attributes, and sympy functions parse a string argument
    # with sympy's full namespace, which runs any code in it.
    #
    # sp.evaluate(False) on top of evaluate=False, because parse_expr still
    # evaluates some calls (atan2) while it builds the tree; a huge constant
    # there would be computed exactly. _fold_constants() then does all
    # constant arithmetic in floating point.
    try:
        with sp.evaluate(False):
            expr = parse_expr(
                text,
                local_dict=_LOCAL_DICT,
                global_dict=_GLOBAL_DICT,
                transformations=_TRANSFORMS,
                evaluate=False,
            )
    except (RecursionError, MemoryError) as exc:  # MemoryError: parser stack
        raise ExpressionError(_TOO_COMPLEX_MESSAGE) from exc
    except Exception as exc:
        # Python's parser limit, reached by "sin sin ... x" with no brackets.
        if isinstance(exc, SyntaxError) and str(exc.msg).startswith(
            "too many nested parentheses"
        ):
            raise ExpressionError(_TOO_COMPLEX_MESSAGE) from exc
        raise ExpressionError(f"Could not parse expression: {exc}") from exc

    if not isinstance(expr, sp.Expr):
        raise ExpressionError("Expression must be a single formula in x.")

    try:
        expr = _fold_constants(expr)
        # After folding, the tree holds only x, finite Floats (pi and e
        # included), + * ** and the allowed functions, so the compiled source
        # holds only x, decimal numbers, operators and numpy's versions of
        # those functions. docstring_limit=-1 skips str(expr), which would
        # evaluate the tree again.
        func = sp.lambdify(
            _X, expr, modules="numpy", printer=_PlainNumPyPrinter, docstring_limit=-1
        )
        _check_real_valued(func)
    except ExpressionError:
        raise
    except (RecursionError, MemoryError, SyntaxError) as exc:
        # SyntaxError: lambdify compiles our printed source, not the user's
        # text, so only Python's nesting limit can reject it.
        raise ExpressionError(_TOO_COMPLEX_MESSAGE) from exc
    except Exception as exc:
        raise ExpressionError(f"Could not evaluate expression: {exc}") from exc

    return Curve(source=text, sympy_expr=expr, func=func)


def sample(curve: Curve, x_min: float, x_max: float, n: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Sample the curve over [x_min, x_max] returning (xs, ys).

    Non-finite y-values, and values beyond ``_MAX_PLOTTABLE`` in magnitude, are
    masked to NaN so plotting/scaling code can ignore them (e.g. ``tan(x)`` near
    its singularities, or the tail of ``exp(x)`` on [0, 1000]).
    """
    if not (x_max > x_min):
        raise ValueError("x_max must be greater than x_min.")
    xs = np.linspace(x_min, x_max, n)
    with np.errstate(all="ignore"):
        ys = np.asarray(curve(xs), dtype=float)
    if ys.shape != xs.shape:
        ys = np.broadcast_to(ys, xs.shape).astype(float, copy=True)
    # A comparison with NaN is False, so NaN stays NaN.
    ys = np.where(np.abs(ys) <= _MAX_PLOTTABLE, ys, np.nan)
    return xs, ys
