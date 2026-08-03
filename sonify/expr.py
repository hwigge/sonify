"""Parse user-supplied math expressions into fast numpy callables.

Uses sympy for parsing so users get a familiar math syntax (^, implicit
multiplication, named constants, named functions) and helpful error
messages, then lambdifies to numpy for fast vectorised evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import tokenize

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)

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


# Exponents beyond this stall evaluation: both sympy and the compiled numpy
# lambda compute integer powers exactly, so e.g. 9^9^9 (a 370-million-digit
# integer) would freeze the UI. Anything a curve could plausibly need stays
# far below this; larger legitimate exponents overflow to inf anyway.
_MAX_EXPONENT = 10_000


def _check_exponents(expr: sp.Expr) -> None:
    """Reject constant exponents too large to ever finish computing."""
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Pow) and not node.exp.free_symbols:
            magnitude = node.exp.evalf(2)
            if magnitude.is_comparable and abs(magnitude) > _MAX_EXPONENT:
                raise ExpressionError(
                    f"Exponent is too large (limit is {_MAX_EXPONENT})."
                )


@dataclass(frozen=True)
class Curve:
    """A compiled user expression ready for sonification."""

    source: str
    sympy_expr: sp.Expr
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
    ``exp(-x^2)``, ``tan(x)/2``.
    """
    text = _normalize(source).strip()
    if not text:
        raise ExpressionError("Expression is empty.")

    # Security note: sympy's parser is built on eval() and is NOT a sandbox.
    # That is acceptable here because the text always comes from the local
    # user typing into their own desktop app — never feed this function
    # content from files, URLs, or IPC.
    #
    # evaluate=False so numeric arithmetic is not performed at parse time;
    # _check_exponents() then rejects power bombs like 9^9^9 before anything
    # tries to compute them.
    try:
        expr = parse_expr(
            text,
            local_dict=_LOCAL_DICT,
            transformations=_TRANSFORMS,
            evaluate=False,
        )
    except (SyntaxError, tokenize.TokenError, TypeError, ValueError, AttributeError) as exc:
        raise ExpressionError(f"Could not parse expression: {exc}") from exc

    _check_exponents(expr)

    free = expr.free_symbols - {_X}
    if free:
        names = ", ".join(sorted(str(s) for s in free))
        raise ExpressionError(
            f"Unknown symbol(s): {names}. Only 'x' is allowed as a variable."
        )

    try:
        func = sp.lambdify(_X, expr, modules="numpy")
    except Exception as exc:
        raise ExpressionError(f"Could not compile expression: {exc}") from exc

    return Curve(source=text, sympy_expr=expr, func=func)


def sample(curve: Curve, x_min: float, x_max: float, n: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Sample the curve over [x_min, x_max] returning (xs, ys).

    Non-finite y-values are masked to NaN so plotting/scaling code can ignore
    them (e.g. ``tan(x)`` near its singularities).
    """
    if not (x_max > x_min):
        raise ValueError("x_max must be greater than x_min.")
    xs = np.linspace(x_min, x_max, n)
    with np.errstate(all="ignore"):
        ys = np.asarray(curve(xs), dtype=float)
    if ys.shape != xs.shape:
        ys = np.broadcast_to(ys, xs.shape).astype(float, copy=True)
    ys = np.where(np.isfinite(ys), ys, np.nan)
    return xs, ys
