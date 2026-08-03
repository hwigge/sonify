"""Pure mapping math shared by the UI and tests.

Keeping the y→frequency and x→slider-step conversions free of Qt and pyo
makes the core sonification behaviour testable without a display or an
audio device.
"""
from __future__ import annotations


def y_to_freq(
    y: float, y_min: float, y_max: float, freq_lo: float, freq_hi: float
) -> float:
    """Linearly map ``y`` in ``[y_min, y_max]`` to ``[freq_lo, freq_hi]``.

    Values outside the y-range clamp to the pitch bounds. A degenerate
    range (``y_max <= y_min``) maps everything to ``freq_lo``.
    """
    if y_max <= y_min:
        return float(freq_lo)
    t = (y - y_min) / (y_max - y_min)
    t = max(0.0, min(1.0, t))
    return float(freq_lo + t * (freq_hi - freq_lo))


def x_to_step(x: float, x_lo: float, x_hi: float, steps: int) -> int:
    """Map ``x`` in ``[x_lo, x_hi]`` to an integer step in ``[0, steps]``.

    Values outside the domain clamp to the edges. A degenerate domain
    (``x_hi <= x_lo``) maps everything to step 0.
    """
    if x_hi <= x_lo:
        return 0
    t = (x - x_lo) / (x_hi - x_lo)
    return max(0, min(steps, round(t * steps)))
