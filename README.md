# Sonify — Digital Accessibility Project

This branch preserves the original version of Sonify, built as a
university project for a Digital Accessibility course.

Sonify plays mathematical curves as sound: pick a curve (sine, cosine,
or sawtooth), sweep along the x-axis with a slider, and the pitch
follows the curve's height — making function graphs accessible to
visually impaired users.

## Running

Requires Python with `pyo`, `wxPython`, `numpy`, and `matplotlib`:

```bash
python pyo_sonification_slider.py
```

## Continued development

Development continued after the course on the
[`main`](https://github.com/hwigge/sonify/tree/main) branch, which is a
full rewrite: free-form expression input (any curve sympy can parse), a
PySide6 UI with screen-reader support, keyboard-only operation, an
automated sweep mode, and prebuilt binaries for Linux/macOS/Windows.
