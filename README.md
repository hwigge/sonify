# Sonify

Hear math curves as sound. Type any expression in `x`, sweep across the
domain, and the pitch follows the curve's height — making graphs accessible
to visually impaired users.

A rebuild of [hwigge/sonify](https://github.com/hwigge/sonify), with two
big improvements:

1. **Any curve, not just a fixed list.** Type `sin(x) + 0.5*cos(2x)`,
   `exp(-x^2)`, `tan(x)/2`, or any other formula in `x` built from the
   functions, constants and operators listed under
   [Expression syntax](#expression-syntax).
2. **Designed for accessibility.** Keyboard-only operation, screen-reader
   names on every control, automated sweep mode, edge bells, and graceful
   handling of singularities (silence instead of clipping at `tan` poles).

## Download a prebuilt binary

Standalone bundles are built by GitHub Actions on every tagged release —
no Python or system libraries needed:

* `sonify-linux-x86_64.tar.gz`
* `sonify-macos-x86_64.tar.gz` (Intel) / `sonify-macos-arm64.tar.gz` (Apple Silicon)
* `sonify-windows-x86_64.zip`

Each archive unpacks to a folder:

* Linux: extract, then run `sonify/sonify`
* Windows: extract, then run `sonify\sonify.exe`
* macOS: extract, then open `Sonify.app`. The bundle is unsigned, so on
  first launch right-click → Open and click through the "unidentified
  developer" dialog.

## Build from source

```bash
cd sonify
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### `pyo` build dependencies

`pyo` is a C extension and ships no wheels for newest Python releases, so
pip will compile it from source. It needs three system libraries:

| Library     | What it's for           | Arch package | Debian/Ubuntu          |
| ----------- | ----------------------- | ------------ | ---------------------- |
| PortAudio   | audio output (required) | `portaudio`  | `portaudio19-dev`      |
| PortMidi    | MIDI (optional, but pyo's build expects it) | `portmidi` | `libportmidi-dev` |
| liblo       | OSC (optional, ditto)   | `liblo`      | `liblo-dev`            |

```bash
sudo pacman -S portaudio portmidi liblo     # Arch
```

### Building `pyo` on a modern system (Python 3.14, GCC 15)

Pyo 1.0.5 is the most recent release (Feb 2024) and predates several
breaking changes upstream. On Arch with Python 3.14 + GCC 15 you'll hit
**three** problems in sequence; here's the full fix.

**Problem 1 — GCC 14+ rejects K&R function-pointer declarations.**
Error: `too many arguments to function 'self->mode_func_ptr'; expected 0, have 1`.
Cause: GCC 14+ defaults to C23, which reads `void (*foo)()` as "no args"
(C17 read it as "any args"). Fix: force the older standard with
`CFLAGS="-std=gnu17"` on the pip command.

**Problem 2 — `liblo` 0.34 changed `lo_method_handler`'s signature.**
Error: `passing argument 4 of 'lo_server_add_method' from incompatible
pointer type`. Pyo's OSC code expects the older signature. Pyo's
`setup.py` only offers `--minimal` (which also drops portaudio — no good).
Fix: patch `setup.py` to skip the OSC block:

```bash
pip download --no-deps --no-binary :all: --dest /tmp/pyosrc pyo
cd /tmp/pyosrc && tar xzf pyo-1.0.5.tar.gz
# in /tmp/pyosrc/pyo-1.0.5/setup.py, replace the four `# liblo` lines
# (macros.append USE_OSC, two ad/obj_files appends, libraries.append "lo")
# with `pass`.
```

**Problem 3 — Python 3.13+ removed the deprecated `aifc` stdlib module
(PEP 594).** Pyo still imports it. Fix: install the dead-batteries
shims from PyPI:

```bash
.venv/bin/pip install standard-aifc standard-sunau standard-chunk
```

**Putting it all together:**

```bash
sudo pacman -S portaudio portmidi liblo libsndfile
python3 -m venv .venv
.venv/bin/pip install standard-aifc standard-sunau standard-chunk
.venv/bin/pip install PySide6 matplotlib numpy sympy
# patch setup.py per Problem 2 above, then:
CFLAGS="-std=gnu17" .venv/bin/pip install --no-cache-dir /tmp/pyosrc/pyo-1.0.5/
```

Pyo will warn that wxPython/Tkinter aren't available — **ignore this**.
Sonify uses PySide6, not pyo's built-in GUI.

**Easier alternative:** use a Python version that has prebuilt pyo wheels.
Pyo distributes installers for Python 3.8–3.12 at
<https://ajaxsoundstudio.com/software/pyo/>. With pyenv or Arch's `pyenv`
package, create a 3.12 venv and `pip install pyo` will pull a wheel
without compiling anything.

## Run

```bash
.venv/bin/python -m sonify
```

## Tests

The expression parser and the sonification mapping math are covered by a
pytest suite that needs no display or audio device:

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest tests/
```

## How to use

1. Type a curve in the **Curve y =** field (e.g. `sin(x)`, `x^2 + 1`,
   `2x + sin(3x)`, `exp(-x^2)`).
2. Set the **X domain** (defaults to `0` to `2π`).
3. Optionally pick a **Timbre** (`sine` — a pure tone, or `soft` — a
   warm FM tone) and a **Pitch range** in Hz.
4. Press **Load curve** (or `Ctrl+Enter` in the expression box).
5. Sweep by dragging the slider, by **Left/Right** arrow keys while the
   slider has focus (Page Up/Down to jump faster), or press **P** for an
   automated sweep.
6. **Escape** stops audio; moving the slider or pressing **P** again
   resumes it.

## Expression syntax

Expressions are parsed with [sympy](https://www.sympy.org/) after a check
against a fixed list. These are the only building blocks allowed:

| Syntax                         | Meaning                                   |
| ------------------------------ | ----------------------------------------- |
| `x`                            | the variable (the only one)               |
| `sin`, `cos`, `tan`            | trig functions                            |
| `asin`, `acos`, `atan`         | inverse trig                              |
| `atan2(y, x)`                  | inverse tangent of `y/x`, by quadrant     |
| `sinh`, `cosh`, `tanh`         | hyperbolic functions                      |
| `exp`, `log`, `ln`, `sqrt`     | usual transcendentals (`log` is `ln`)     |
| `log(x, b)`                    | logarithm to base `b`                     |
| `abs`, `floor`, `sign`         | absolute value, rounding down, sign       |
| `pi`, `e`, `tau`               | named constants                           |
| `+ - * /`, `^` or `**`         | arithmetic and power                      |
| `( )` and `,`                  | grouping and separating arguments         |
| `2`, `0.5`, `.5`, `1e-3`       | decimal numbers (length limit below)      |
| `2x`, `2 pi x`, `sin(3x)`      | implicit multiplication                   |
| `sin x`                        | shorthand for `sin(x)`                    |
| `sin**2(x)`                    | shorthand for `sin(x)^2`; do not nest it  |
| `π`, `τ`, `x²`, `x⁻¹`          | Unicode forms of `pi`, `tau` and powers   |
| `−`, `×`, `·`, `÷`             | Unicode forms of the operators            |

Anything else is rejected with an error message. A name, number or symbol
that is not allowed is named in the message: other variables and names
(including other functions such as `gamma` or `max`), complex, hex, octal,
binary and underscored numbers, strings, `[ ]` and `{ }`, and symbols such
as `= : ; ! @ %`. Unbalanced brackets, empty `( )`, a comma outside a
function call, a missing argument and the wrong number of arguments get
their own messages. A number may have at most 50 characters and an
exponent of at most 3 digits. Numbers, powers and functions without `x`
must be finite in floating point, so `10^400` and `1/0` are rejected. Very
large or very small numbers can still overflow or round to zero part-way
through a formula with `x` in it, even where your brackets should
prevent it. For example, `9 x 1e308` and `1e308*(x*1e-308)` are both
accepted, and both are silent at `x = 2`. The curve must be real-valued:
NaN and infinity at poles or outside a function's domain are fine (they
play as silence, as do values too large to plot), but complex results such
as `(-1)^0.5` are rejected.

## Packaging — building binaries yourself

The release pipeline lives in [`.github/workflows/build.yml`](.github/workflows/build.yml).
It runs on every `v*` tag push and produces Linux/macOS/Windows artifacts.

To build locally for your current OS:

```bash
.venv/bin/pip install "pyinstaller>=6,<7"
.venv/bin/pyinstaller --clean --noconfirm sonify.spec
# output: dist/sonify/  (~320 MB; the launcher is dist/sonify/sonify)
```

The spec uses one-folder mode (faster startup than one-file). Apple
Silicon builds need `pip install pyo` to find a wheel; Intel macOS and
Linux compile pyo from source so PortAudio + libsndfile must be on the
build machine.

To cut a release with attached binaries, push a tag:

```bash
git tag v0.1.0 && git push origin v0.1.0
```

GitHub Actions builds all four artifacts (Linux, macOS Intel + ARM,
Windows) and attaches them to a draft release; review and publish it
from the web UI. CI builds on Python 3.11 — the newest version pyo
ships wheels for (see the comments in `build.yml` before bumping it).

## Architecture

| Module                | Responsibility                                          |
| --------------------- | ------------------------------------------------------- |
| `sonify/expr.py`      | Parse user input → `numpy`-callable `Curve`             |
| `sonify/audio.py`     | `pyo` wrapper: oscillator, timbre, frequency, edge bell |
| `sonify/ui.py`        | PySide6 window, plot, slider, sweep timer               |



## Accessibility notes

- Every control has a `setAccessibleName` / `setAccessibleDescription`,
  so screen readers (Orca on Linux, NVDA/JAWS on Windows) announce them.
- The slider is fully keyboard-driven — arrow keys step, Page keys jump,
  Home/End go to the domain edges.
- A short bell plays when the slider hits the start or end of the domain
  so users hear when they've reached an edge without sight.
- `tan(x)`-style singularities mute the oscillator (NaN → silence)
  instead of clipping or producing extreme frequencies.
- `Ctrl+Enter`, `P`, `Escape` give one-key access to load, sweep, and
  stop without moving focus to a button. (`Space` is deliberately not
  used — it must stay free to activate whichever button or combo box
  has keyboard focus.)
- State changes (curve loaded, audio stopped, entering an undefined
  region) are pushed as live screen-reader announcements on Qt 6.8+.
