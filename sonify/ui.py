"""PySide6 GUI for sonify.

Designed for visually impaired users:
* every control has an accessible name and description
* the focus order is logical (expression → domain → timbre → sweep)
* the slider is keyboard-driven (arrow keys step, Page keys jump)
* a Play/Pause button does an automated sweep so the curve can be heard
  end-to-end without touching the slider
* short bells mark the start and end of the x-domain
* `tan(x)`-style singularities mute the tone instead of clipping
"""
from __future__ import annotations

import logging
import math
import sys
from dataclasses import dataclass

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut

# Live screen-reader announcements need Qt 6.8+; degrade silently on older.
try:
    from PySide6.QtGui import QAccessible, QAccessibleAnnouncementEvent
    _HAVE_ANNOUNCE = True
except ImportError:
    _HAVE_ANNOUNCE = False
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from .audio import AudioEngine
from .expr import Curve, ExpressionError, parse, sample
from .mapping import x_to_step, y_to_freq

log = logging.getLogger(__name__)

SLIDER_STEPS = 1000  # resolution of the x slider
SWEEP_DURATION_S = 6.0  # default time to sweep across the domain


@dataclass
class CurveState:
    curve: Curve
    xs: np.ndarray
    ys: np.ndarray
    y_min: float
    y_max: float


class SonifyWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sonify — sound your math curves")
        self.resize(1100, 760)

        self.audio = AudioEngine()
        self.state: CurveState | None = None
        self._in_undefined_region = False

        self._build_ui()
        self._wire_shortcuts()

        self._sweep_timer = QTimer(self)
        self._sweep_timer.setInterval(33)  # ~30 fps
        self._sweep_timer.timeout.connect(self._sweep_tick)

    # ----- UI construction --------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)

        # --- inputs row -----------------------------------------------------
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.expr_input = QLineEdit("sin(x)")
        self.expr_input.setAccessibleName("Curve expression")
        self.expr_input.setAccessibleDescription(
            "Math expression in x. Examples: sin(x), x^2, exp(-x^2), 2x + sin(3x)."
        )
        self.expr_input.setPlaceholderText("e.g. sin(x) + 0.5*cos(2x)")
        self.expr_input.returnPressed.connect(self.load_curve)

        self.x_min = QDoubleSpinBox()
        self.x_min.setRange(-1e6, 1e6)
        self.x_min.setDecimals(4)
        self.x_min.setValue(0.0)
        self.x_min.setAccessibleName("X minimum")

        self.x_max = QDoubleSpinBox()
        self.x_max.setRange(-1e6, 1e6)
        self.x_max.setDecimals(4)
        self.x_max.setValue(2 * math.pi)
        self.x_max.setAccessibleName("X maximum")

        x_row = QHBoxLayout()
        x_row.addWidget(self.x_min)
        x_row.addWidget(QLabel("to"))
        x_row.addWidget(self.x_max)

        self.timbre = QComboBox()
        self.timbre.addItems(["sine", "soft"])
        self.timbre.setAccessibleName("Timbre")
        self.timbre.currentTextChanged.connect(self._on_timbre_changed)

        self.freq_lo = QDoubleSpinBox()
        self.freq_lo.setRange(20, 8000)
        self.freq_lo.setValue(220)
        self.freq_lo.setSuffix(" Hz")
        self.freq_lo.setAccessibleName("Frequency low")

        self.freq_hi = QDoubleSpinBox()
        self.freq_hi.setRange(20, 8000)
        self.freq_hi.setValue(880)
        self.freq_hi.setSuffix(" Hz")
        self.freq_hi.setAccessibleName("Frequency high")

        freq_row = QHBoxLayout()
        freq_row.addWidget(self.freq_lo)
        freq_row.addWidget(QLabel("to"))
        freq_row.addWidget(self.freq_hi)

        form.addRow("Curve y =", self.expr_input)
        form.addRow("X domain:", x_row)
        form.addRow("Timbre:", self.timbre)
        form.addRow("Pitch range:", freq_row)
        outer.addLayout(form)

        # --- buttons row ----------------------------------------------------
        btn_row = QHBoxLayout()
        self.load_btn = QPushButton("Load curve")
        self.load_btn.setAccessibleName("Load curve")
        self.load_btn.clicked.connect(self.load_curve)

        self.play_btn = QPushButton("Play sweep")
        self.play_btn.setAccessibleName("Play automated sweep")
        self.play_btn.setAccessibleDescription("Shortcut: P plays or pauses the sweep.")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self.toggle_sweep)

        self.stop_btn = QPushButton("Stop audio")
        self.stop_btn.setAccessibleName("Stop audio")
        self.stop_btn.clicked.connect(self.stop_audio)
        btn_row.addWidget(self.load_btn)
        btn_row.addWidget(self.play_btn)
        btn_row.addWidget(self.stop_btn)
        btn_row.addStretch(1)
        outer.addLayout(btn_row)

        # --- plot -----------------------------------------------------------
        self.figure = Figure(figsize=(8, 4))
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setAccessibleName("Curve plot")
        self.canvas.setAccessibleDescription(
            "Click or drag (also works with touch) to set the x position."
        )
        self._canvas_dragging = False
        self.canvas.mpl_connect("button_press_event", self._on_canvas_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_canvas_motion)
        self.canvas.mpl_connect("button_release_event", self._on_canvas_release)
        outer.addWidget(self.canvas, 1)

        # --- slider ---------------------------------------------------------
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, SLIDER_STEPS)
        self.slider.setSingleStep(1)
        self.slider.setPageStep(SLIDER_STEPS // 20)
        self.slider.setAccessibleName("X position")
        self.slider.setAccessibleDescription(
            "Use left and right arrow keys to step. Page Up and Page Down jump faster."
        )
        self.slider.valueChanged.connect(self._on_slider_change)
        self.slider.setEnabled(False)
        outer.addWidget(self.slider)

        self.readout = QLabel("Load a curve to begin.")
        self.readout.setAccessibleName("Current value")
        outer.addWidget(self.readout)

        self.setStatusBar(QStatusBar())

    def _wire_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self.load_curve)
        # Not Space: that must stay free to activate the focused button or
        # combo box, which is how keyboard-only users click things. A bare
        # letter never collides with widget semantics (line edits consume
        # printable keys before shortcuts fire).
        QShortcut(QKeySequence("P"), self, activated=self.toggle_sweep)
        QShortcut(QKeySequence("Escape"), self, activated=self.stop_audio)

    # ----- actions ----------------------------------------------------------

    def load_curve(self) -> None:
        # Validate every input before touching any state, so a rejected
        # load leaves the previous curve fully intact and consistent.
        if self.x_max.value() <= self.x_min.value():
            QMessageBox.warning(
                self, "Invalid domain", "X maximum must be greater than X minimum."
            )
            return
        if self.freq_hi.value() <= self.freq_lo.value():
            QMessageBox.warning(
                self,
                "Invalid pitch range",
                "Frequency high must be greater than frequency low.",
            )
            return
        try:
            curve = parse(self.expr_input.text())
            xs, ys = sample(curve, self.x_min.value(), self.x_max.value())
        except ExpressionError as exc:
            QMessageBox.warning(self, "Invalid curve", str(exc))
            return
        except Exception:
            # Last resort: parse() should only raise ExpressionError, but an
            # exception escaping a Qt slot would make Load silently do nothing.
            log.exception("Unexpected error loading %r", self.expr_input.text())
            message = "This curve could not be loaded. Try a different expression."
            self._announce(message)
            QMessageBox.warning(self, "Invalid curve", message)
            return

        finite = ys[np.isfinite(ys)]
        if finite.size == 0:
            QMessageBox.warning(
                self, "Invalid curve", "Curve has no finite values in the chosen domain."
            )
            return
        y_min, y_max = float(np.min(finite)), float(np.max(finite))
        if y_min == y_max:
            y_min -= 1.0
            y_max += 1.0

        self.audio.set_freq_range(self.freq_lo.value(), self.freq_hi.value())
        self.state = CurveState(curve=curve, xs=xs, ys=ys, y_min=y_min, y_max=y_max)
        self.audio.start()
        self._draw_plot()
        self.slider.setEnabled(True)
        self.play_btn.setEnabled(True)
        if self.slider.value() != 0:
            self.slider.setValue(0)  # emits valueChanged → _on_slider_change(0)
        else:
            self._on_slider_change(0)
        message = f"Loaded {curve.source}.  Use the slider or press P to sweep."
        self.statusBar().showMessage(message, 5000)
        self._announce(message)

    def toggle_sweep(self) -> None:
        if self.state is None:
            return
        if self._sweep_timer.isActive():
            self._sweep_timer.stop()
            self.play_btn.setText("Play sweep")
            self.statusBar().showMessage("Sweep paused.", 2000)
        else:
            self.audio.start()  # no-op if running; resumes after Stop audio
            if self.slider.value() >= SLIDER_STEPS:
                self.slider.setValue(0)
            self._sweep_timer.start()
            self.play_btn.setText("Pause sweep")
            self.statusBar().showMessage("Sweeping…", 2000)

    def stop_audio(self) -> None:
        self._sweep_timer.stop()
        self.play_btn.setText("Play sweep")
        self.audio.stop()
        message = "Audio stopped.  Move the slider or press P to resume."
        self.statusBar().showMessage(message, 2000)
        self._announce(message)

    def closeEvent(self, event):  # noqa: N802 (Qt API)
        self._sweep_timer.stop()
        self.audio.stop()
        super().closeEvent(event)

    # ----- internals --------------------------------------------------------

    def _on_timbre_changed(self, name: str) -> None:
        self.audio.set_timbre(name)  # type: ignore[arg-type]

    def _announce(self, text: str) -> None:
        """Push a live screen-reader announcement.

        QLabel/status-bar text changes are silent to Orca/NVDA, so state
        changes a sighted user sees must be announced explicitly.
        """
        if _HAVE_ANNOUNCE:
            QAccessible.updateAccessibility(
                QAccessibleAnnouncementEvent(self.readout, text)
            )

    def _x_to_step(self, x_val: float) -> int:
        if self.state is None:
            return 0
        s = self.state
        return x_to_step(x_val, float(s.xs[0]), float(s.xs[-1]), SLIDER_STEPS)

    def _on_canvas_press(self, event) -> None:
        if self.state is None or event.inaxes is None or event.xdata is None:
            return
        self._canvas_dragging = True
        self.slider.setValue(self._x_to_step(float(event.xdata)))

    def _on_canvas_motion(self, event) -> None:
        if not self._canvas_dragging or self.state is None:
            return
        if event.inaxes is None or event.xdata is None:
            return
        self.slider.setValue(self._x_to_step(float(event.xdata)))

    def _on_canvas_release(self, event) -> None:  # noqa: ARG002
        self._canvas_dragging = False

    def _on_slider_change(self, step: int) -> None:
        if self.state is None:
            return
        self.audio.start()  # no-op if running; resumes after Stop audio
        s = self.state
        idx = max(0, min(len(s.xs) - 1, step * (len(s.xs) - 1) // SLIDER_STEPS))
        x_val = float(s.xs[idx])
        y_val = float(s.ys[idx])

        if not math.isfinite(y_val):
            self.audio.silence()
            self.readout.setText(f"x = {x_val:.4g},  y = undefined")
            if not self._in_undefined_region:
                self._in_undefined_region = True
                self._announce("y undefined")
        else:
            self.audio.unmute()
            self._in_undefined_region = False
            hz = y_to_freq(
                y_val, s.y_min, s.y_max, self.audio.freq_lo, self.audio.freq_hi
            )
            self.audio.set_frequency(hz)
            self.readout.setText(
                f"x = {x_val:.4g},  y = {y_val:.4g},  pitch = {hz:.0f} Hz"
            )

        if step in (0, SLIDER_STEPS):
            self.audio.edge_bell()

        self._update_cursor(x_val)

    def _sweep_tick(self) -> None:
        steps_per_tick = max(1, int(SLIDER_STEPS / (SWEEP_DURATION_S / 0.033)))
        new_val = self.slider.value() + steps_per_tick
        if new_val >= SLIDER_STEPS:
            new_val = SLIDER_STEPS
            self._sweep_timer.stop()
            self.play_btn.setText("Play sweep")
        self.slider.setValue(new_val)

    def _draw_plot(self) -> None:
        assert self.state is not None
        s = self.state
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.plot(s.xs, s.ys, linewidth=1.5)
        ax.set_xlim(s.xs[0], s.xs[-1])
        pad = 0.1 * (s.y_max - s.y_min)
        ax.set_ylim(s.y_min - pad, s.y_max + pad)
        ax.set_xlabel("x")
        ax.set_ylabel(f"y = {s.curve.source}")
        ax.grid(True, alpha=0.3)
        self._cursor = ax.axvline(x=s.xs[0], color="red", linestyle="--", linewidth=1)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _update_cursor(self, x_val: float) -> None:
        if hasattr(self, "_cursor"):
            self._cursor.set_xdata([x_val, x_val])
            self.canvas.draw_idle()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    app = QApplication(sys.argv)
    app.setApplicationName("Sonify")
    win = SonifyWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
