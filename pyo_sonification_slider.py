import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_wxagg import FigureCanvasWxAgg as FigureCanvas
from matplotlib.widgets import Slider
from pyo import *
import wx

class MathCurveApp(wx.Frame):
    def __init__(self):
        super().__init__(parent=None, title="Sonification")
        self.panel = wx.Panel(self)

        self.curves = { #Creates the curves and generates the sound
            "Sine": (np.sin, lambda x: Sine(freq=x, mul=1)),
            "Cosine": (np.cos, lambda x: Sine(freq=x, mul=1)),
            "Sawtooth": (lambda x: 2 * (x/np.pi - np.floor(0.5 + x/np.pi)), lambda x: Phasor(freq=x, mul=1))
        }

        self.dropdown = wx.ComboBox(self.panel, choices=list(self.curves.keys()), style=wx.CB_READONLY) #Dropdown list
        self.dropdown.SetValue("Select Curve")

        self.start_button = wx.Button(self.panel, label="Start")
        self.start_button.Bind(wx.EVT_BUTTON, self.start_sonification)

        self.stop_button = wx.Button(self.panel, label="Stop")
        self.stop_button.Bind(wx.EVT_BUTTON, self.stop_sonification)
        self.stop_button.Disable()

        self.sizer = wx.BoxSizer(wx.VERTICAL)
        self.sizer.Add(self.dropdown, 0, wx.ALL | wx.EXPAND, 5)
        self.sizer.Add(self.start_button, 0, wx.ALL | wx.EXPAND, 5)
        self.sizer.Add(self.stop_button, 0, wx.ALL | wx.EXPAND, 5)

        self.panel.SetSizer(self.sizer)

        self.fig = None
        self.canvas = None
        self.s = None
        self.audio_gen = None
        self.slider = None

        self.SetSize(1280, 960) #set start size
        self.SetMinSize((800, 600)) #set minimum size
        self.Show()

    def start_sonification(self, event):
        selected_curve = self.dropdown.GetValue()
        if selected_curve in self.curves:
            self.create_plot(selected_curve)
            self.start_button.Disable()
            self.stop_button.Enable()
            self.dropdown.Disable()

    def stop_sonification(self, event):
        if self.s:
            self.s.stop()
        if self.canvas:
            self.canvas.Destroy()
        self.fig = None
        self.canvas = None
        self.slider = None
        self.start_button.Enable()
        self.stop_button.Disable()
        self.dropdown.Enable()
        self.panel.Layout()

    def create_plot(self, curve_name):
        self.s = Server().boot()

        curve_func, audio_func = self.curves[curve_name]
        self.audio_gen = audio_func(440).out()

        self.fig, ax = plt.subplots(figsize=(8, 6))
        plt.subplots_adjust(bottom=0.3)

        x = np.linspace(0, 2 * np.pi, 1000)
        y = curve_func(x)

        line, = ax.plot(x, y)
        ax.set_ylim(min(y) - 0.1, max(y) + 0.1)
        ax.set_xlim(0, 2 * np.pi)
        ax.set_xlabel('x')
        ax.set_ylabel(f'y = {curve_name}(x)')
        ax.set_title(f'{curve_name} Curve Sonification')

        current_x_line = ax.axvline(x=0, color='r', linestyle='--')

        ax_slider = plt.axes([0.125, -0.12, 0.775, 0.5])
        x_slider = Slider(ax_slider, 'X Position', 0, 2 * np.pi, valinit=0)

        def update_frequency(x_val):
            y_val = curve_func(x_val) #freq 220hz - 800hz
            freq = 550 + y_val * 330
            self.audio_gen.setFreq(float(freq))

        def update(val):
            x_val = x_slider.val
            update_frequency(x_val)
            current_x_line.set_xdata([x_val])
            self.fig.canvas.draw_idle()

        x_slider.on_changed(update)

        self.canvas = FigureCanvas(self.panel, -1, self.fig)
        self.sizer.Add(self.canvas, 1, wx.LEFT | wx.TOP | wx.EXPAND)

        self.s.start()
        self.slider = x_slider  # Keep a reference to the slider
        self.panel.Layout()

if __name__ == '__main__':
    app = wx.App()
    frame = MathCurveApp()
    app.MainLoop()
