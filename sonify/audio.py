"""Audio engine wrapping `pyo`.

Holds a single oscillator whose frequency we update in real time as the user
sweeps x. Timbre (sine, sawtooth, square, triangle) is independent from the
curve choice — unlike the original sonify, where the two were entangled.
"""
from __future__ import annotations

from contextlib import suppress
from typing import Literal

from pyo import FM, Server, Sine, Fader, pa_get_devices_infos

Timbre = Literal["sine", "soft"]

# Preferred PortAudio device names, in order. PipeWire/PulseAudio handle
# device routing for us; the bare "default" ALSA device usually does too.
# Falling through to a real hardware device only if none of these exist.
_PREFERRED_DEVICE_NAMES = ("pipewire", "pulse", "default")


def _pick_output_device() -> int | None:
    """Return a PortAudio device index that's likely to actually play audio.

    Pyo's default-device pick is unreliable on Linux — it can land on a
    USB conference mic with 0 output channels. We prefer the PipeWire /
    PulseAudio virtual devices since they handle routing, falling back
    to the first listed hardware device if the user has neither running.
    """
    _, outputs = pa_get_devices_infos()
    if not outputs:
        return None
    for name in _PREFERRED_DEVICE_NAMES:
        for idx, info in outputs.items():
            if info.get("name", "").lower() == name:
                return idx
    return next(iter(outputs))


class AudioEngine:
    """Start/stop a pyo server and modulate a single oscillator's frequency.

    Frequency mapping is linear in [freq_lo, freq_hi]; values outside are
    clamped. Use ``edge_bell()`` to play a short tone marking the user
    hitting the start/end of the x-domain.
    """

    def __init__(self, freq_lo: float = 220.0, freq_hi: float = 880.0):
        self.freq_lo = freq_lo
        self.freq_hi = freq_hi
        self._server: Server | None = None
        self._osc = None
        self._env: Fader | None = None
        self._bell: Sine | None = None
        self._bell_env: Fader | None = None
        self._timbre: Timbre = "sine"

    def start(self) -> None:
        if self._server is not None:
            return
        # Mono output works on every device; sonify is a single-voice synth.
        self._server = Server(duplex=0, nchnls=1)
        device = _pick_output_device()
        if device is not None:
            self._server.setOutputDevice(device)
        self._server.boot()
        self._server.start()
        self._build_voice(self._timbre)
        # Pre-build the bell so edge cues have low latency.
        self._bell_env = Fader(fadein=0.005, fadeout=0.15, dur=0.2, mul=0.25)
        self._bell = Sine(freq=1320, mul=self._bell_env).out()

    def stop(self) -> None:
        if self._server is None:
            return
        with suppress(Exception):
            if self._env is not None:
                self._env.stop()
            if self._osc is not None:
                self._osc.stop()
            if self._bell is not None:
                self._bell.stop()
            self._server.stop()
            self._server.shutdown()
        self._server = None
        self._osc = None
        self._env = None
        self._bell = None
        self._bell_env = None

    def set_timbre(self, timbre: Timbre) -> None:
        self._timbre = timbre
        if self._server is not None:
            self._build_voice(timbre)

    def set_frequency(self, hz: float) -> None:
        if self._osc is None:
            return
        hz = max(self.freq_lo, min(self.freq_hi, float(hz)))
        # Sine uses setFreq; FM uses setCarrier.
        setter = getattr(self._osc, "setFreq", None) or self._osc.setCarrier
        setter(hz)

    def set_freq_range(self, lo: float, hi: float) -> None:
        if hi <= lo:
            raise ValueError("freq_hi must be greater than freq_lo")
        self.freq_lo, self.freq_hi = float(lo), float(hi)

    def silence(self) -> None:
        """Drop volume to zero (e.g. for NaN regions like tan singularities)."""
        if self._env is not None:
            self._env.setMul(0.0)

    def unmute(self) -> None:
        if self._env is not None:
            self._env.setMul(0.3)

    def edge_bell(self) -> None:
        """Play a short bell to mark a domain edge."""
        if self._bell_env is not None:
            self._bell_env.play()

    def _build_voice(self, timbre: Timbre) -> None:
        # Replace the running oscillator without dropouts where possible.
        if self._osc is not None:
            with suppress(Exception):
                self._osc.stop()
        self._env = Fader(fadein=0.02, fadeout=0.05, mul=0.3)
        self._env.play()
        if timbre == "soft":
            # Low-index FM at a 2:1 ratio gives a warm, bell-like tone that's
            # still pitch-clear — much more pleasant than raw saw/square.
            self._osc = FM(carrier=440, ratio=2, index=0.4, mul=self._env).out()
        else:
            self._osc = Sine(freq=440, mul=self._env).out()
