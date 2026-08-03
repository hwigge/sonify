"""Tests for the pure sonification mapping math."""
import pytest

from sonify.mapping import x_to_step, y_to_freq


# ----- y_to_freq -------------------------------------------------------------

def test_midpoint_maps_to_middle_of_pitch_range():
    assert y_to_freq(0.5, 0.0, 1.0, 220.0, 880.0) == pytest.approx(550.0)


def test_extremes_map_to_pitch_bounds():
    assert y_to_freq(0.0, 0.0, 1.0, 220.0, 880.0) == pytest.approx(220.0)
    assert y_to_freq(1.0, 0.0, 1.0, 220.0, 880.0) == pytest.approx(880.0)


def test_y_outside_range_clamps():
    assert y_to_freq(-5.0, 0.0, 1.0, 220.0, 880.0) == pytest.approx(220.0)
    assert y_to_freq(9.0, 0.0, 1.0, 220.0, 880.0) == pytest.approx(880.0)


def test_degenerate_y_range_returns_low_freq():
    assert y_to_freq(3.0, 3.0, 3.0, 220.0, 880.0) == pytest.approx(220.0)


# ----- x_to_step -------------------------------------------------------------

def test_domain_edges_map_to_step_bounds():
    assert x_to_step(0.0, 0.0, 10.0, 1000) == 0
    assert x_to_step(10.0, 0.0, 10.0, 1000) == 1000


def test_midpoint_maps_to_middle_step():
    assert x_to_step(5.0, 0.0, 10.0, 1000) == 500


def test_x_outside_domain_clamps():
    assert x_to_step(-1.0, 0.0, 10.0, 1000) == 0
    assert x_to_step(11.0, 0.0, 10.0, 1000) == 1000


def test_degenerate_domain_returns_zero():
    assert x_to_step(5.0, 3.0, 3.0, 1000) == 0
