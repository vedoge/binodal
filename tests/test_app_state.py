"""Tests for the render-job coalescing rule (``app.state.job_sequencer``) and
the click-to-SI conversion in ``app.panels.figure_panel``."""

from __future__ import annotations

import tkinter as tk
import types

import pytest

from app.state import example_state, job_sequencer
from model.thermo.system import binary_system


def test_first_job_for_a_panel_is_not_stale():
    seq = job_sequencer()
    n = seq.next("tp")
    assert not seq.is_stale("tp", n)


def test_a_later_job_makes_an_earlier_one_stale():
    seq = job_sequencer()
    first = seq.next("gx")
    second = seq.next("gx")
    assert seq.is_stale("gx", first)
    assert not seq.is_stale("gx", second)


def test_panels_are_tracked_independently():
    seq = job_sequencer()
    tp_job = seq.next("tp")
    seq.next("gx")
    seq.next("gx")
    # A second "gx" job must not make the unrelated "tp" job look stale.
    assert not seq.is_stale("tp", tp_job)


def test_sequence_numbers_increase_monotonically_per_panel():
    seq = job_sequencer()
    numbers = [seq.next("tx") for _ in range(5)]
    assert numbers == sorted(numbers)
    assert len(set(numbers)) == len(numbers)


def test_a_panel_never_asked_about_reports_nothing_stale():
    seq = job_sequencer()
    assert not seq.is_stale("px", 1)


def test_example_state_reset_restores_the_default_point():
    state = example_state(
        number=1, system=binary_system(), description="", P=2.0e5, T=500.0,
        default_P=1.0e5, default_T=1000.0)
    state.reset()
    assert state.P == 1.0e5
    assert state.T == 1000.0


@pytest.fixture
def tk_root():
    """A withdrawn Tk root, for building real widgets headlessly."""
    root = tk.Tk()
    root.withdraw()
    try:
        yield root
    finally:
        root.destroy()


class TestFigurePanelClick:
    """A click's ``event.xdata``/``ydata`` are display units, not SI.

    matplotlib hands ``figure_panel._handle_click`` a point already in the
    axis's *display* unit (bar, say) because the figure was drawn in display
    units. The old PNG-based panel's ``pixel_to_data`` ended with a
    ``to_si(...)`` call for exactly this reason; dropping that conversion
    during the migration to a live canvas would put every click's pressure
    off by a factor of 1e5 with nothing said about it.
    """

    def test_a_bar_axis_click_is_converted_to_pascals(self, tk_root):
        from app.panels import figure_panel
        from plotting.drawing import drawing
        from plotting.spec import BAR, Axis

        panel = figure_panel(tk_root)
        x_axis = Axis("P", 1.0e5, 1.0e6, unit=BAR)
        y_axis = Axis("X", 0.0, 1.0)
        panel.show(drawing((), x_axis, y_axis))

        received = []
        panel.on_click = lambda x, y: received.append((x, y))
        event = types.SimpleNamespace(inaxes=panel._ax, xdata=5.0, ydata=0.3)
        panel._handle_click(event)

        assert received == [(5.0e5, pytest.approx(0.3))]

    def test_a_click_after_show_error_is_ignored(self, tk_root):
        """After show_error, the Axes still exists with default 0-1 limits;
        a click on it must be dropped, not silently converted to a
        meaningless data point."""
        from app.panels import figure_panel
        from plotting.drawing import drawing
        from plotting.spec import BAR, Axis

        panel = figure_panel(tk_root)
        panel.show(drawing((), Axis("P", 1.0e5, 1.0e6, unit=BAR), Axis("X", 0.0, 1.0)))
        panel.show_error("solve failed")

        received = []
        panel.on_click = lambda x, y: received.append((x, y))
        event = types.SimpleNamespace(inaxes=panel._ax, xdata=0.5, ydata=0.5)
        panel._handle_click(event)

        assert received == []

    def test_a_click_outside_the_axes_is_ignored(self, tk_root):
        from app.panels import figure_panel
        from plotting.drawing import drawing
        from plotting.spec import Axis

        panel = figure_panel(tk_root)
        panel.show(drawing((), Axis("T", 298.15, 4000.0), Axis("P", 1.0e5, 2.0e9)))

        received = []
        panel.on_click = lambda x, y: received.append((x, y))
        event = types.SimpleNamespace(inaxes=None, xdata=None, ydata=None)
        panel._handle_click(event)

        assert received == []
