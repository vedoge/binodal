"""
The free-energy-surface window (``app.surfaces.surface_window``) and its
integration into the control panel (``app.app.binodal_app``).

Builds real Tk widget trees, as the rest of ``tests/test_app_*.py`` does --
``app.surfaces`` never draws anything itself, but the checkbox rebuild and
the redraw-never-resolve filtering are real Tkinter/matplotlib behaviour
worth exercising for real rather than mocking.
"""

from __future__ import annotations

import time
import tkinter as tk

import pytest

from app.app import binodal_app
from app.surfaces import surface_window
from model.examples import example
from plotting.figures3d import potential_surface_figure
from plotting.spec import parse

_TIMEOUT_S = 20.0


@pytest.fixture
def tk_root():
    root = tk.Tk()
    root.withdraw()
    try:
        yield root
    finally:
        root.destroy()


def _small_drawing():
    sys_ = example(6)  # three phases
    return potential_surface_figure(parse("G-X-T"), sys_, x_steps=11, y_steps=4)


class TestSurfaceWindowChecklist:
    """The checkbox list is rebuilt from whatever the last solve produced."""

    def test_show_builds_one_checkbox_per_surface_and_strip(self, tk_root):
        window = surface_window(tk_root)
        d = _small_drawing()
        window.show(d)

        assert set(window._surface_vars.keys()) == {s.key for s in d.surfaces}
        assert set(window._strip_vars.keys()) == {s.key for s in d.strips}
        window.destroy()

    def test_phases_and_hull_default_on_strips_default_off(self, tk_root):
        window = surface_window(tk_root)
        d = _small_drawing()
        window.show(d)

        assert all(var.get() for var in window._surface_vars.values())
        assert d.strips, "example 6 has no coexistence to test the default against"
        assert all(not var.get() for var in window._strip_vars.values())
        window.destroy()

    def test_show_error_clears_the_checklist(self, tk_root):
        window = surface_window(tk_root)
        window.show(_small_drawing())
        assert window._surface_vars

        window.show_error("no common tangent")
        assert window._surface_vars == {}
        assert window._strip_vars == {}
        window.destroy()

    def test_unchecking_a_surface_redraws_without_resolving(self, tk_root):
        """A toggle must only filter the cached drawing, never rebuild it."""
        window = surface_window(tk_root)
        d = _small_drawing()
        window.show(d)
        cached = window._full

        some_key = next(iter(window._surface_vars))
        window._surface_vars[some_key].set(False)
        window._redraw()

        assert window._full is cached, "a toggle replaced the cached solve"


class TestSurfaceWindowDrag:
    """A drag shows the coarse surfaces; release restores the fine ones."""

    class _event:
        def __init__(self, inaxes, button):
            self.inaxes, self.button = inaxes, button

    def test_press_then_move_goes_coarse_and_release_restores(self, tk_root):
        window = surface_window(tk_root)
        window.show(_small_drawing())
        lod = window._lod

        window._handle_press(self._event(window._ax, 1))
        assert not lod._is_coarse, "a press alone must not cost a redraw"
        window._handle_drag(self._event(window._ax, 1))
        assert lod._is_coarse
        window._handle_release(self._event(window._ax, 1))
        assert not lod._is_coarse
        window.destroy()

    def test_a_press_outside_the_axes_never_goes_coarse(self, tk_root):
        window = surface_window(tk_root)
        window.show(_small_drawing())

        window._handle_press(self._event(None, 1))
        window._handle_drag(self._event(None, 1))
        assert not window._lod._is_coarse
        window.destroy()


class TestSurfaceWindowIntegration:
    """Wiring the window into ``binodal_app``: panel registration and sync."""

    def test_opening_the_window_solves_for_the_current_example(self, tk_root):
        app = binodal_app(tk_root)
        try:
            app._on_example(6)
            app._on_open_surfaces()
            assert "fes" in app._panels

            deadline = time.monotonic() + _TIMEOUT_S
            while time.monotonic() < deadline:
                tk_root.update()
                if app._surfaces._full is not None:
                    break
                time.sleep(0.05)
            else:
                pytest.fail("Timed out waiting for the free-energy surface to solve")

            assert len(app._surfaces._full.surfaces) == len(app._state.system) + 1
        finally:
            app._worker.shutdown()

    def test_closing_the_window_unregisters_the_panel(self, tk_root):
        app = binodal_app(tk_root)
        try:
            app._on_example(6)
            app._on_open_surfaces()
            assert "fes" in app._panels

            app._surfaces._handle_close()
            tk_root.update()

            assert "fes" not in app._panels
            assert app._surfaces is None
        finally:
            app._worker.shutdown()

    def test_a_stale_fes_result_after_close_is_dropped_not_raised(self, tk_root):
        """Regression: _poll must not KeyError on a result for an unregistered panel."""
        app = binodal_app(tk_root)
        try:
            app._on_example(6)
            app._on_open_surfaces()
            app._surfaces._handle_close()  # panel key is gone; a queued result may still arrive
            app._poll()  # must not raise
        finally:
            app._worker.shutdown()

    def test_resolve_surfaces_is_a_noop_with_no_window_open(self, tk_root):
        app = binodal_app(tk_root)
        try:
            app._on_example(6)  # calls _resolve_surfaces internally; window is closed
            assert app._surfaces is None
            # No "fes" job should ever have been issued.
            assert "fes" not in app._worker.sequencer._latest
        finally:
            app._worker.shutdown()

    def test_a_pressure_preserving_click_reuses_the_cached_surface(self, tk_root):
        app = binodal_app(tk_root)
        try:
            app._on_example(6)
            app._on_open_surfaces()
            assert app._surfaces_representation == "G-X-T"

            deadline = time.monotonic() + _TIMEOUT_S
            while time.monotonic() < deadline and app._state.fes_drawing is None:
                tk_root.update()
                time.sleep(0.05)
            cached = app._state.fes_drawing
            assert cached is not None

            fes_jobs_before = app._worker.sequencer._latest.get("fes", 0)
            # Same pressure, different temperature: the T-X panel resweeps
            # but "G-X-T" (which fixes P and sweeps T itself) must not.
            app._on_tp_click(T=app._state.T + 1.0, P=app._state.P)
            tk_root.update()

            assert app._worker.sequencer._latest.get("fes", 0) == fes_jobs_before
            assert app._state.fes_drawing is cached
        finally:
            app._worker.shutdown()

    def _wait_for_surface(self, app, tk_root, predicate=lambda d: True):
        deadline = time.monotonic() + _TIMEOUT_S
        while time.monotonic() < deadline:
            tk_root.update()
            d = app._state.fes_drawing
            if d is not None and predicate(d):
                return d
            time.sleep(0.05)
        pytest.fail("Timed out waiting for the free-energy surface to solve")

    def test_switching_representation_solves_the_new_one(self, tk_root):
        app = binodal_app(tk_root)
        try:
            app._on_example(1)  # single phase, self-tangent -- exercises F-V-X
            app._on_open_surfaces()
            self._wait_for_surface(app, tk_root)

            app._on_surfaces_representation_change("F-V-X")
            assert app._surfaces_representation == "F-V-X"
            d = self._wait_for_surface(
                app, tk_root, lambda d: app._state.fes_key[0] == "F-V-X")

            assert d.x_axis.var == "V"
            assert d.y_axis.var == "X"
            assert d.z_axis.var == "F"
        finally:
            app._worker.shutdown()

    def test_switching_representation_always_resolves_even_if_seen_before(self, tk_root):
        # state.fes_drawing/fes_key is one slot, not a cache per
        # representation -- deliberately: only an immediate repeat (reopening
        # the window, or a state change irrelevant to the *current*
        # representation) is free; switching representations is a deliberate,
        # occasional action and is allowed to cost a solve, same as
        # _redraw_tx falling back to a resweep once its own single cached
        # sweep no longer matches.
        app = binodal_app(tk_root)
        try:
            app._on_example(1)
            app._on_open_surfaces()
            self._wait_for_surface(app, tk_root)

            app._on_surfaces_representation_change("F-V-X")
            self._wait_for_surface(app, tk_root, lambda d: app._state.fes_key[0] == "F-V-X")

            fes_jobs_before = app._worker.sequencer._latest.get("fes", 0)
            app._on_surfaces_representation_change("G-X-T")
            self._wait_for_surface(app, tk_root, lambda d: app._state.fes_key[0] == "G-X-T")

            assert app._worker.sequencer._latest.get("fes", 0) > fes_jobs_before
        finally:
            app._worker.shutdown()

    def test_a_temperature_change_invalidates_f_v_x_but_not_g_x_t(self, tk_root):
        app = binodal_app(tk_root)
        try:
            app._on_example(1)
            app._on_open_surfaces()
            app._on_surfaces_representation_change("F-V-X")
            self._wait_for_surface(app, tk_root, lambda d: app._state.fes_key[0] == "F-V-X")
            fvx_cached = app._state.fes_drawing

            fes_jobs_before = app._worker.sequencer._latest.get("fes", 0)
            app._on_tp_click(T=app._state.T + 50.0, P=app._state.P)
            tk_root.update()

            assert app._worker.sequencer._latest.get("fes", 0) > fes_jobs_before
            self._wait_for_surface(app, tk_root, lambda d: d is not fvx_cached)
        finally:
            app._worker.shutdown()


class TestSurfaceSpecAndKey:
    """The pure logic of choosing what to solve and whether it is stale."""

    def _state(self):
        from app.state import example_state
        return example_state(
            number=1, system=example(1), description="", P=3.0e8, T=1000.0,
            default_P=1.0e5, default_T=298.15)

    def test_g_x_t_fixes_pressure(self, tk_root):
        app = binodal_app(tk_root)
        try:
            app._surfaces_representation = "G-X-T"
            state = self._state()
            assert app._surface_key(state) == ("G-X-T", state.P)
            spec = app._surface_spec(state)
            assert spec.potential == "G"
            assert {a.var for a in spec.axes} == {"X", "T"}
            assert spec.fixed[0].var == "P" and spec.fixed[0].value == state.P
        finally:
            app._worker.shutdown()

    def test_g_x_p_fixes_temperature(self, tk_root):
        app = binodal_app(tk_root)
        try:
            app._surfaces_representation = "G-X-P"
            state = self._state()
            assert app._surface_key(state) == ("G-X-P", state.T)
            spec = app._surface_spec(state)
            assert {a.var for a in spec.axes} == {"X", "P"}
            assert spec.fixed[0].var == "T" and spec.fixed[0].value == state.T
        finally:
            app._worker.shutdown()

    def test_f_v_x_fixes_temperature(self, tk_root):
        app = binodal_app(tk_root)
        try:
            app._surfaces_representation = "F-V-X"
            state = self._state()
            assert app._surface_key(state) == ("F-V-X", state.T)
            spec = app._surface_spec(state)
            assert spec.potential == "F"
            assert {a.var for a in spec.axes} == {"V", "X"}
            assert spec.fixed[0].var == "T" and spec.fixed[0].value == state.T
        finally:
            app._worker.shutdown()
