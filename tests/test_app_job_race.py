"""
Regression test for a render-job race between ``_retrace_map`` and
``_redraw_map`` (both in ``app.app.binodal_app``).

``_retrace_map`` submits a "tp" job that traces the P-T curve families
(potentially slow -- it fans out across a process pool) and, once done,
writes the result into ``state.tracks``. ``_redraw_map`` submits a cheaper
"tp" job that redraws from whatever is already cached there -- used by a
click, a checkbox toggle, or a reset. If a click lands on the TP panel
immediately after selecting a new example, ``_redraw_map``'s job could run
(or, in the original bug, capture its inputs) before the retrace job has
populated ``state.tracks``, and since it is submitted *after* the retrace
job it gets a higher sequence number -- so when the retrace's own (correct,
non-empty) result eventually arrives, ``job_sequencer.is_stale`` discards it
as superseded, permanently leaving the TP panel with no curves.

The reproduction below is deterministic, not timing-dependent: the retrace
job is made to block on a ``threading.Event`` until released, which
guarantees ``_redraw_map`` is invoked while the retrace job is still
in flight, every time.
"""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk

import pytest

from app.app import binodal_app


def _drain(app: binodal_app, timeout: float = 10.0) -> None:
    """Apply render results as they arrive, like :meth:`binodal_app._poll`
    but callable without a running Tk mainloop.

    Stops as soon as every panel has shown a result at least as fresh as
    whatever was the latest *issued* sequence number when this was called --
    not after a fixed ``timeout``, so a passing test is fast and a genuinely
    stuck job still gets the full ``timeout`` before failing.
    """
    targets = dict(app._worker.sequencer._latest)
    shown: dict[str, int] = {}
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(shown.get(p, -1) >= targets.get(p, -1) for p in app._panels):
            return
        try:
            result = app._worker.results.get(timeout=0.05)
        except queue.Empty:
            continue
        if app._worker.sequencer.is_stale(result.panel, result.seq):
            continue
        panel = app._panels[result.panel]
        if result.error is not None:
            panel.show_error(str(result.error))
        else:
            panel.show(result.drawing)
        shown[result.panel] = result.seq


@pytest.fixture
def tk_root():
    root = tk.Tk()
    root.withdraw()
    try:
        yield root
    finally:
        root.destroy()


def test_a_click_right_after_selecting_an_example_does_not_lose_the_map_trace(
        tk_root, monkeypatch):
    released = threading.Event()
    real_trace_map = None

    import app.app as app_module
    real_trace_map = app_module.trace_map

    def blocking_trace_map(*args, **kwargs):
        # Guarantees _redraw_map's job is submitted while this one is still
        # running -- a deterministic stand-in for "the click won the race".
        released.wait(10.0)
        return real_trace_map(*args, **kwargs)

    monkeypatch.setattr(app_module, "trace_map", blocking_trace_map)

    app = binodal_app(tk_root)
    try:
        app._on_example(2)  # submits the (now-blocked) retrace job for "tp"

        # A click right on the heels of selecting the example: the retrace
        # job above is still stuck in blocking_trace_map, so state.tracks is
        # still {} (the example_state default) at this instant.
        app._on_tp_click(T=1500.0, P=5.0e8)

        released.set()  # let the real trace_map run and finish the retrace
        _drain(app, timeout=15.0)

        assert app._tp._drawing is not None, "TP panel never received a drawing"
        assert len(app._tp._drawing.curves) > 0, (
            "TP panel's curves were lost: the redraw job triggered by the "
            "click captured state.tracks before the retrace job populated "
            "it, and the retrace's own (correct) result was then discarded "
            "as stale.")
        # The click itself must still have taken effect.
        assert app._tp._drawing.marker == pytest.approx((1500.0, 5000.0))
    finally:
        app._worker.shutdown()


def test_a_toggle_right_after_selecting_an_example_does_not_lose_the_map_trace(
        tk_root, monkeypatch):
    """Same race, reached through a checkbox toggle instead of a click."""
    released = threading.Event()

    import app.app as app_module
    real_trace_map = app_module.trace_map

    def blocking_trace_map(*args, **kwargs):
        released.wait(10.0)
        return real_trace_map(*args, **kwargs)

    monkeypatch.setattr(app_module, "trace_map", blocking_trace_map)

    app = binodal_app(tk_root)
    try:
        app._on_example(2)
        app._on_toggle("critical", False)  # submits a redraw-only "tp" job

        released.set()
        _drain(app, timeout=15.0)

        assert app._tp._drawing is not None
        assert len(app._tp._drawing.curves) > 0
    finally:
        app._worker.shutdown()
