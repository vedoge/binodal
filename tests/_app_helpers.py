"""Helpers shared by the tests that drive a real :class:`~app.app.binodal_app`."""

from __future__ import annotations

import queue
import time

from app.app import binodal_app


def drain(app: binodal_app, timeout: float = 30.0) -> None:
    """Apply render results until every panel's latest issued job has reported.

    The same loop as ``tests/test_app_job_race.py``'s ``_drain``. Call it
    before :meth:`~app.worker.render_worker.shutdown` whenever a test issued
    jobs it did not wait for: the render thread outlives the test, and one
    still solving when the next test starts will, sooner or later, run the
    cyclic garbage collector over this test's dead Tk objects off the main
    thread, which stalls or aborts Tk (see ``tests/conftest.py``).

    :param app: The applet whose worker to drain.
    :param timeout: Seconds to wait before giving up.
    :raises TimeoutError: If some panel's latest job has not reported in time.
    """
    targets = dict(app._worker.sequencer._latest)
    shown: dict[str, int] = {}
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(shown.get(p, -1) >= seq for p, seq in targets.items()):
            return
        try:
            result = app._worker.results.get(timeout=0.05)
        except queue.Empty:
            continue
        if app._worker.sequencer.is_stale(result.panel, result.seq):
            continue
        panel = app._panels.get(result.panel)
        if panel is not None:
            if result.error is not None:
                panel.show_error(str(result.error))
            else:
                panel.show(result.drawing)
        shown[result.panel] = result.seq
    raise TimeoutError(f"Render jobs still outstanding after {timeout} s: "
                       f"issued {targets}, shown {shown}.")
