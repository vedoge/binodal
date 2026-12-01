"""
End-to-end smoke test of the assembled control panel.

Builds the real Tk widget tree and a real render thread, without ever calling
``mainloop`` -- ``root.update()`` is pumped by hand in a bounded loop instead,
so the test can wait for the render thread's results without blocking on the
event loop forever.

Runs everywhere now that the live applet is matplotlib-backed: no Wolfram
kernel sits anywhere in this path any more, so the ``wolfram`` marker and its
skip are gone along with the 90-second cold-kernel timeout they existed for.
"""

from __future__ import annotations

import time
import tkinter as tk

import pytest

from app.app import binodal_app

_TIMEOUT_S = 20.0
"""Generous for a P-T trace across a process pool; no kernel to wait on."""


def test_selecting_an_example_renders_all_four_panels():
    root = tk.Tk()
    root.withdraw()
    try:
        app = binodal_app(root)
        app._on_example(2)  # two phases, continuous solution: a fast example

        deadline = time.monotonic() + _TIMEOUT_S
        while time.monotonic() < deadline:
            root.update()
            if all(panel._drawing is not None for panel in app._panels.values()):
                break
            time.sleep(0.05)
        else:
            pytest.fail("Timed out waiting for all four panels to render")

        for key, panel in app._panels.items():
            assert panel._drawing is not None, f"{key} panel never received a drawing"
        # The GX panel always draws at least one phase curve; a real check
        # that a drawing, not just an empty placeholder, made it to the Axes.
        assert len(app._gx._ax.lines) > 0
    finally:
        app._worker.shutdown()
        root.destroy()


def test_macos_quit_shuts_the_process_pool_down():
    """Cmd-Q must take the same shutdown path as closing the window.

    Left to Tk's default, a macOS quit exits from C and the pool's workers
    outlive the applet.
    """
    root = tk.Tk()
    root.withdraw()
    app = binodal_app(root)
    pool = app._worker.map_pool()
    workers = list(pool.map(abs, range(4)))
    assert workers
    processes = list(pool._processes.values())

    root.tk.call("::tk::mac::Quit")

    assert app._worker._closed
    for process in processes:
        process.join(timeout=10.0)
        assert not process.is_alive()
