"""
The render worker's lanes (``app.worker.render_worker``): one per panel, so a
slow job on one panel never holds up another's, while each panel's own jobs
still run in submission order.
"""

from __future__ import annotations

import queue
import threading

import pytest

from app.worker import render_worker

_TIMEOUT_S = 20.0


def _results(worker: render_worker, n: int) -> list:
    return [worker.results.get(timeout=_TIMEOUT_S) for _ in range(n)]


def test_a_slow_job_on_one_panel_does_not_block_another():
    worker = render_worker()
    released = threading.Event()
    try:
        worker.submit("tx", lambda: released.wait(_TIMEOUT_S) and "slow")
        worker.submit("tp", lambda: "fast")
        first = worker.results.get(timeout=_TIMEOUT_S)
        assert first.panel == "tp", "the fast panel waited behind the slow one"
        released.set()
        assert worker.results.get(timeout=_TIMEOUT_S).drawing == "slow"
    finally:
        released.set()
        worker.shutdown()


def test_one_panels_jobs_run_in_submission_order():
    """What app.app's late-read caches (state.tracks, state.tx_section) rely on."""
    worker = render_worker()
    started, released = threading.Event(), threading.Event()
    log: list[str] = []
    try:
        def first():
            started.set()
            released.wait(_TIMEOUT_S)
            log.append("first")
            return "first"

        def second():
            log.append("second")
            return "second"

        worker.submit("tp", first)
        assert started.wait(_TIMEOUT_S)
        worker.submit("tp", second)  # queued behind first, on the same lane
        released.set()
        _results(worker, 2)
        assert log == ["first", "second"]
    finally:
        released.set()
        worker.shutdown()


def test_offload_runs_in_another_process_and_returns_its_result():
    import os

    worker = render_worker()
    try:
        assert worker.offload(os.getpid) != os.getpid()
        assert worker.offload(divmod, 7, 3) == (2, 1)
    finally:
        worker.shutdown()


def test_offload_reraises_the_solve_s_exception():
    worker = render_worker()
    try:
        with pytest.raises(ZeroDivisionError):
            worker.offload(divmod, 1, 0)
    finally:
        worker.shutdown()


def test_nothing_runs_after_shutdown():
    worker = render_worker()
    worker.shutdown()
    worker.submit("tp", lambda: "late")
    with pytest.raises(queue.Empty):
        worker.results.get(timeout=0.5)
    with pytest.raises(RuntimeError):
        worker.map_pool()
