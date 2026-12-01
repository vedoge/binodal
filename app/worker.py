"""
The render threads: the one place ``app/`` runs a model solve off the Tk
mainloop.

:class:`render_worker` gives every panel its own *lane* -- a background thread
draining that panel's queue of :class:`~app.state.render_job` requests.
Everything a job needs -- sampling a phase's Gibbs curve, sweeping a section,
tracing the P-T map, and finally building the :class:`~plotting.drawing.drawing`
to show -- runs there, never on the Tk mainloop, so a slow solve never freezes
the control panel. A job superseded by a later one for the same panel is
dropped before it runs, via :class:`~app.state.job_sequencer`, so a flurry of
clicks on the TP panel does not leave a backlog of stale renders to work
through.

Why one lane per panel rather than one thread for everything: a click on the
TP panel queues a near-instant marker redraw and G-X curve alongside two
section sweeps and, with the surface window open, a 3-D solve that can each
take seconds. On a single thread the marker waited behind all of them. Lanes
keep each panel's own jobs strictly in submission order -- which is all the
late-read caches in :mod:`app.app` (``state.tracks``, ``state.tx_section``,
...) rely on, since each is written and read by one panel's jobs only -- while
letting different panels finish independently.

Lanes alone do not add parallelism: the solves are pure Python and hold the
GIL. The heavy ones therefore run in the shared process pool
(:meth:`render_worker.map_pool`) -- either whole, through
:meth:`render_worker.offload`, or split up by a solver that takes an
``executor`` (the P-T trace, a section sweep) -- and the lane thread merely
waits on the result.
"""

from __future__ import annotations

import queue
import threading
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Optional, TypeVar

from app.state import job_sequencer, render_job, render_result

THREAD_NAME = "binodal-render"
"""The name every render thread carries, so a test harness (or a debugger)
can find the ones still running; see ``tests/conftest.py``."""

_R = TypeVar("_R")


class render_worker:
    """One background lane per panel, serialising that panel's solves off the Tk thread.

    :ivar sequencer: Tracks which job is current for each panel.
    :ivar results: Completed (or failed) jobs from every lane, polled by the
        Tk thread.
    """

    sequencer: job_sequencer
    results: "queue.Queue[render_result]"

    def __init__(self) -> None:
        """Set up an idle worker; each panel's lane starts on its first job."""
        self.sequencer = job_sequencer()
        self.results = queue.Queue()
        self._lanes: dict[str, "queue.Queue[Optional[render_job]]"] = {}
        self._pool: Optional[ProcessPoolExecutor] = None
        self._pool_lock = threading.Lock()
        self._closed = False

    def map_pool(self) -> ProcessPoolExecutor:
        """Return the process pool heavy solves fan their work out to.

        Created on first use rather than in ``__init__``: spinning up one worker
        per CPU costs a second or two, and paying it lazily keeps app startup
        snappy. The pool is persistent thereafter, so that cost is paid once and
        every later solve reuses the warm workers. Several lanes may reach for it
        at once, so construction is guarded by a lock.

        Refused after :meth:`shutdown`: a job a lane is finishing when the
        window closes may still reach for the pool, and a fresh one started then
        would never be shut down -- its workers would outlive the process that
        started them.

        :return: The shared, persistent process pool.
        :rtype: concurrent.futures.ProcessPoolExecutor
        :raises RuntimeError: If the worker has been shut down.
        """
        with self._pool_lock:
            if self._closed:
                raise RuntimeError("The render worker has been shut down; no process "
                                   "pool is started after that.")
            if self._pool is None:
                self._pool = ProcessPoolExecutor()
            return self._pool

    def offload(self, fn: Callable[..., _R], *args: Any, **kwargs: Any) -> _R:
        """Run one solve in the process pool and wait for its result.

        Called from inside a job's ``build``, on a lane thread, for any solve
        long enough to be worth running truly in parallel with the other
        panels'. ``fn`` and every argument must be picklable -- a module-level
        function and a model object, not a closure -- and the result comes back
        as a copy: anything in it that refers to a model object refers to the
        copy that travelled with it (a :class:`~model.solvers.section.section`
        carries its own ``system``), not to the caller's.

        :param fn: The module-level function to run.
        :type fn: Callable[..., _R]
        :param args: Positional arguments for ``fn``.
        :type args: Any
        :param kwargs: Keyword arguments for ``fn``.
        :type kwargs: Any
        :return: Whatever ``fn`` returned.
        :rtype: _R
        :raises RuntimeError: If the worker has been shut down.
        :raises Exception: Whatever ``fn`` raised, re-raised here.
        """
        return self.map_pool().submit(fn, *args, **kwargs).result()

    def shutdown(self) -> None:
        """Stop every lane and tear down the process pool.

        Every job still queued is discarded, and each lane exits once the job
        it is running, if any, returns -- it is not interrupted, since a model
        solve has no safe point to stop at, but nothing further is started. A
        render thread left solving after its window is gone is not merely
        wasted work: it is where Python's cyclic garbage collector then runs,
        and a Tk object finalised there, off the thread that owns its
        interpreter, stalls or aborts Tk.

        Idempotent, so it is safe to call on window close whether or not any
        example was loaded. ``concurrent.futures`` also registers its own
        interpreter-exit hook, so a caller that forgets this still does not leak
        workers; this just makes the teardown prompt and explicit.

        :return: None.
        :rtype: None
        """
        with self._pool_lock:
            self._closed = True
            pool, self._pool = self._pool, None
        for jobs in self._lanes.values():
            while True:
                try:
                    jobs.get_nowait()
                except queue.Empty:
                    break
            jobs.put(None)
        if pool is not None:
            pool.shutdown()

    def submit(self, panel: str, build) -> int:
        """Queue a job on a panel's lane, superseding any job already queued for it.

        Called only from the Tk thread, which is what lets the lane table go
        unlocked. After :meth:`shutdown` the job is accepted but never run.

        :param panel: Which panel the job renders ("tp", "gx", "tx", "px" or
            "fes").
        :type panel: str
        :param build: Called on the panel's lane with no arguments, to produce
            the :class:`~plotting.drawing.drawing` to show.
        :type build: Callable[[], Any]
        :return: The job's sequence number, for callers that want to
            recognise their own result later (the Tk thread does not need
            to; it just shows whatever the latest result for a panel is).
        :rtype: int
        """
        seq = self.sequencer.next(panel)
        if self._closed:
            return seq
        jobs = self._lanes.get(panel)
        if jobs is None:
            jobs = self._lanes[panel] = queue.Queue()
            threading.Thread(target=self._run, args=(jobs,), daemon=True,
                             name=THREAD_NAME).start()
        jobs.put(render_job(panel=panel, seq=seq, build=build))
        return seq

    def _run(self, jobs: "queue.Queue[Optional[render_job]]") -> None:
        """Drain one panel's job queue until shut down.

        :param jobs: The lane's own queue.
        :type jobs: queue.Queue
        :return: None.
        :rtype: None
        """
        while True:
            job = jobs.get()
            if job is None:  # shutdown's sentinel
                return
            if self.sequencer.is_stale(job.panel, job.seq):
                continue
            self.results.put(self._render(job))

    def _render(self, job: render_job) -> render_result:
        """Build one job's drawing, catching whatever it raises.

        A failure is reported through :class:`~app.state.render_result`
        rather than left to crash the lane, since one panel's pathological
        state point (a tangent solve that fails to converge, a window with no
        phases) should not silence every render after it.

        :param job: The job to run.
        :type job: render_job
        :return: The outcome, successful or not.
        :rtype: render_result
        """
        try:
            return render_result(panel=job.panel, seq=job.seq, drawing=job.build())
        except Exception as exc:  # noqa: BLE001 -- reported, not swallowed
            return render_result(panel=job.panel, seq=job.seq, error=exc)
