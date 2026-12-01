"""
Parallel P-T map tracing: the same curves as the sequential tracers, in parallel.

Tracing the P-T map is the applet's dominant cost, and it is embarrassingly
parallel. Every phase triple's univariant curve, every phase pair's coincidence
curves and every phase's critical line is an independent search over the (P, T)
window -- no unit reads another's result -- so each is a *work unit* farmed out
to a worker process here. For the six-phase example 10 that is of order eighty
units across a ten-core machine.

Processes rather than threads, deliberately. Every unit hammers
``endmember.mu``, whose per-endmember memoisation cache
(:class:`~model.thermo.component.endmember`) is mutated on the hot path; sharing
one system across threads would race on it. A process pool hands each worker its
own unpickled copy of the system, so every cache is private and the solvers run
exactly as they do sequentially, just concurrently. Correctness is therefore
identical to the sequential path -- the physics runs unchanged inside each unit,
this module only decides *where* each runs.

The public :func:`trace_map` returns the same ``{family: [Track, ...]}`` the app
already consumes from the three sequential tracers, so it is a drop-in for
computing all three families at once. A univariant or coincidence unit runs the
very function the sequential ``trace_univariants`` / ``trace_coincidences`` /
``trace_critical`` loop over (``trace_univariant_triple`` /
``trace_coincidence_pair`` / ``trace_critical_phase``), so the two paths cannot
drift apart.

Univariant triples are the one family whose units share work. A triple's error
field is assembled from the common tangents of its phase pairs, and nearly all of
a unit's time is its seed scan, which samples every triple of a system at the same
grid points (:meth:`~model.curves.curve_tracer.CurveTracer.scan_grid`): the
window edges and the interior scan lines. The
sequential tracer shares those solves through one
:class:`~model.solvers.univariant.tangent_cache`; here, where each unit unpickles
its own system, :func:`trace_map` runs in two stages instead. First a
*pair-scan* unit per ordered pair and scan line solves that pair at the line's grid
points. Then each triple unit gets the solves for its pairs and prefills its
cache, so its scan only refines. Coincidence and critical units run alongside the
first stage. Tangents cross the process boundary with their phases replaced by
indices into the system (:func:`_detach`, :func:`_attach`), so every worker
rebinds them to its own phase objects and identities stay exact.
"""

from __future__ import annotations

import copy
import sys as _sys
from concurrent.futures import Executor, ProcessPoolExecutor
from typing import Any, Iterable, Optional

import numpy as np

from model.curves.curve_tracer import CurveTracer
from model.curves.track import Track
from model.thermo.system import binary_system

from .coincidence import (TANGENCY_TOL, trace_branch_coincidences,
                          trace_coincidence_pair)
from .critical import trace_critical_phase
from .tangent_list import tangent_list
from .univariant import (COINCIDENCE_TOL as UNIVARIANT_TOL, _admissible_tangents,
                         _phase_triples, tangent_cache, trace_univariant_triple,
                         univariant)

type num = np.number[Any]

FAMILIES: tuple[str, ...] = ("univariant", "coincidence", "critical")
"""The three P-T curve families :func:`trace_map` can compute, in draw order."""

type scan_rows = list[tuple[float, float, tangent_list]]
"""One ordered pair's admissible tangents at scan-grid points, as ``(P, T,
tangents)`` rows, with the tangents' phases detached (see :func:`_detach`)."""


# ---------------------------------------------------------------------------
# Worker side: one self-contained unit of tracing.
# ---------------------------------------------------------------------------
#
# A unit is a plain tuple so it pickles to a worker without this module's help:
# ``(family, system, window, resolution, payload)``. The system rides along with
# every unit rather than being seeded once per worker, because it is a kilobyte
# and pickling it per unit is lost in the noise beside the tracks pickled back;
# carrying it per unit is what lets a *persistent* pool serve one example after
# another without re-seeding. ``payload`` names which phases the unit traces, as
# indices into the system, so no phase object crosses the process boundary going
# in.


def _run_unit(unit: tuple) -> list[Track] | scan_rows:
    """Trace one work unit and tag its tracks, in a worker process.

    :param unit: ``(family, system, window, resolution, payload)``; ``payload``
        identifies the unit within ``family``: phase indices, and for a
        univariant unit the pair scans it prefills its cache from. The family
        ``"pair_scan"`` is the first stage of the univariant family (see
        :func:`_pair_scan_unit`).
    :type unit: tuple
    :return: The tracks this unit produced, each stability-tagged, or for a
             pair scan its rows.
    :rtype: list[Track] | scan_rows
    """
    family, system, window, resolution, payload = unit
    if family == "pair_scan":
        return _pair_scan_unit(system, window, resolution, payload)
    if family == "univariant":
        return _univariant_unit(system, window, resolution, payload)
    if family == "coincidence":
        return _coincidence_unit(system, window, resolution, payload)
    return _critical_unit(system, window, resolution, payload)


def _pair_scan_unit(system: binary_system, window, resolution,
                    payload: tuple[int, int, int]) -> scan_rows:
    """Solve one ordered phase pair at the grid points of one scan line.

    :param system: The system, unpickled in this worker.
    :type system: binary_system
    :param payload: ``(i, j, line)``: the ordered pair's phase indices and the
                    line's position in :meth:`CurveTracer.scan_grid
                    <model.curves.curve_tracer.CurveTracer.scan_grid>` -- a
                    window edge or an interior scan line.
    :type payload: tuple[int, int, int]
    :return: The pair's admissible tangents at each grid point of the line, with
             their phases detached.
    :rtype: scan_rows
    """
    i, j, line = payload
    grid = CurveTracer(_no_field, window, resolution).scan_grid()[line]
    return [(P, T, _detach(_admissible_tangents(system[i], system[j], P, T), system))
            for P, T in grid]


def _univariant_unit(system: binary_system, window, resolution,
                     payload: tuple[tuple[int, int, int],
                                    dict[tuple[int, int], scan_rows]]
                     ) -> list[Track]:
    """Trace and tag one phase triple's univariant curve.

    Runs :func:`model.solvers.univariant.trace_univariant_triple`, the same
    function :func:`~model.solvers.univariant.trace_univariants` loops over, on
    the phases named by the triple, with a tangent cache prefilled from the
    pair scans.

    :param system: The system, unpickled in this worker.
    :type system: binary_system
    :param payload: ``(triple, scans)``: the three phase indices, as
                    ``_phase_triples`` orders them, and the scans of the ordered
                    pairs the triple uses, keyed by index pair (empty to scan
                    unaided).
    :type payload: tuple[tuple[int, int, int], dict[tuple[int, int], scan_rows]]
    :return: The triple's tracks, each stability-tagged against the whole system.
    :rtype: list[Track]
    """
    triple, scans = payload
    cache = tangent_cache()
    for (i, j), rows in scans.items():
        for P, T, tangents in rows:
            cache.put(system[i], system[j], P, T, _attach(tangents, system))
    phases = tuple(system[i] for i in triple)
    return trace_univariant_triple(system, phases, window, resolution,
                                   tol=UNIVARIANT_TOL, cache=cache)


def _no_field(P: float, T: float) -> float:
    """Stand in for an error field where a tracer is built only for its grid.

    :param P: Pressure in Pa.
    :type P: float
    :param T: Temperature in K.
    :type T: float
    :return: Never returns.
    :rtype: float
    :raises RuntimeError: Always; nothing should evaluate it.
    """
    raise RuntimeError("the scan grid needs no error field")


def _detach(tangents: tangent_list, system: binary_system) -> tangent_list:
    """Copy tangents with their phases replaced by indices into the system.

    A tangent pickled with its phases would arrive bound to copies of them,
    distinct from the phases of the system it is used with; indices let the
    receiving worker rebind them to its own (:func:`_attach`).

    :param tangents: Tangents whose phases belong to ``system``.
    :type tangents: tangent_list
    :param system: The system the phases are found in, by identity.
    :type system: binary_system
    :return: Shallow copies with ``ph1`` and ``ph2`` holding phase indices.
    :rtype: tangent_list
    """
    index_of = {id(ph): k for k, ph in enumerate(system)}
    detached = []
    for t in tangents:
        t = copy.copy(t)
        t.ph1, t.ph2 = index_of[id(t.ph1)], index_of[id(t.ph2)]
        detached.append(t)
    return tangent_list(detached)


def _attach(tangents: tangent_list, system: binary_system) -> tangent_list:
    """Copy detached tangents with their indices rebound to a system's phases.

    Copies rather than rebinding in place, so the same detached rows can be
    attached for several triples in one process.

    :param tangents: Tangents from :func:`_detach`.
    :type tangents: tangent_list
    :param system: The system whose phases the indices name.
    :type system: binary_system
    :return: Shallow copies with ``ph1`` and ``ph2`` phases again.
    :rtype: tangent_list
    """
    attached = []
    for t in tangents:
        t = copy.copy(t)
        t.ph1, t.ph2 = system[t.ph1], system[t.ph2]
        attached.append(t)
    return tangent_list(attached)


def _coincidence_unit(system: binary_system, window, resolution,
                      pair: tuple[int, int] | tuple[int]) -> list[Track]:
    """Trace and tag one phase pair's, or one phase's sheets', coincidence curves.

    Runs :func:`model.solvers.coincidence.trace_coincidence_pair` for a pair --
    the interior tangency and the two endmember (degenerate) coincidences, each
    skipped when degenerate over the window -- or
    :func:`~model.solvers.coincidence.trace_branch_coincidences` for a single
    phase, the same functions
    :func:`~model.solvers.coincidence.trace_coincidences` calls.

    :param system: The system, unpickled in this worker.
    :type system: binary_system
    :param pair: The two phase indices, i < j; or one index, for the crossings
                 of that phase's own sheets.
    :type pair: tuple[int, int] | tuple[int]
    :return: The unit's tracks, each stability-tagged.
    :rtype: list[Track]
    """
    if len(pair) == 1:
        return trace_branch_coincidences(system, system[pair[0]], window,
                                         resolution, tol=TANGENCY_TOL)
    i, j = pair
    return trace_coincidence_pair(system, system[i], system[j], window,
                                  resolution, tol=TANGENCY_TOL)


def _critical_unit(system: binary_system, window, resolution,
                   payload: tuple[int]) -> list[Track]:
    """Trace and tag one phase's critical line.

    Calls :func:`model.solvers.critical.trace_critical_phase`, the per-phase
    body of :func:`~model.solvers.critical.trace_critical`.

    :param system: The system, unpickled in this worker.
    :type system: binary_system
    :param payload: The single phase index, as a one-tuple.
    :type payload: tuple[int]
    :return: The phase's critical tracks, each stability-tagged.
    :rtype: list[Track]
    """
    (i,) = payload
    return trace_critical_phase(system, system[i], window, resolution)


# ---------------------------------------------------------------------------
# Driver side: enumerate the units and fan them out.
# ---------------------------------------------------------------------------


def _units(system: binary_system, window, resolution,
           families: Iterable[str]) -> list[tuple]:
    """Enumerate every work unit for the requested families.

    The univariant triples are taken straight from
    :func:`model.solvers.univariant._phase_triples` -- the one source of truth
    for which triples exist -- and converted to indices by identity, since that
    function builds its triples from the system's own phase objects. The
    coincidence pairs (``i < j``), then the phases with more than one sheet
    (payload ``(i,)``), and the critical singletons (each phase) match the
    trivial loops in their sequential tracers.

    :param system: The system whose phases are combined.
    :type system: binary_system
    :param families: Which families to enumerate units for.
    :type families: Iterable[str]
    :return: One ``(family, system, window, resolution, payload)`` tuple per
             unit. Univariant units carry no pair scans yet; :func:`trace_map`
             adds them.
    :rtype: list[tuple]
    """
    n = len(system)
    fam = set(families)
    units: list[tuple] = []

    if "univariant" in fam:
        index_of = {id(system[i]): i for i in range(n)}
        for triple in _phase_triples(system):
            payload = tuple(index_of[id(ph)] for ph in triple)
            units.append(("univariant", system, window, resolution, (payload, {})))
    if "coincidence" in fam:
        for i in range(n):
            for j in range(i + 1, n):
                units.append(("coincidence", system, window, resolution, (i, j)))
        for i in range(n):
            if len(system[i].branches()) > 1:
                units.append(("coincidence", system, window, resolution, (i,)))
    if "critical" in fam:
        for i in range(n):
            units.append(("critical", system, window, resolution, (i,)))

    return units


def _pairs_of(system: binary_system, triple: tuple[int, int, int]
              ) -> list[tuple[int, int]]:
    """List the ordered index pairs a triple's error field solves.

    :param system: The system the indices refer to.
    :type system: binary_system
    :param triple: Three phase indices.
    :type triple: tuple[int, int, int]
    :return: The pairs, in the order the field visits them.
    :rtype: list[tuple[int, int]]
    """
    index_of = {id(ph): k for k, ph in enumerate(system)}
    field = univariant(*(system[k] for k in triple))
    return [(index_of[id(a)], index_of[id(b)]) for a, b in field._distinct_pairs()]


def trace_map(
    system: binary_system,
    window: tuple[num, num, num, num],
    resolution: tuple[num, num],
    families: Iterable[str] = FAMILIES,
    *,
    executor: Optional[Executor] = None,
    max_workers: Optional[int] = None,
) -> dict[str, list[Track]]:
    """Trace the requested P-T curve families in parallel.

    A drop-in for calling :func:`~model.solvers.univariant.trace_univariants`,
    :func:`~model.solvers.coincidence.trace_coincidences` and
    :func:`~model.solvers.critical.trace_critical` together: it returns the same
    ``{family: [Track, ...]}`` mapping, having farmed every phase triple, pair
    and singleton out to worker processes.

    :param system: Binary system whose phases are searched.
    :type system: binary_system
    :param window: Search box (P_min, T_min, P_max, T_max) in Pa and K.
    :type window: tuple[num, num, num, num]
    :param resolution: Marching step (pixel_width, pixel_height) in Pa and K.
    :type resolution: tuple[num, num]
    :param families: Which families to compute; defaults to all three.
    :type families: Iterable[str]
    :param executor: A process pool to submit units to. When ``None`` a
        temporary :class:`~concurrent.futures.ProcessPoolExecutor` is created for
        the call and shut down after; pass a persistent one to avoid the
        per-call worker-spawn cost across repeated traces. A thread pool must not
        be passed: workers mutate their system's ``mu`` cache and rely on process
        isolation for it.
    :type executor: Optional[concurrent.futures.Executor]
    :param max_workers: Worker count for the temporary pool; ignored when
        ``executor`` is given. ``None`` lets the pool choose (one per CPU).
    :type max_workers: Optional[int]
    :return: The traced curves, keyed by family in :data:`FAMILIES` order.
    :rtype: dict[str, list[Track]]
    """
    ordered = [f for f in FAMILIES if f in set(families)]
    results: dict[str, list[Track]] = {f: [] for f in ordered}

    units = _units(system, window, resolution, ordered)
    if not units:
        return results
    triples = [u for u in units if u[0] == "univariant"]
    others = [u for u in units if u[0] != "univariant"]
    pairs = sorted({pair for u in triples for pair in _pairs_of(system, u[4][0])})
    lines = len(CurveTracer(_no_field, window, resolution).scan_grid())
    scans = [("pair_scan", system, window, resolution, (i, j, line))
             for i, j in pairs for line in range(lines)]

    own_pool = executor is None
    pool = ProcessPoolExecutor(max_workers=max_workers) if own_pool else executor
    try:
        # The pair scans go first, the other families' units after them, so the
        # triples, which wait on the scans, are held up as little as possible.
        scanned = [pool.submit(_run_unit, unit) for unit in scans]
        traced = [pool.submit(_run_unit, unit) for unit in others]
        rows: dict[tuple[int, int], scan_rows] = {pair: [] for pair in pairs}
        for unit, future in zip(scans, scanned):
            rows[unit[4][:2]].extend(future.result())
        triples = [(family, sys_, w, r,
                    (triple, {pair: rows[pair] for pair in _pairs_of(system, triple)}))
                   for family, sys_, w, r, (triple, _) in triples]
        traced = [pool.submit(_run_unit, unit) for unit in triples] + traced
        for unit, future in zip(triples + others, traced):
            results[unit[0]].extend(future.result())
    finally:
        if own_pool:
            pool.shutdown()

    return results


if __name__ == "__main__":
    _sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
