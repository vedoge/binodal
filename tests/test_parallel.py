"""
The parallel P-T map trace, :func:`model.solvers.parallel.trace_map`.

It promises the sequential tracers' output exactly, only computed in worker
processes; its univariant family runs in two stages, pair scans and then triples
prefilled from them, with tangents crossing the process boundary detached from
their phases. Both halves of that promise are tested: the round trip binds
tangents to the receiving system's own phases, and the map equals the three
sequential tracers track for track and flag for flag.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import pytest

from model.examples import example
from model.solvers.coincidence import trace_coincidences
from model.solvers.critical import trace_critical
from model.solvers.parallel import _attach, _detach, trace_map
from model.solvers.univariant import _admissible_tangents, trace_univariants

WINDOW = (1.0e5, 298.15, 2.0e9, 4000.0)
RESOLUTION = ((WINDOW[2] - WINDOW[0]) / 100.0, (WINDOW[3] - WINDOW[1]) / 100.0)


def test_detached_tangents_reattach_to_the_receiving_system():
    """
    A tangent's phases become indices and then the phases of whichever system
    attaches them: here an equal but distinct copy, as a worker holds.
    """
    system, copy_of_system = example(5), example(5)
    liquid, olivine = system[0], system[1]
    # Two tangents here, one with each phase on the left foot.
    tangents = _admissible_tangents(liquid, olivine, 5.0e8, 1400.0)
    assert len(tangents) == 2
    detached = _detach(tangents, system)
    assert {t.ph1 for t in detached} | {t.ph2 for t in detached} <= {0, 1}
    attached = _attach(detached, copy_of_system)
    for original, rebound in zip(tangents, attached):
        assert rebound.ph1 is copy_of_system[system.list_of_phases.index(original.ph1)]
        assert rebound.ph2 is copy_of_system[system.list_of_phases.index(original.ph2)]
        assert (rebound.x1, rebound.x2) == (original.x1, original.x2)
    # Attaching copies: the detached rows can serve another triple.
    assert _attach(detached, system)[0].ph1 in (liquid, olivine)


def _tag(track) -> list:
    """A track's tag with phases by name: phase equality compares components by
    identity, which a worker's unpickled copy does not share. Coincidence tags
    also carry an endmember composition, kept as it is."""
    return [getattr(entry, "name", entry) for entry in track.phases]


@pytest.mark.parametrize("number", [5, 7])
def test_trace_map_equals_the_sequential_tracers(number):
    """Every family, track for track, point for point and flag for flag."""
    system = example(number)
    expected = {"univariant": trace_univariants(system, WINDOW, RESOLUTION),
                "coincidence": trace_coincidences(system, WINDOW, RESOLUTION),
                "critical": trace_critical(system, WINDOW, RESOLUTION)}
    with ProcessPoolExecutor(max_workers=2) as pool:
        mapped = trace_map(system, WINDOW, RESOLUTION, executor=pool)
    assert mapped.keys() == expected.keys()
    for family, tracks in expected.items():
        assert len(mapped[family]) == len(tracks)
        for one, other in zip(mapped[family], tracks):
            assert one.points == other.points
            assert list(one.stable) == list(other.stable)
            assert _tag(one) == _tag(other)
