"""
``binary_system`` as the container the equilibrium algorithms iterate over.

The system is the only object ``build_tangents`` sees: it walks the phases with
``enumerate`` and indexes into them, so the container protocol here is load
bearing even though the class itself is small. Two properties matter. Iteration
must yield the phase objects themselves, since a tangent stores the phase it was
built from and ``tangent_list.between`` later identifies it. And the phases must
come back in the order they were given, because a pairwise scan that indexes by
position would otherwise pair the wrong curves.

A system holding the same phase twice, or two phases that compare equal, is
allowed: ``binary_phase.__eq__`` is a value comparison, and the container is not
where that distinction is resolved.
"""

from __future__ import annotations

import pytest

from model.thermo.phase import binary_phase
from model.thermo.system import binary_system
from tests.conftest import W_REGULAR, constant_excess


def test_empty_system_has_no_phases():
    """
    A system with no phases is legal and reports zero length.

    ``build_tangents`` iterates over the system, so an empty one is the trivial
    input that has to fall through the scan rather than raise.
    """
    assert len(binary_system()) == 0


def test_a_single_phase_system_reports_one_phase(phase_regular):
    """One phase in, one phase out."""
    assert len(binary_system(phase_regular)) == 1


def test_length_counts_every_phase(phase_regular, phase_ideal, phase_symmetric):
    """Length is the phase count, which is what a pairwise scan bounds itself by."""
    assert len(binary_system(phase_regular, phase_ideal, phase_symmetric)) == 3


def test_indexing_returns_the_phase_object_itself(phase_regular, phase_ideal):
    """
    Indexing yields the stored object, not a copy.

    A tangent holds a reference to the phase it connects, and ``between``
    matches on it, so a copy here would silently break lookup for any phase
    whose equality is value based.
    """
    system = binary_system(phase_regular, phase_ideal)
    assert system[0] is phase_regular
    assert system[1] is phase_ideal


def test_indexing_preserves_construction_order(phase_regular, phase_ideal, phase_symmetric):
    """
    Positional order matches the constructor's argument order.

    A pairwise scan visits phases by index, so a container that reordered them
    would still produce tangents -- just between the wrong pairs.
    """
    phases = (phase_regular, phase_ideal, phase_symmetric)
    system = binary_system(*phases)
    assert [system[i] for i in range(len(system))] == list(phases)


def test_negative_indexing_reaches_the_last_phase(phase_regular, phase_ideal):
    """Indexing delegates to the underlying list, negative indices included."""
    assert binary_system(phase_regular, phase_ideal)[-1] is phase_ideal


def test_indexing_out_of_range_raises(phase_regular):
    """An out-of-range index raises rather than returning a sentinel."""
    with pytest.raises(IndexError):
        binary_system(phase_regular)[5]


def test_iteration_yields_the_phases_in_order(phase_regular, phase_ideal):
    """
    Iteration is how ``build_tangents`` reaches the phases, and it must give the
    same objects in the same order as indexing.
    """
    system = binary_system(phase_regular, phase_ideal)
    assert list(system) == [phase_regular, phase_ideal]


def test_iteration_can_be_restarted(phase_regular, phase_ideal):
    """
    ``__iter__`` returns a fresh iterator each call.

    A nested pairwise scan iterates the same system in both loops, so a system
    that handed back a single exhausted iterator would visit nothing on the
    inner pass.
    """
    system = binary_system(phase_regular, phase_ideal)
    assert list(system) == list(system)
    assert [[a is b for b in system] for a in system] == [
        [True, False], [False, True]]


def test_iterating_an_empty_system_yields_nothing():
    """The empty system iterates zero times rather than raising."""
    assert list(binary_system()) == []


def test_a_phase_may_appear_twice(phase_regular):
    """
    Storing the same phase twice is allowed; deduplication is not the
    container's job, and a scan is entitled to see the repeat.
    """
    system = binary_system(phase_regular, phase_regular)
    assert len(system) == 2
    assert system[0] is system[1]


def test_distinct_but_equal_phases_are_both_kept(comp_a, comp_b):
    """
    ``binary_phase.__eq__`` compares by value, so two separately constructed but
    identical phases are equal. The system still stores both: it is a list, not
    a set, and collapsing them would change what a scan is asked to do.
    """
    first = binary_phase(comp_a, comp_b, constant_excess(W_REGULAR))
    second = binary_phase(comp_a, comp_b, constant_excess(W_REGULAR))
    assert first == second, "fixture assumption: the two phases compare equal"

    system = binary_system(first, second)
    assert len(system) == 2
    assert system[0] is first and system[1] is second
