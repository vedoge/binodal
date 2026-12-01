"""
``tangent_list`` as a container.

``tests/test_tangent_list.py`` covers phase-pair lookup and the ``+=``
overloads. This module covers the rest of the sequence protocol, where
``tangent_list`` deliberately narrows what stock ``UserList`` allows.

Two properties matter downstream. The type guard has to hold on *every* write
path, not only on ``+=``: a plain list slipping in through ``append`` or item
assignment would surface far away, as an ``AttributeError`` inside a hull
construction that has no idea where the bad element came from. And slicing has
to return a ``tangent_list`` rather than a plain list, since callers slice a
scan and then keep querying the result with ``between``.
"""

from __future__ import annotations

import pytest

from model.solvers.common_tangent import common_tangent
from tests.conftest import solved_tangent
from model.solvers.tangent_list import tangent_list

P_TEST = 1.0e5
T_TEST = 400.0

NOT_TANGENTS = [None, 5, 1.5, "tangent", object(), [], {}]
NOT_TANGENT_IDS = ["NoneType", "int", "float",
                   "str", "plain-object", "list", "dict"]


@pytest.fixture
def tangent(phase_symmetric) -> common_tangent:
    """A converged self-tangent to use as list content."""
    ph = phase_symmetric
    x1, x2 = ph.minima(P_TEST, T_TEST)
    result = solved_tangent(ph, ph, x1, x2, P_TEST, T_TEST)
    assert result.valid, "fixture must produce a valid common tangent"
    return result


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_constructed_empty_by_default():
    """A tangent_list built with no argument starts empty."""
    assert len(tangent_list()) == 0


def test_none_is_accepted_as_an_empty_collection():
    """
    ``tangents=None`` means "no tangents", which is what ``build_tangents``
    passes when it starts an accumulation.
    """
    assert len(tangent_list(tangents=None)) == 0


def test_constructed_from_an_iterable_of_tangents(tangent):
    """Any iterable of tangents seeds the list, not just another tangent_list."""
    from_list = tangent_list([tangent, tangent])
    from_generator = tangent_list(t for t in (tangent, tangent))
    assert len(from_list) == len(from_generator) == 2


def test_construction_validates_its_contents(tangent):
    """
    The constructor routes through ``append``, so a bad element is rejected at
    construction rather than sitting in the list until something reads it.
    """
    with pytest.raises(TypeError):
        tangent_list([tangent, "not a tangent"])


# ---------------------------------------------------------------------------
# append
# ---------------------------------------------------------------------------


def test_append_adds_a_tangent(tangent):
    """``append`` stores the object itself, not a copy."""
    tangents = tangent_list()
    tangents.append(tangent)
    assert len(tangents) == 1 and tangents[0] is tangent


@pytest.mark.parametrize("bad", NOT_TANGENTS, ids=NOT_TANGENT_IDS)
def test_append_rejects_non_tangents(bad):
    """Only common_tangent objects may enter the list."""
    with pytest.raises(TypeError, match="common_tangent"):
        tangent_list().append(bad)


def test_rejected_append_leaves_the_list_unmodified(tangent):
    """A rejected append must not partially mutate the list."""
    tangents = tangent_list([tangent])
    with pytest.raises(TypeError):
        tangents.append(None)
    assert len(tangents) == 1 and tangents[0] is tangent


# ---------------------------------------------------------------------------
# Item access and assignment
# ---------------------------------------------------------------------------


def test_integer_indexing_returns_the_tangent_itself(tangent):
    """An integer index yields a common_tangent, not a one-element list."""
    tangents = tangent_list([tangent])
    assert isinstance(tangents[0], common_tangent)
    assert tangents[0] is tangent


def test_negative_indexing_reaches_the_last_tangent(tangent, phase_ideal):
    """Negative indices behave as they do on a plain list."""
    other = solved_tangent(phase_ideal, phase_ideal,
                           0.2, 0.8, P_TEST, T_TEST)
    tangents = tangent_list([tangent, other])
    assert tangents[-1] is other


def test_slicing_returns_a_tangent_list(tangent):
    """
    A slice stays a tangent_list, so ``between`` and ``+=`` remain available on
    the result. Stock UserList slicing would hand back a plain list here.
    """
    tangents = tangent_list([tangent, tangent, tangent])
    sliced = tangents[1:]
    assert isinstance(sliced, tangent_list)
    assert len(sliced) == 2


def test_a_slice_is_a_copy_not_a_view(tangent):
    """Mutating a slice must not reach back into the list it came from."""
    tangents = tangent_list([tangent, tangent])
    sliced = tangents[:]
    sliced.append(tangent)
    assert len(tangents) == 2 and len(sliced) == 3


def test_empty_slice_is_still_a_tangent_list(tangent):
    """An empty slice keeps the type, so downstream code needs no special case."""
    sliced = tangent_list([tangent])[2:]
    assert isinstance(sliced, tangent_list) and len(sliced) == 0


def test_item_assignment_replaces_a_tangent(tangent, phase_ideal):
    """Assigning at an index overwrites in place."""
    other = solved_tangent(phase_ideal, phase_ideal,
                           0.2, 0.8, P_TEST, T_TEST)
    tangents = tangent_list([tangent])
    tangents[0] = other
    assert tangents[0] is other and len(tangents) == 1


@pytest.mark.parametrize("bad", NOT_TANGENTS, ids=NOT_TANGENT_IDS)
def test_item_assignment_rejects_non_tangents(tangent, bad):
    """
    The type guard covers assignment as well as append -- otherwise a bad
    element could be written over a good one and bypass every other check.
    """
    tangents = tangent_list([tangent])
    with pytest.raises(TypeError, match="common_tangent"):
        tangents[0] = bad


def test_rejected_assignment_leaves_the_original_in_place(tangent):
    """A refused assignment must not destroy the tangent that was already there."""
    tangents = tangent_list([tangent])
    with pytest.raises(TypeError):
        tangents[0] = None
    assert tangents[0] is tangent


# ---------------------------------------------------------------------------
# Iteration and emptiness
# ---------------------------------------------------------------------------


def test_iterates_in_insertion_order(tangent, phase_ideal):
    """Order is preserved: scans accumulate tangents and later read them back."""
    other = solved_tangent(phase_ideal, phase_ideal,
                           0.2, 0.8, P_TEST, T_TEST)
    assert list(tangent_list([tangent, other])) == [tangent, other]


def test_an_empty_list_is_falsy_and_a_populated_one_is_truthy(tangent):
    """
    Truthiness follows length, which is how callers ask "did this scan find
    anything" without reaching for ``len``.
    """
    assert not tangent_list()
    assert tangent_list([tangent])


# ---------------------------------------------------------------------------
# add_unique
# ---------------------------------------------------------------------------


def test_add_unique_keeps_a_new_valid_tangent(tangent):
    tangents = tangent_list()
    assert tangents.add_unique(tangent) is True
    assert list(tangents) == [tangent]


def test_add_unique_rejects_a_second_copy_of_the_same_tangent(tangent, phase_symmetric):
    """Distinct seeds converging on one root must not be stored twice.

    The second object is solved independently, so it agrees with the first
    only to solver precision -- which is exactly the case ``same_as`` exists
    to recognise.
    """
    ph = phase_symmetric
    x1, x2 = ph.minima(P_TEST, T_TEST)
    again = solved_tangent(ph, ph, x1, x2, P_TEST, T_TEST)
    assert again is not tangent and again.same_as(tangent)

    tangents = tangent_list()
    tangents.add_unique(tangent)
    assert tangents.add_unique(again) is False
    assert len(tangents) == 1


def test_add_unique_drops_an_invalid_tangent(phase_ideal):
    """A solve that did not converge carries no geometry worth keeping.

    Keeping it would also defeat the de-duplication, since ``same_as`` reports
    any two degenerate tangents as the same one.
    """
    failed = solved_tangent(phase_ideal, phase_ideal,
                            0.2, 0.8, P_TEST, T_TEST)
    assert not failed.valid, "fixture must fail to converge"

    tangents = tangent_list()
    assert tangents.add_unique(failed) is False
    assert len(tangents) == 0


def test_add_unique_keeps_distinct_tangents_between_the_same_phases(
        phase_symmetric, tangent):
    """Same phases, different compositions: two tangents, not one."""
    ph = phase_symmetric
    shifted = common_tangent.__new__(common_tangent)
    shifted.__dict__.update(tangent.__dict__)
    shifted.x1 = tangent.x1 + 0.01

    tangents = tangent_list()
    tangents.add_unique(tangent)
    assert tangents.add_unique(shifted) is True
    assert len(tangents) == 2


@pytest.mark.parametrize("bad", NOT_TANGENTS, ids=NOT_TANGENT_IDS)
def test_add_unique_enforces_the_same_type_guard_as_append(bad):
    with pytest.raises(TypeError):
        tangent_list().add_unique(bad)
