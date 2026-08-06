"""
Lookup behaviour of ``tangent_list``.

``tangent_list.between`` is how every downstream consumer asks "which tangents
connect these two phases", and it identifies phases with ``binary_phase.__eq__``.
That makes phase equality part of this module's contract: a lookup must return
the tangents of the phases asked for and no others.
"""

from __future__ import annotations

import pytest

from model.solvers.common_tangent import common_tangent
from model.solvers.tangent_list import tangent_list
from model.thermo.phase import binary_phase
from tests.conftest import W_REGULAR

P_TEST = 1.0e5
T_TEST = 400.0


@pytest.fixture
def self_tangent(phase_symmetric):
    """
    The miscibility-gap tangent of the symmetric phase at 400 K.

    With identical endmembers the tangent is horizontal and its two ends are the
    canyon minima, so the seeds are already the answer and the solve is
    unambiguous.
    """
    x1 = phase_symmetric.min_1(P_TEST, T_TEST)
    x2 = phase_symmetric.min_2(P_TEST, T_TEST)
    tangent = common_tangent(phase_symmetric, phase_symmetric,
                             x1, x2, 0.5, P_TEST, T_TEST)
    assert tangent.stable, "fixture must produce a valid common tangent"
    return tangent


def test_between_finds_a_self_tangent(phase_symmetric, self_tangent):
    """A self-tangent is looked up by passing the same phase twice."""
    tangents = tangent_list([self_tangent])
    assert len(tangents.between(phase_symmetric, phase_symmetric)) == 1


def test_between_ignores_a_phase_with_a_different_mixing_parameter(
        phase_symmetric, self_tangent, comp_a):
    """
    A phase differing only in its interaction parameter is a different phase, so
    its lookup must come back empty -- from either argument order. An asymmetric
    ``binary_phase.__eq__`` shows up here as a tangent that belongs to one phase
    being reported for another.
    """
    tangents = tangent_list([self_tangent])
    for W in (0.5 * W_REGULAR, 2.0 * W_REGULAR):
        other = binary_phase(comp_a, comp_a, W)
        assert len(tangents.between(other, other)) == 0
        assert len(tangents.between(other, phase_symmetric)) == 0
        assert len(tangents.between(phase_symmetric, other)) == 0


def test_between_is_order_independent(phase_regular, phase_symmetric, self_tangent):
    """
    ``common_tangent.validate`` may swap ph1 and ph2 to keep x1 < x2, so a lookup
    must not depend on the order the phases are passed in.
    """
    tangents = tangent_list([self_tangent])
    assert (len(tangents.between(phase_symmetric, phase_regular))
            == len(tangents.between(phase_regular, phase_symmetric)))


def test_between_returns_a_tangent_list(phase_symmetric, self_tangent):
    """The result must stay queryable, i.e. it is a tangent_list and not a plain list."""
    tangents = tangent_list([self_tangent])
    result = tangents.between(phase_symmetric, phase_symmetric)
    assert isinstance(result, tangent_list)
    assert isinstance(result[0], common_tangent)
