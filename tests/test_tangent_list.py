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
from tests.conftest import solved_tangent
from tests.conftest import W_REGULAR, constant_excess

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
    x1, x2 = phase_symmetric.minima(P_TEST, T_TEST)
    tangent = solved_tangent(phase_symmetric, phase_symmetric,
                             x1, x2, P_TEST, T_TEST)
    assert tangent.valid, "fixture must produce a valid common tangent"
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
        other = binary_phase(comp_a, comp_a, constant_excess(W))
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


"""
``__iadd__`` overload behaviour.

``+=`` is the mechanism callers use to accumulate tangents while scanning a
system (single tangent) and to merge tangent_lists from separate scans (bulk
tangent_list). Both overloads must preserve in-place semantics (``+=``
returns ``self``, not a copy) and must reject anything that is neither a
``common_tangent`` nor a ``tangent_list`` -- including ``None`` and plain
Python lists, which stock ``UserList.__iadd__`` would otherwise happily
accept via ``extend``.
"""


def test_iadd_single_tangent_appends_it(self_tangent):
    """``+=`` with a single common_tangent behaves like append."""
    tangents = tangent_list()
    result = tangents.__iadd__(self_tangent)
    assert result is tangents, "__iadd__ must mutate and return self, not a copy"
    assert len(tangents) == 1
    assert tangents[0] is self_tangent


def test_iadd_operator_dispatches_single_tangent(self_tangent):
    """The `+=` operator itself, not just the dunder, hits the single-tangent overload."""
    tangents = tangent_list()
    tangents += self_tangent
    assert len(tangents) == 1
    assert tangents[0] is self_tangent


def test_iadd_tangent_list_extends(self_tangent):
    """``+=`` with a tangent_list extends in place rather than nesting a sub-list."""
    left = tangent_list([self_tangent])
    right = tangent_list([self_tangent, self_tangent])
    result = left.__iadd__(right)
    assert result is left
    assert len(left) == 3
    assert all(t is self_tangent for t in left)


def test_iadd_operator_dispatches_tangent_list(self_tangent):
    """The `+=` operator itself hits the tangent_list overload for a tangent_list operand."""
    left = tangent_list([self_tangent])
    right = tangent_list([self_tangent])
    left += right
    assert len(left) == 2


def test_iadd_empty_tangent_list_is_noop(self_tangent):
    """Adding an empty tangent_list changes nothing but still returns self."""
    tangents = tangent_list([self_tangent])
    result = tangents.__iadd__(tangent_list())
    assert result is tangents
    assert len(tangents) == 1
    assert tangents[0] is self_tangent


def test_iadd_two_empty_lists_stays_empty():
    """Adding an empty tangent_list to an empty tangent_list stays empty."""
    tangents = tangent_list()
    tangents += tangent_list()
    assert len(tangents) == 0


@pytest.mark.parametrize("bad", [None, 5, "tangent", object()], ids=[
    "NoneType", "int", "str", "plain-object"])
def test_iadd_rejects_singleton_and_scalar_types(bad):
    """
    Singleton/scalar objects -- None chief among them, since it is the value
    most likely to leak in from a failed lookup upstream -- must raise
    TypeError rather than being silently absorbed.
    """
    tangents = tangent_list()
    with pytest.raises(TypeError):
        tangents += bad


def test_iadd_rejects_empty_plain_list():
    """An empty *plain* list is still the wrong type -- only tangent_list qualifies."""
    tangents = tangent_list()
    with pytest.raises(TypeError):
        tangents += []


def test_iadd_rejects_plain_list_of_tangents(self_tangent):
    """
    A bare list of common_tangent objects doesn't qualify either: only
    tangent_list does. This is a deliberate narrowing of stock
    UserList.__iadd__, which would accept any iterable.
    """
    tangents = tangent_list()
    with pytest.raises(TypeError):
        tangents += [self_tangent]


def test_iadd_failed_attempt_leaves_list_unmodified(self_tangent):
    """A rejected `+=` must not partially mutate the list it was called on."""
    tangents = tangent_list([self_tangent])
    with pytest.raises(TypeError):
        tangents += None
    assert len(tangents) == 1
    assert tangents[0] is self_tangent
