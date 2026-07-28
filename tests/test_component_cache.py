"""
Behaviour of the one-value (P, T) cache in ``endmember.mu``.

The cache is a pure memoization: it must never change the value ``mu`` returns,
only how often the Cp integrals and the EOS volume integral are evaluated. The
tests below check both halves of that claim — that hits return the same number
the uncached path would have produced, and that a state outside the tolerances
is recomputed rather than served stale.
"""

from __future__ import annotations

import numpy as np
import pytest

from model.thermo.component import endmember
from tests.conftest import P0, P_GRID, T0, T_GRID


class counting_cp:
    """Wraps a Cp model and counts how many times its integrals are evaluated."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def cp(self, T):
        return self.inner.cp(T)

    def cp_int(self, T1, T2):
        self.calls += 1
        return self.inner.cp_int(T1, T2)

    def ent_int(self, T1, T2):
        return self.inner.ent_int(T1, T2)


@pytest.fixture
def counted(vdw_a, cp_a) -> tuple[endmember, counting_cp]:
    """An endmember whose Cp integral evaluations are counted."""
    model = counting_cp(cp_a)
    comp = endmember(vdw_a, model, np.array([P0, T0, -1.0e5, 200.0]))
    return comp, model


# ---------------------------------------------------------------------------
# The cache returns the same value the uncached path would
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_repeated_call_returns_identical_value(comp_a, P, T):
    """A second call at the same (P, T) must reproduce the first bit for bit."""
    first = comp_a.mu(P, T)
    assert comp_a.mu(P, T) == first


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_cached_value_matches_freshly_constructed_component(comp_a, vdw_a, cp_a, P, T):
    """
    Priming the cache at one state and then evaluating another must agree with a
    component that has never been called, so the cache cannot leak a stale mu.
    """
    comp_a.mu(P0 * 3.0, T0 * 1.5)  # prime with an unrelated state
    fresh = endmember(vdw_a, cp_a, np.array([P0, T0, -1.0e5, 200.0]))
    assert comp_a.mu(P, T) == fresh.mu(P, T)


# ---------------------------------------------------------------------------
# The cache actually skips the calculation
# ---------------------------------------------------------------------------


def test_repeated_call_skips_recomputation(counted):
    """A hit must not re-evaluate the Cp integrals."""
    comp, model = counted
    comp.mu(1.0e6, 800.0)
    assert model.calls == 1
    for _ in range(10):
        comp.mu(1.0e6, 800.0)
    assert model.calls == 1


def test_first_call_computes(counted):
    """The cache starts empty, so the first call must go through the full path."""
    comp, model = counted
    assert model.calls == 0
    comp.mu(1.0e6, 800.0)
    assert model.calls == 1


def test_change_in_either_variable_invalidates(counted):
    """Moving in P or in T alone must both force a recomputation."""
    comp, model = counted
    comp.mu(1.0e6, 800.0)
    comp.mu(2.0e6, 800.0)
    assert model.calls == 2
    comp.mu(2.0e6, 900.0)
    assert model.calls == 3


def test_cache_holds_only_one_state(counted):
    """
    Alternating between two states must miss every time: the cache is
    deliberately one-valued, not an unbounded memo table.
    """
    comp, model = counted
    for _ in range(4):
        comp.mu(1.0e6, 800.0)
        comp.mu(2.0e6, 900.0)
    assert model.calls == 8


# ---------------------------------------------------------------------------
# Tolerances
# ---------------------------------------------------------------------------


def test_hit_within_tolerance(counted):
    """A perturbation well inside the tolerances is treated as the same state."""
    comp, model = counted
    P, T = 1.0e6, 800.0
    comp.mu(P, T)
    comp.mu(P * (1.0 + comp.P_rtol / 10.0), T * (1.0 + comp.T_rtol / 10.0))
    assert model.calls == 1


def test_miss_outside_tolerance(counted):
    """A perturbation well outside the tolerances is recomputed."""
    comp, model = counted
    P, T = 1.0e6, 800.0
    comp.mu(P, T)
    comp.mu(P * (1.0 + 1.0e-9), T)
    assert model.calls == 2
    comp.mu(P * (1.0 + 1.0e-9), T * (1.0 + 1.0e-9))
    assert model.calls == 3


def test_tolerance_is_tighter_than_finite_difference_steps(comp_a):
    """
    The suite differentiates ``mu`` numerically with steps of order 1e-4 * P and
    1 K. The cache must never absorb a step that small, or every derivative in
    the suite would collapse to zero.
    """
    P, T = 1.0e6, 800.0
    base = comp_a.mu(P, T)
    assert comp_a.mu(P * (1.0 + 1.0e-4), T) != base
    base = comp_a.mu(P, T)
    assert comp_a.mu(P, T + 1.0) != base


# ---------------------------------------------------------------------------
# Array arguments bypass the cache
# ---------------------------------------------------------------------------
#
# ``mu`` has never accepted array (P, T): ``VanDerWaals.V`` branches on
# ``if P <= 0``, which raises on an array. The cache must not change that
# behaviour in either direction — it must not silently start "working" by
# comparing arrays elementwise, and it must not corrupt the stored scalar state
# on the way through.


def test_array_arguments_still_raise_from_the_eos(comp_a):
    """
    An array pressure must fail where it always did, inside the EOS, rather than
    on an ambiguous comparison inside the cache lookup.
    """
    with pytest.raises(ValueError, match="truth value of an array"):
        comp_a.mu(np.array([1.0e6, 2.0e6]), 800.0)


def test_failed_array_call_does_not_poison_an_existing_entry(counted):
    """A raising array call must leave the stored scalar state intact and valid."""
    comp, model = counted
    expected = comp.mu(1.0e6, 800.0)
    assert model.calls == 1

    # The Cp integrals are evaluated before the EOS raises, so this call does
    # cost one evaluation — but it must never reach the point of storing a
    # result, since there is no result to store.
    with pytest.raises(ValueError):
        comp.mu(np.array([1.0e6, 2.0e6]), 800.0)
    assert model.calls == 2

    # Still a hit on the entry stored before the failure, and still the right
    # value: the count does not move again.
    assert comp.mu(1.0e6, 800.0) == expected
    assert model.calls == 2


def test_zero_dimensional_arrays_are_cacheable(counted):
    """
    A 0-d array is a scalar for these purposes, so it must take the cache path
    rather than being pushed down the recompute branch on every call.
    """
    comp, model = counted
    comp.mu(np.float64(1.0e6), np.float64(800.0))
    assert model.calls == 1
    comp.mu(np.array(1.0e6), np.array(800.0))
    assert model.calls == 1
