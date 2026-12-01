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


class array_capable_eos:
    """
    A stand-in EOS whose ``VdPint`` accepts array arguments.

    Every EOS in the project today rejects arrays inside ``V`` (see the section
    header above), so this stub is the only way to reach the code path where a
    genuinely array-valued call runs to completion. It implements the one method
    ``mu`` needs and returns a term linear in P, which is enough to tell an
    elementwise result from a collapsed scalar one.
    """

    def V(self, P, T):
        return np.asarray(P) * 0.0 + 1.0e-5

    def P(self, T, V):
        return np.asarray(V) * 0.0

    def Z(self, T, V):
        return np.asarray(V) * 0.0 + 1.0

    def PdVint(self, T, V0, Vf):
        return np.asarray(Vf) - np.asarray(V0)

    def VdPint(self, T, P0_, Pf):
        return 1.0e-5 * (np.asarray(Pf) - np.asarray(P0_))


def test_an_array_call_is_computed_elementwise_and_not_cached(cp_a):
    """
    Given an EOS that accepts arrays, an array call returns one value per input
    and stores nothing.

    The cache holds a single (P, T, mu) triple, which cannot represent a vector
    of states; storing the first element -- or the whole array -- would make the
    next scalar lookup return the wrong number or raise on an ambiguous
    comparison. The guard is a dimensionality check, so it is written to keep
    working if an array-capable EOS is ever added, and this pins that.
    """
    comp = endmember(array_capable_eos(), cp_a,
                     np.array([P0, T0, -1.0e5, 200.0]))

    pressures = np.array([1.0e6, 2.0e6, 3.0e6])
    result = np.asarray(comp.mu(pressures, 800.0))

    assert result.shape == pressures.shape
    assert comp._mu_cache is None, "an array call must not populate the cache"


def test_an_array_call_leaves_an_existing_cache_entry_untouched(cp_a):
    """
    A subsequent scalar lookup still returns the value stored before the array
    call, and still agrees elementwise with what the array call reported.
    """
    comp = endmember(array_capable_eos(), cp_a,
                     np.array([P0, T0, -1.0e5, 200.0]))

    scalar = float(comp.mu(2.0e6, 800.0))
    assert comp._mu_cache is not None

    array_result = np.asarray(comp.mu(np.array([1.0e6, 2.0e6]), 800.0))

    assert float(comp.mu(2.0e6, 800.0)) == scalar
    assert float(array_result[1]) == pytest.approx(scalar, rel=1.0e-12)


# ---------------------------------------------------------------------------
# The scalar comparison is np.isclose
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("a, b", [
    (1.0e6, 1.0e6),
    (1.0e6, 1.0e6 * (1.0 + 1.0e-13)),
    (1.0e6 * (1.0 + 1.0e-13), 1.0e6),
    (1.0e6, 1.0e6 * (1.0 + 1.0e-9)),
    (0.0, 5.0e-7),
    (0.0, 2.0e-6),
    (-3.0, 3.0),
    (np.inf, np.inf),
    (np.inf, -np.inf),
    (np.inf, 1.0e6),
    (1.0e6, np.inf),
    (np.nan, np.nan),
    (np.nan, 1.0),
])
def test_scalar_isclose_agrees_with_numpy(a, b):
    """
    The cache check was moved off ``np.isclose`` for speed. It must hit and miss
    in exactly the states ``np.isclose`` did, including the asymmetric relative
    term and the handling of infinities and NaN.
    """
    from model.thermo.component import _isclose
    rtol, atol = endmember.P_rtol, endmember.P_atol
    assert _isclose(a, b, rtol, atol) == bool(np.isclose(a, b, rtol=rtol, atol=atol))
