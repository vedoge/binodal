"""
Composition-space geometry of a phase: canyon minima, curve crossings, identity.

These are the primitives the common-tangent construction is built on, and unlike
the Maxwell relations they are not self-checking -- a wrong answer here is a
plausible-looking composition rather than a broken thermodynamic identity. The
tests therefore pin down the three ways that can go wrong:

* ``minima`` and the ``min_range`` behind it must return *stationary points of
  G*, and must say so explicitly -- by omitting the entry, or by raising when a
  bracket was named outright -- when a canyon contains none, rather than
  returning a bracket endpoint or the bracket midpoint;
* ``intersection_with`` must return real compositions, including when the two G
  curves are close to tangent and the crossing polynomial has a complex-conjugate
  root pair with a vanishing imaginary part;
* ``binary_phase.__eq__`` must be symmetric, because ``tangent_list.between``
  identifies phases with it.

The symmetric phase is the workhorse here: with the same component on both sides
the standard-state term of dG cancels, so dG == dG_mixed and ``minima`` must
coincide entry for entry with ``minima_mixed``, which is found by brentq and
independently tested in ``test_phase_maxwell.py``. That gives every minimum an
analytical reference rather than a self-consistent one.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import R
from scipy.optimize import brentq

from config import TOLERANCE
from model.thermo.component import endmember
from model.thermo.phase import binary_phase
from tests.conftest import W_REGULAR, constant_excess

P_TEST = 1.0e5

# Temperatures below Tc = W_REGULAR / (2R) ~ 722 K, so a miscibility gap exists.
T_BELOW_TC = (300.0, 400.0, 500.0, 700.0)


def _shifted(comp: endmember, dH: float) -> endmember:
    """Return a copy of ``comp`` whose reference enthalpy is raised by ``dH`` J/mol.

    ``endmember.mu`` is H0 plus terms that depend only on the Cp model and the
    EOS, and the copy shares both of those objects, so mu(P, T) is shifted by
    exactly dH at every state. The crossing tests below rely on that exactness to
    place two G curves a chosen distance apart.
    """
    return endmember(
        comp.equation_of_state,
        comp.Cp_model,
        np.array([comp.P0, comp.T0, comp.H0 + dH, comp.S0]),
    )


# ---------------------------------------------------------------------------
# Canyon minima
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_BELOW_TC)
def test_canyon_minima_are_the_mixing_only_minima(phase_symmetric, T):
    """
    For a phase whose two endmembers are the same component the standard-state
    term of dG cancels, so dG and dG_mixed are the same function and the two
    two arrays of canyon minima must agree entry for entry, exactly.
    """
    X_min = phase_symmetric.minima(P_TEST, T)
    X_mixed = phase_symmetric.minima_mixed(P_TEST, T)
    assert len(X_min) == len(X_mixed) == 2
    assert X_min == pytest.approx(X_mixed, abs=1.0e-9)


@pytest.mark.parametrize("T", T_BELOW_TC)
def test_canyon_minima_are_stationary_and_convex(phase_symmetric, T):
    """
    Each canyon minimum must be a genuine minimum of G: dG vanishes there and the
    curvature is positive, which is what makes it a valid seed for a common
    tangent. Returning an inflection point instead would satisfy neither.
    """
    for x in phase_symmetric.minima(P_TEST, T):
        assert abs(float(phase_symmetric.dG(x, P_TEST, T))) < 1.0e-6 * R * T
        assert float(phase_symmetric.d2G(x, P_TEST, T)) > 0.0


@pytest.mark.parametrize("T", T_BELOW_TC)
def test_canyon_minima_lie_strictly_inside_their_canyons(phase_symmetric, T):
    """
    The minima sit outside the spinodal and inside the composition range, so each
    must be strictly between its bracket endpoints. A bisection that converged on
    the wrong side would land exactly on an inflection point, which this rules
    out.
    """
    i1 = phase_symmetric.inflection_point_1(P_TEST, T)
    i2 = phase_symmetric.inflection_point_2(P_TEST, T)
    x1, x2 = phase_symmetric.minima(P_TEST, T)
    assert 0.0 < x1 < i1, f"lower minimum {x1} is not strictly inside (0, {i1})"
    assert i2 < x2 < 1.0, f"upper minimum {x2} is not strictly inside ({i2}, 1)"


@pytest.mark.parametrize("T", T_BELOW_TC)
def test_min_range_finds_the_stationary_point_of_a_sub_bracket(phase_symmetric, T):
    """
    min_range must locate the stationary point wherever the bracket is placed, so
    tightening the bracket around a known minimum must not move the answer. A
    bisection that stepped in the wrong direction would instead return whichever
    endpoint it was driven onto and would move with the bracket.
    """
    x1 = float(phase_symmetric.minima_mixed(P_TEST, T)[0])
    lo, hi = 0.5 * x1, min(0.5 * (x1 + phase_symmetric.inflection_point_1(P_TEST, T)), 1.0)
    found = phase_symmetric.min_range(P_TEST, T, lo, hi)
    assert found == pytest.approx(x1, abs=1.0e-9)
    assert lo < found < hi


def test_min_range_rejects_a_bracket_with_no_stationary_point(phase_regular):
    """
    phase_regular's endmembers differ by ~56 kJ/mol, which tilts G enough that dG
    stays positive across the whole upper canyon: there is no minimum there. That
    must be reported, not answered with the bracket midpoint, which is a
    composition with no physical meaning at all.
    """
    T = 400.0
    i2 = phase_regular.inflection_point_2(P_TEST, T)
    assert float(phase_regular.dG(i2, P_TEST, T)) > 0.0, "fixture no longer tilted"

    with pytest.raises(ValueError, match="no stationary point"):
        phase_regular.min_range(P_TEST, T, i2, 1.0)
    # ``minima`` reports the same fact by its length: two canyons, one entry.
    assert not phase_regular.is_one_canyon(P_TEST, T)
    X_min = phase_regular.minima(P_TEST, T)
    assert len(X_min) == 1
    assert X_min[0] < i2


def test_min_range_rejects_a_degenerate_bracket(phase_symmetric):
    """
    An empty or inverted bracket is a caller error and cannot be answered.
    """
    with pytest.raises(ValueError, match="bracket"):
        phase_symmetric.min_range(P_TEST, 400.0, 0.6, 0.4)
    with pytest.raises(ValueError, match="bracket"):
        phase_symmetric.min_range(P_TEST, 400.0, 0.5, 0.5)


def test_one_canyon_leaves_a_single_minimum(phase_regular, phase_symmetric):
    """
    Above T = W / (2R) there is a single canyon, so there is a single minimum to
    report and the arrays must be one entry long rather than two. The spinodal
    accessors return None there, and the minima walk must take that as "one
    bracket spanning the axis" rather than failing on it.
    """
    T_above = W_REGULAR / (2.0 * R) * 1.05
    assert phase_regular.inflection_point_1(P_TEST, T_above) is None
    assert len(phase_regular.minima(P_TEST, T_above)) == 1
    assert len(phase_regular.minima_mixed(P_TEST, T_above)) == 1
    # The untilted curve puts that single minimum at the midpoint by symmetry.
    assert phase_symmetric.minima_mixed(P_TEST, T_above)[0] == pytest.approx(0.5)
    assert phase_symmetric.minima(P_TEST, T_above)[0] == pytest.approx(0.5)


@pytest.mark.parametrize("T", T_BELOW_TC + (
    W_REGULAR / (2.0 * R) * 1.001, W_REGULAR / (2.0 * R) * 1.5, 2000.0))
def test_one_canyon_is_the_absence_of_a_gap(phase_symmetric, T):
    """
    ``is_one_canyon`` and the spinodal accessors must answer the same question.

    They are two readings of the same condition -- W against 2RT -- and every
    consumer pairs them: ``solver.build_tangents`` asks ``is_one_canyon`` to decide
    whether to look for the tie line that ``inflection_point_1``/``_2`` bracket.
    A predicate that disagreed with them would suppress the self-tangent of
    exactly the phases that have one, so the agreement is asserted on both sides
    of the critical temperature rather than assumed from the arithmetic.
    """
    one_canyon = phase_symmetric.is_one_canyon(P_TEST, T)
    has_spinodal = phase_symmetric.inflection_point_1(P_TEST, T) is not None
    assert one_canyon != has_spinodal


def test_the_critical_point_counts_as_one_canyon(phase_symmetric):
    """
    At W = 2RT the two minima have merged at X = 0.5. The spinodal accessors
    still return that merged point, so this is the one temperature where the
    predicate and the accessors are not complements: there is a composition to
    report but no gap to span, and ``is_one_canyon`` must say one canyon.
    """
    Tc = W_REGULAR / (2.0 * R)
    assert phase_symmetric.inflection_point_1(P_TEST, Tc) == pytest.approx(0.5)
    assert phase_symmetric.inflection_point_2(P_TEST, Tc) == pytest.approx(0.5)
    assert phase_symmetric.is_one_canyon(P_TEST, Tc)


# ---------------------------------------------------------------------------
# Crossings of two Gibbs energy curves
# ---------------------------------------------------------------------------


# Both endmembers of the second phase are raised by the same dH, which makes the
# crossing polynomial a x^2 + b x + c reduce to a = -dW, b = dW, c = -dH with
# dW = W1 - W2, so its discriminant is dW^2 - 4 dW dH and the crossings sit at
# 0.5 +/- sqrt(dW^2 - 4 dW dH) / (2 dW). With dW = 10 kJ/mol:
_W_UPPER = W_REGULAR          # 12 kJ/mol
_W_LOWER = 2000.0             # so dW = 10 kJ/mol
_DH_CROSSING = 1000.0         # discriminant = +6e7 -> crossings at ~0.113, ~0.887
_DH_TANGENT = 2500.005        # discriminant = -200  -> 0.5 -/+ 7.07e-4 i


@pytest.fixture
def crossing_pair(comp_a, comp_b):
    """Two phases whose G curves cross twice inside (0, 1)."""
    ph1 = binary_phase(comp_a, comp_b, constant_excess(_W_UPPER))
    ph2 = binary_phase(_shifted(comp_a, _DH_CROSSING),
                       _shifted(comp_b, _DH_CROSSING), constant_excess(_W_LOWER))
    return ph1, ph2


@pytest.fixture
def near_tangent_pair(comp_a, comp_b):
    """
    Two phases whose G curves just fail to cross near X = 0.5.

    The crossing polynomial has a complex-conjugate root pair whose imaginary
    part (7.07e-4) is smaller than TOLERANCE, so both roots survive the
    imaginary-part filter in ``intersection_with``. This is the case that decides
    whether the returned compositions are real numbers or complex ones.
    """
    ph1 = binary_phase(comp_a, comp_b, constant_excess(_W_UPPER))
    ph2 = binary_phase(_shifted(comp_a, _DH_TANGENT),
                       _shifted(comp_b, _DH_TANGENT), constant_excess(_W_LOWER))
    return ph1, ph2


def test_crossings_lie_on_both_gibbs_curves(crossing_pair):
    """
    A reported crossing must actually be one: both phases must have the same
    Gibbs energy there.
    """
    ph1, ph2 = crossing_pair
    T = 400.0
    crossings = ph1.intersection_with(ph2, P_TEST, T)
    assert crossings.size == 2
    for x in crossings:
        assert 0.0 <= x <= 1.0
        gap = float(ph1.G(x, P_TEST, T)) - float(ph2.G(x, P_TEST, T))
        assert abs(gap) < TOLERANCE


def test_crossings_are_real_compositions(near_tangent_pair):
    """
    Near tangency the crossing polynomial has complex roots with a tiny imaginary
    part, and ``intersection_with`` accepts them because the imaginary part is
    below tolerance. What it hands back must still be a real composition: a
    complex value propagates silently through G and dG -- the bounds checks there
    do not reject it -- and only surfaces much later as a complex free energy.
    """
    ph1, ph2 = near_tangent_pair
    T = 400.0
    crossings = ph1.intersection_with(ph2, P_TEST, T)
    assert crossings.size == 2, (
        "the near-tangency roots must survive the imaginary-part filter, "
        "otherwise this test no longer exercises the complex-root path")
    assert np.isrealobj(crossings), f"got complex compositions: {crossings}"
    assert crossings.dtype.kind == "f"
    for x in crossings:
        assert 0.0 <= x <= 1.0
        assert np.isrealobj(ph1.G(x, P_TEST, T))


def test_crossings_are_found_when_the_two_endmembers_move_differently(comp_a, comp_b):
    """
    The crossing polynomial must be built in this module's composition
    convention, where X counts component 1 and G(0) is the component-2 potential.

    Every other crossing fixture here raises both endmembers of the second phase
    by the same dH, which leaves the polynomial symmetric under X -> 1 - X. Such
    a case cannot distinguish the correct coefficients from their mirror image,
    so it would pass just as happily with the crossings reflected about X = 0.5.
    Moving the two endmembers by different amounts breaks that symmetry, and the
    reported crossings are checked against a brute-force sign scan of G1 - G2.
    """
    T = 400.0
    ph1 = binary_phase(comp_a, comp_b, constant_excess(_W_UPPER))
    ph2 = binary_phase(_shifted(comp_a, 3000.0),
                       _shifted(comp_b, -4000.0), constant_excess(_W_LOWER))

    def dG_curves(X: float) -> float:
        return float(ph1.G(X, P_TEST, T)) - float(ph2.G(X, P_TEST, T))

    X_scan = np.linspace(1.0e-9, 1.0 - 1.0e-9, 4001)
    values = np.array([dG_curves(X) for X in X_scan])
    brackets = np.flatnonzero(np.diff(np.sign(values)))
    expected = sorted(brentq(dG_curves, X_scan[i], X_scan[i + 1])
                      for i in brackets)
    assert expected, "fixture must produce at least one interior crossing"
    assert not np.allclose(expected, [1.0 - x for x in reversed(expected)]), (
        "fixture is still symmetric about X = 0.5 and cannot detect a mirrored "
        "crossing polynomial")

    found = sorted(float(x) for x in ph1.intersection_with(ph2, P_TEST, T))
    assert found == pytest.approx(expected, abs=1.0e-9)


def test_crossings_of_identical_curves_are_the_endpoints(comp_a, comp_b):
    """
    Two phases over the same endmembers differ only by their interaction term, so
    their curves meet exactly at the pure components.
    """
    ph1 = binary_phase(comp_a, comp_b, constant_excess(_W_UPPER))
    ph2 = binary_phase(comp_a, comp_b, constant_excess(_W_LOWER))
    crossings = np.sort(ph1.intersection_with(ph2, P_TEST, 400.0))
    assert np.isrealobj(crossings)
    assert crossings == pytest.approx([0.0, 1.0], abs=1.0e-12)


# ---------------------------------------------------------------------------
# Phase identity
# ---------------------------------------------------------------------------


def test_phase_equality_is_symmetric(comp_a, comp_b):
    """
    Equality must not depend on which phase is on the left. ``tangent_list.between``
    looks tangents up with ``==``, so an asymmetric comparison would report a
    tangent as connecting a phase it has nothing to do with, depending only on the
    argument order.
    """
    lower = binary_phase(comp_a, comp_b, constant_excess(1000.0))
    upper = binary_phase(comp_a, comp_b, constant_excess(W_REGULAR))
    assert (lower == upper) == (upper == lower)
    assert lower != upper
    assert upper != lower


def test_phase_equality_requires_the_same_mixing_parameter(comp_a, comp_b):
    """
    The interaction parameter is part of a phase's identity: two phases over the
    same endmembers with different W are different phases, and a difference far
    larger than TOLERANCE must be seen from either side.
    """
    reference = binary_phase(comp_a, comp_b, constant_excess(W_REGULAR))
    for W in (0.0, 1000.0, 2.0 * W_REGULAR):
        other = binary_phase(comp_a, comp_b, constant_excess(W))
        assert reference != other
        assert other != reference


def test_phase_equality_holds_for_an_identical_rebuild(comp_a, comp_b):
    """
    A phase rebuilt from the same components and interaction parameter is the
    same phase, and a difference in W below TOLERANCE is not resolvable.
    """
    reference = binary_phase(comp_a, comp_b, constant_excess(W_REGULAR))
    assert reference == binary_phase(comp_a, comp_b, constant_excess(W_REGULAR))
    assert reference == binary_phase(comp_a, comp_b, constant_excess(W_REGULAR + 0.1 * TOLERANCE))
    assert binary_phase(comp_a, comp_b, constant_excess(W_REGULAR + 0.1 * TOLERANCE)) == reference


def test_phase_equality_requires_matching_components(comp_a, comp_b, comp_ideal):
    """
    Phases built on different endmembers are different phases even at the same W,
    and swapping the two endmembers changes which component X counts.
    """
    reference = binary_phase(comp_a, comp_b, constant_excess(W_REGULAR))
    assert reference != binary_phase(comp_a, comp_ideal, constant_excess(W_REGULAR))
    assert reference != binary_phase(comp_ideal, comp_b, constant_excess(W_REGULAR))
    assert reference != binary_phase(comp_b, comp_a, constant_excess(W_REGULAR))
