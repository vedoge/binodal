"""
The filtered tangent collection the univariant search runs on.

``build_tangents`` and its tests in ``test_solver.py`` cover the raw scan: every
tangent the solver can find, which is what the hull construction needs in order
to rank them. This module covers the other view --
``univariant._admissible_tangents`` -- which is what
:mod:`model.solvers.univariant` calls thousands of times while a curve is being
traced, and which differs from the raw scan in three ways that each have their
own failure mode:

* it is **total**. A phase pair with no tangent is the normal case over most of a
  (P, T) window, and an error field that raises cannot be minimised over, so
  every such outcome has to be an empty list;
* it drops tangents that did not solve. An invalid ``common_tangent`` carries
  ``x1 = x2 = inf``, and any arithmetic against one poisons whatever it is
  compared to;
* it drops tangents that a phase's own miscibility gap supersedes, which is a
  claim about which of two tangents is lower and is tested as such rather than by
  restating the slope inequality that implements it.

``common_tangent.same_as`` is tested here too, since discarding duplicates is
what makes the coincidence measure meaningful: a tangent agrees with a copy of
itself perfectly.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import R

from config import _X_TOL
from model.solvers.common_tangent import common_tangent
from model.solvers.solver import _get_guess, _self_tangent
from model.solvers.univariant import _admissible_tangents, _is_valid_tangent
from model.thermo.component import endmember
from model.thermo.phase import binary_phase
from tests.conftest import W_REGULAR

P_TEST = 1.0e5
T_GAP = 400.0                       # below Tc = W_REGULAR / 2R ~ 722 K
T_NO_GAP = 1.5 * W_REGULAR / (2.0 * R)


def _shifted(comp: endmember, dH: float) -> endmember:
    """A copy of ``comp`` whose reference enthalpy is raised by ``dH`` J/mol."""
    return endmember(comp.equation_of_state, comp.Cp_model,
                     np.array([comp.P0, comp.T0, comp.H0 + dH, comp.S0]))


# ---------------------------------------------------------------------------
# Tangent identity
# ---------------------------------------------------------------------------


@pytest.fixture
def self_tangent(phase_symmetric):
    """The miscibility-gap tangent of the symmetric phase at 400 K."""
    tangents = _admissible_tangents(phase_symmetric, phase_symmetric, P_TEST, T_GAP)
    assert len(tangents) == 1, "fixture must produce exactly one self-tangent"
    return tangents[0]


def test_a_tangent_is_the_same_as_itself(self_tangent):
    """The reflexive case, which is how a duplicated phase pair is recognised."""
    assert self_tangent.same_as(self_tangent)


def test_tangents_over_different_phases_are_different(self_tangent, comp_a):
    """
    Identity includes the phases. Two tangents can sit at the same compositions
    while describing different equilibria, and treating them as one would hide a
    genuine coincidence of two tangents from the error field.
    """
    other_phase = binary_phase(comp_a, comp_a, 0.5 * W_REGULAR)
    imposter = common_tangent(other_phase, other_phase, self_tangent.x1,
                              self_tangent.x2, 0.5, P_TEST, T_GAP)
    assert not self_tangent.same_as(imposter)
    assert not imposter.same_as(self_tangent)


def test_tangent_identity_survives_solver_noise(self_tangent, phase_symmetric):
    """
    Compositions come out of fsolve, so two solves of the same tangent agree to
    solver precision rather than exactly. Identity must survive that, and must
    still separate tangents that are genuinely apart.
    """
    resolved = common_tangent(phase_symmetric, phase_symmetric,
                              self_tangent.x1, self_tangent.x2, 0.5,
                              P_TEST, T_GAP)
    assert resolved.same_as(self_tangent)

    apart = common_tangent(phase_symmetric, phase_symmetric,
                           self_tangent.x1, self_tangent.x2, 0.5, P_TEST, T_GAP)
    apart.x1 = self_tangent.x1 + 1000.0 * _X_TOL
    assert not apart.same_as(self_tangent)
    assert not self_tangent.same_as(apart)


def test_identity_is_decided_on_composition_not_energy(self_tangent,
                                                       phase_symmetric):
    """
    The comparison is made on the composition scale, not ``TOLERANCE``, which is
    an energy. A separation of 1e-4 in mole fraction is a real two-phase field
    and must not be swallowed, though it is far below TOLERANCE's 1e-3.
    """
    nearby = common_tangent(phase_symmetric, phase_symmetric,
                            self_tangent.x1, self_tangent.x2, 0.5,
                            P_TEST, T_GAP)
    nearby.x1 = self_tangent.x1 + 1.0e-4
    assert not nearby.same_as(self_tangent)


# ---------------------------------------------------------------------------
# The collection is total
# ---------------------------------------------------------------------------


def test_no_gap_yields_no_self_tangent_and_no_exception(phase_symmetric,
                                                        phase_ideal):
    """
    Above the critical temperature there is no gap to bridge, and an ideal
    solution never has one. Both must come back empty rather than raising: the
    coincidence field is evaluated across a whole (P, T) window, most of which
    has no miscibility gap, and the tracer cannot continue past an exception.
    """
    assert list(_admissible_tangents(phase_symmetric, phase_symmetric,
                                     P_TEST, T_NO_GAP)) == []
    for T in (300.0, T_GAP, T_NO_GAP):
        assert list(_admissible_tangents(phase_ideal, phase_ideal, P_TEST, T)) == []


def test_a_gap_that_cannot_be_bridged_is_empty_not_an_exception(
        phase_symmetric, monkeypatch):
    """
    ``_self_tangent`` reports a gap whose tangent will not solve by raising, and
    a direct caller wants to hear that. Routed through ``_admissible_tangents``
    it has to become an empty list instead, for the same reason as above.

    The failure is forced the same way ``test_solver`` forces it, by making the
    solve return compositions that cannot be a tangent.
    """
    monkeypatch.setattr(common_tangent, "solve_equilibrium", lambda self: None)
    monkeypatch.setattr(binary_phase, "minimum1_mixed", lambda self, P, T: 0.5)
    monkeypatch.setattr(binary_phase, "minimum2_mixed", lambda self, P, T: 0.5)

    with pytest.raises(ValueError, match="No common tangent was found"):
        _self_tangent(phase_symmetric, P_TEST, T_GAP)
    assert list(_admissible_tangents(phase_symmetric, phase_symmetric,
                                     P_TEST, T_GAP)) == []


def test_every_collected_tangent_is_usable(phase_regular, phase_symmetric,
                                           comp_a, comp_b):
    """
    An invalid ``common_tangent`` reports its feet as infinity. One of those in
    the collection makes every comparison against it infinite or NaN, so the
    coincidence field would go blind wherever a solve failed to converge.
    """
    third = binary_phase(_shifted(comp_a, 2000.0), comp_b, 500.0)
    phases = (phase_regular, phase_symmetric, third)
    for T in (350.0, T_GAP, 600.0, T_NO_GAP):
        for i, ph_i in enumerate(phases):
            for ph_j in phases[i:]:
                for tangent in _admissible_tangents(ph_i, ph_j, P_TEST, T):
                    assert tangent.valid
                    assert not tangent.is_degenerate()
                    assert np.isfinite(float(tangent.x1))
                    assert np.isfinite(float(tangent.x2))


def test_the_same_phase_twice_gives_the_self_tangent(phase_symmetric,
                                                     phase_ideal):
    """
    Passing one phase twice is the miscibility-gap case, and is how the
    univariant search asks for the tangent across a gap. It must dispatch on
    that rather than looking for crossings of a curve with itself, which are
    everywhere.
    """
    bridged = _admissible_tangents(phase_symmetric, phase_symmetric, P_TEST, T_GAP)
    assert len(bridged) == 1
    assert bridged[0].ph1 == phase_symmetric and bridged[0].ph2 == phase_symmetric
    assert float(bridged[0].x1) == pytest.approx(
        float(phase_symmetric.min_1(P_TEST, T_GAP)), abs=1.0e-6)
    assert float(bridged[0].x2) == pytest.approx(
        float(phase_symmetric.min_2(P_TEST, T_GAP)), abs=1.0e-6)


# ---------------------------------------------------------------------------
# Rejecting tangents a miscibility gap supersedes
# ---------------------------------------------------------------------------


# A phase pair whose crossing produces a tangent reaching across the wide gap of
# the first phase. Found by sweeping interaction parameters and endmember
# offsets; the test asserts the case still bites.
_REJECT_W_GAPPED = 28162.9
_REJECT_W_FLAT = -4633.1
_REJECT_DH_1 = 3868.1
_REJECT_DH_2 = 3554.6
_REJECT_T = 431.23


@pytest.fixture
def superseded_pair(comp_a, comp_b):
    """Two phases whose raw tangent is beaten by the first phase's own gap."""
    gapped = binary_phase(comp_a, comp_b, _REJECT_W_GAPPED)
    flat = binary_phase(_shifted(comp_a, _REJECT_DH_1),
                        _shifted(comp_b, _REJECT_DH_2), _REJECT_W_FLAT)
    return gapped, flat


def _raw_tangents(ph1, ph2, P, T):
    """Every solved tangent of a pair, before the validity filter."""
    solved = []
    for checkpoint in ph1.intersection_with(ph2, P, T):
        if not (0.0 < checkpoint < 1.0):
            continue
        tangent = common_tangent(ph1, ph2,
                                 _get_guess(ph1, ph2, checkpoint, P, T),
                                 _get_guess(ph2, ph1, checkpoint, P, T),
                                 checkpoint, P, T)
        if tangent.valid:
            solved.append(tangent)
    return solved


def test_a_superseded_tangent_is_rejected(superseded_pair):
    """
    The rejected tangent solves the tangency equations and neither Gibbs curve
    dips below it -- it is thrown out because the gapped phase's own self-tangent
    is the lower line over the same compositions. That is the property checked
    here, rather than the slope inequality that implements it, which would just
    restate the code.
    """
    gapped, flat = superseded_pair
    raw = _raw_tangents(gapped, flat, P_TEST, _REJECT_T)
    rejected = [t for t in raw if not _is_valid_tangent(t)]
    assert rejected, "the fixture no longer produces a superseded tangent"

    bridging = _admissible_tangents(gapped, gapped, P_TEST, _REJECT_T)
    assert bridging, "the gapped phase must have a self-tangent to win with"
    lower = bridging[0]

    for tangent in rejected:
        for X in np.linspace(float(tangent.x1), float(tangent.x2), 21):
            assert float(lower.value_at(X)) <= float(tangent.value_at(X)) + 1.0e-9, (
                f"the self-tangent is not below the rejected tangent at X = {X}")


def test_the_rejected_tangent_is_kept_out_of_the_collection(superseded_pair):
    """
    The filter has to be applied where the tangents are collected, not merely be
    available: the coincidence field compares whatever it is handed.
    """
    gapped, flat = superseded_pair
    collected = _admissible_tangents(gapped, flat, P_TEST, _REJECT_T)
    raw = _raw_tangents(gapped, flat, P_TEST, _REJECT_T)
    assert len(collected) < len(raw)
    assert all(_is_valid_tangent(t) for t in collected)


def test_an_ordinary_two_phase_tangent_survives(phase_regular, comp_a, comp_b):
    """
    The filter must not be a blanket one. A tangent between a phase and a shifted
    copy of itself, with both feet well outside any spinodal, is the ordinary
    case and has to come through.
    """
    other = binary_phase(_shifted(comp_a, 4000.0), _shifted(comp_b, -3000.0),
                         2000.0)
    collected = _admissible_tangents(phase_regular, other, P_TEST, T_GAP)
    assert len(collected) >= 1
    for tangent in collected:
        assert tangent.valid
        assert 0.0 < float(tangent.x1) < float(tangent.x2) < 1.0


def test_the_filter_does_not_decide_global_stability(superseded_pair):
    """
    ``_is_valid_tangent`` is a local test and must not be mistaken for the hull.
    It says nothing about ``stable``, which only ``find_stability`` sets, so
    everything this filter passes is still unranked.
    """
    gapped, flat = superseded_pair
    for tangent in _admissible_tangents(gapped, flat, P_TEST, _REJECT_T):
        assert tangent.valid
        assert tangent.stable is False
