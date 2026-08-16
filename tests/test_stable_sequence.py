"""
The stable sequence: what is stable, in order, across the composition axis.

``find_stability`` walks the lower convex hull of a set of Gibbs energy curves by
gift-wrapping. The properties that make the walk right are geometric rather than
model-specific, and this suite tests them as such:

* the sequence starts on the phase that is lowest at the X = 0 edge, with ties
  broken away from the edge where the curves actually separate;
* it advances monotonically in composition, never wrapping onto a tangent behind
  the point it has already reached;
* it alternates single phase, coexistence, single phase, with the recorded
  compositions being the tangency points themselves;
* the envelope it traces lies at or below every phase in the system at every
  composition -- the defining property of a lower hull, and the check that a
  metastable tangent has been rejected rather than merely not chosen.

The reference system is a eutectic-like pair: a solid with a wide miscibility gap
and an ideal liquid one kilojoule above it, at 400 K. Its hull is
solid | solid+liquid | liquid | liquid+solid | solid, and the solid's own
miscibility-gap tangent is metastable -- present among the candidates, and
required to lose.

All quantities are SI (see CLAUDE.md).
"""

from __future__ import annotations

import numpy as np
import pytest

from config import TOLERANCE
from model.solvers.common_tangent import common_tangent
from model.solvers.stable_sequence import (find_stability, first_stable_phase,
                                           segment, stable_sequence,
                                           _next_stable_tangent)
from model.solvers.tangent_list import tangent_list
from model.thermo.component import endmember
from model.thermo.eos.van_der_waals import VanDerWaals
from model.thermo.heat_capacity.haas_fisher import HaasFisher
from model.thermo.phase import binary_phase
from model.thermo.system import binary_system
from tests.conftest import P0, T0

P_TEST = 1.0e5
T_TEST = 400.0

W_GAP = 25000.0     # interaction parameter of the solid, J/mol; 2RT ~ 6.7 kJ/mol
DH_MELT = 1000.0    # how far the liquid sits above the solid endmembers, J/mol


def shifted(vdw: VanDerWaals, cp: HaasFisher, dH: float) -> endmember:
    """
    An endmember whose reference enthalpy is offset by ``dH`` from -100 kJ/mol.

    Shifting H0 shifts mu by exactly dH at every (P, T), which is what lets these
    fixtures place one phase a known distance above another without perturbing
    the shape of any curve.
    """
    return endmember(vdw, cp, np.array([P0, T0, -1.0e5 + dH, 200.0]))


@pytest.fixture
def solid(vdw_a: VanDerWaals, cp_a: HaasFisher) -> binary_phase:
    """
    A symmetric phase with a wide miscibility gap: stable at both edges, humped
    in the middle.
    """
    component = shifted(vdw_a, cp_a, 0.0)
    return binary_phase(component, component, W_GAP)


@pytest.fixture
def liquid(vdw_a: VanDerWaals, cp_a: HaasFisher) -> binary_phase:
    """
    An ideal phase one kilojoule above the solid endmembers.

    One kilojoule is less than the RT ln 2 ~ 2.3 kJ/mol the ideal entropy buys at
    mid-composition, so the liquid dips below the solid's miscibility-gap tie
    line and takes the middle of the diagram.
    """
    component = shifted(vdw_a, cp_a, DH_MELT)
    return binary_phase(component, component, 0.0)


@pytest.fixture
def eutectic(solid: binary_phase, liquid: binary_phase) -> binary_system:
    """The two-phase system whose hull has five segments."""
    return binary_system(solid, liquid)


@pytest.fixture
def solid_solid_tangent(solid: binary_phase) -> common_tangent:
    """The solid's miscibility-gap tangent -- valid, and metastable against the liquid."""
    tangent = common_tangent(solid, solid,
                             solid.min_1(P_TEST, T_TEST),
                             solid.min_2(P_TEST, T_TEST),
                             0.5, P_TEST, T_TEST)
    assert tangent.valid, "fixture must produce a valid common tangent"
    return tangent


@pytest.fixture
def eutectic_tangents(solid: binary_phase, liquid: binary_phase,
                      solid_solid_tangent: common_tangent) -> tangent_list:
    """
    Every common tangent of the eutectic system: the two solid-liquid tangents
    that make up the hull, plus the metastable solid-solid one.
    """
    left = common_tangent(solid, liquid, 0.02, 0.3, 0.2, P_TEST, T_TEST)
    right = common_tangent(liquid, solid, 0.6, 0.95, 0.8, P_TEST, T_TEST)
    assert left.valid and right.valid, "fixture must produce valid common tangents"
    return tangent_list([solid_solid_tangent, left, right])


# ---------------------------------------------------------------------------
# The phase that opens the sequence
# ---------------------------------------------------------------------------


def test_first_stable_phase_is_the_lowest_at_the_edge(vdw_a, cp_a):
    """With no tie the edge decides on its own: lowest G(0) opens the sequence."""
    high = binary_phase(shifted(vdw_a, cp_a, 0.0), shifted(vdw_a, cp_a, 0.0), 0.0)
    low = binary_phase(shifted(vdw_a, cp_a, 0.0),
                       shifted(vdw_a, cp_a, -5.0e3), 0.0)
    assert low.G(0.0, P_TEST, T_TEST) < high.G(0.0, P_TEST, T_TEST)
    for system in (binary_system(high, low), binary_system(low, high)):
        assert first_stable_phase(system, P_TEST, T_TEST) is low


def test_tie_at_the_edge_is_broken_at_the_midpoint(phase_regular, phase_ideal):
    """
    Two phases sharing endmembers meet at X = 0 and separate immediately inside.

    They intersect only at the two ends, so there is no interior intersection to
    aim at and the comparison falls back to X = 0.5. There the regular solution
    carries its full +W/4 of excess energy, so the ideal one opens the sequence
    -- from either argument order, since a tie must not be decided by list order.
    """
    assert (phase_regular.G(0.0, P_TEST, T_TEST)
            == phase_ideal.G(0.0, P_TEST, T_TEST))
    for system in (binary_system(phase_regular, phase_ideal),
                   binary_system(phase_ideal, phase_regular)):
        assert first_stable_phase(system, P_TEST, T_TEST) is phase_ideal


def test_tie_at_the_edge_is_broken_halfway_to_the_intersection(vdw_a, cp_a):
    """
    When the curves do cross inside, the comparison must be made before the
    crossing, not at X = 0.5.

    These two are built to cross at exactly X = 0.5: an ideal phase whose X = 1
    endmember sits 6 kJ/mol high, against a regular solution with W = 12 kJ/mol
    sharing its X = 0 endmember. At the crossing the two are exactly equal, so
    comparing there decides nothing and the answer would fall to list order.
    Halfway to it, at X = 0.25, the ideal phase is the lower one -- and it is the
    one stable at the edge.

    The difference of the two curves is 6000 X (2X - 1) exactly, since the ideal
    entropy terms are identical and cancel, so the crossings are X = 0 and
    X = 0.5. The shared endmember at X = 0 is the first of them, which is the
    assertion immediately below.
    """
    base = shifted(vdw_a, cp_a, 0.0)
    ideal = binary_phase(shifted(vdw_a, cp_a, 6.0e3), base, 0.0)
    regular = binary_phase(base, base, 12.0e3)

    assert (ideal.G(0.0, P_TEST, T_TEST) == regular.G(0.0, P_TEST, T_TEST))
    assert ideal.intersection_with(regular, P_TEST, T_TEST) == pytest.approx(
        [0.0, 0.5], abs=1.0e-9)
    assert (ideal.G(0.5, P_TEST, T_TEST)
            == pytest.approx(regular.G(0.5, P_TEST, T_TEST), abs=TOLERANCE))
    assert ideal.G(0.25, P_TEST, T_TEST) < regular.G(0.25, P_TEST, T_TEST)

    for system in (binary_system(ideal, regular), binary_system(regular, ideal)):
        assert first_stable_phase(system, P_TEST, T_TEST) is ideal


def test_first_stable_phase_rejects_an_empty_system():
    """An empty system has no lowest phase; that is an error, not a None."""
    with pytest.raises(ValueError):
        first_stable_phase(binary_system(), P_TEST, T_TEST)


# ---------------------------------------------------------------------------
# The walk
# ---------------------------------------------------------------------------


def test_a_phase_with_no_tangents_holds_the_whole_axis(liquid):
    """With nothing to wrap onto, the opening phase is stable from 0 to 1."""
    for tangents in (tangent_list(), None):
        sequence = find_stability(binary_system(liquid), tangents,
                                  P_TEST, T_TEST)
        assert len(sequence) == 1
        assert sequence[0] == segment(liquid, 0.0)
        assert sequence.bounds(0) == (0.0, 1.0)
        assert sequence.at(0.5) is liquid


def test_a_miscibility_gap_gives_phase_tangent_phase(solid, solid_solid_tangent):
    """
    A single phase bridged by its own tangent is stable, then coexisting with
    itself across the gap, then stable again -- three segments, and the two
    interior boundaries are the tangency points.
    """
    sequence = find_stability(binary_system(solid),
                              tangent_list([solid_solid_tangent]),
                              P_TEST, T_TEST)
    assert sequence.stable == [solid, solid_solid_tangent, solid]
    assert sequence.X == pytest.approx(
        [0.0, solid_solid_tangent.x1, solid_solid_tangent.x2])
    assert solid_solid_tangent.stable


def test_the_eutectic_hull_has_five_segments(eutectic, eutectic_tangents,
                                             solid, liquid, solid_solid_tangent):
    """
    The reference system: solid, solid+liquid, liquid, liquid+solid, solid.

    The metastable solid-solid tangent is among the candidates and starts on the
    opening phase, so it is eligible at the first step and has to lose there on
    slope. It stays eligible on phase identity at the last step too, where the
    walk is past its starting composition -- so a walk that did not refuse to
    move backwards would pick it up and the sequence would not close here.
    """
    sequence = find_stability(eutectic, eutectic_tangents, P_TEST, T_TEST)

    assert len(sequence) == 5
    assert sequence.phases() == [solid, liquid, solid]
    assert len(sequence.tangents()) == 2
    assert not solid_solid_tangent.stable
    assert all(tangent.stable for tangent in sequence.tangents())

    left, right = sequence.tangents()
    assert left.ph1 is solid and left.ph2 is liquid
    assert right.ph1 is liquid and right.ph2 is solid
    # Regression values for this system, from the solved tangents themselves.
    assert left.x2 == pytest.approx(0.2598, rel=1.0e-3)
    assert right.x1 == pytest.approx(0.7402, rel=1.0e-3)


def test_the_sequence_is_ordered_and_alternating(eutectic, eutectic_tangents):
    """
    Compositions never decrease, and a coexistence always separates two
    single-phase fields. Each tangent is recorded at its own x1 and hands over to
    its ph2 at its own x2.
    """
    sequence = find_stability(eutectic, eutectic_tangents, P_TEST, T_TEST)

    assert sequence.X == sorted(sequence.X)
    assert isinstance(sequence[0].stable, binary_phase)
    for i, (stable, X) in enumerate(sequence):
        expected = binary_phase if i % 2 == 0 else common_tangent
        assert isinstance(stable, expected)
        if isinstance(stable, common_tangent):
            assert X == stable.x1
            assert sequence[i + 1] == segment(stable.ph2, stable.x2)


@pytest.mark.parametrize("X", (0.01, 0.1, 0.26, 0.4, 0.5, 0.74, 0.9, 0.99))
def test_the_sequence_traces_the_lower_hull(eutectic, eutectic_tangents, X):
    """
    The envelope must lie at or below every phase in the system, everywhere.

    This is what makes the answer a hull rather than merely a self-consistent
    walk: had the walk kept the metastable solid-solid tangent, the envelope
    would sit above the liquid through the middle of the diagram.
    """
    sequence = find_stability(eutectic, eutectic_tangents, P_TEST, T_TEST)
    stable = sequence.at(X)
    envelope = (stable.value_at(X) if isinstance(stable, common_tangent)
                else stable.G(X, P_TEST, T_TEST))
    for ph in eutectic:
        assert envelope <= ph.G(X, P_TEST, T_TEST) + TOLERANCE


def test_an_invalid_tangent_is_never_wrapped_onto(vdw_a, cp_a, liquid):
    """
    A tangent whose solve did not converge carries no geometry: its compositions
    are NO_COMMON_TANGENT. It must be skipped on ``valid``, since it would
    otherwise be eligible (infinite compositions are past every point reached)
    and its infinite slope would look like no descent at all.
    """
    unreachable = binary_phase(shifted(vdw_a, cp_a, 5.0e4),
                               shifted(vdw_a, cp_a, 5.0e4), 0.0)
    nowhere = common_tangent(liquid, unreachable, 0.2, 0.8, 0.5, P_TEST, T_TEST)
    assert not nowhere.valid, "fixture must produce a tangent that does not exist"

    sequence = find_stability(binary_system(liquid, unreachable),
                              tangent_list([nowhere]), P_TEST, T_TEST)
    assert sequence.stable == [liquid]
    assert not nowhere.stable


def test_stability_flags_describe_only_the_latest_walk(eutectic, eutectic_tangents,
                                                       solid_solid_tangent):
    """
    The flags are rewritten on every call, so a tangent stable at one state point
    does not stay marked when it loses at the next. Without the reset the flags
    would accumulate the union of every walk ever run on the list.
    """
    solid_solid_tangent.stable = True
    find_stability(eutectic, eutectic_tangents, P_TEST, T_TEST)
    assert not solid_solid_tangent.stable


def test_duplicate_tangents_resolve_to_the_first(eutectic, solid, liquid,
                                                 solid_solid_tangent):
    """
    Two candidates for the same tangent tie on both slope and mu2. The scan keeps
    the first, so the answer does not depend on how a duplicate got into the list.
    """
    def solved() -> common_tangent:
        return common_tangent(solid, liquid, 0.02, 0.3, 0.2, P_TEST, T_TEST)

    first, second = solved(), solved()
    assert first.slope() == pytest.approx(second.slope())
    tangents = tangent_list([solid_solid_tangent, first, second])

    sequence = find_stability(eutectic, tangents, P_TEST, T_TEST)
    assert sequence[1].stable is first
    assert not second.stable


def test_an_empty_system_has_no_sequence():
    """There is nothing to open the sequence with, which is an error."""
    with pytest.raises(ValueError):
        find_stability(binary_system(), tangent_list(), P_TEST, T_TEST)


# ---------------------------------------------------------------------------
# Selection rule
# ---------------------------------------------------------------------------


class fake_tangent:
    """
    A stand-in exposing only what the selection rule reads.

    Two tangents that leave the same phase with exactly equal slopes do not arise
    from the solver at any state point that is easy to write down, but the rule
    for them is part of the specification, so it is tested directly.
    """

    def __init__(self, ph1: binary_phase, x1: float, slope: float, mu_2: float):
        self.ph1 = ph1
        self.x1 = x1
        self.valid = True
        self._slope = slope
        self._mu_2 = mu_2

    def slope(self) -> float:
        return self._slope

    def mu_2(self) -> float:
        return self._mu_2


def test_the_steepest_descent_wins(liquid):
    """The most negative slope is selected regardless of where it sits in the list."""
    shallow = fake_tangent(liquid, 0.1, -100.0, 0.0)
    steep = fake_tangent(liquid, 0.2, -500.0, 0.0)
    assert _next_stable_tangent([shallow, steep], liquid, 0.0) is steep
    assert _next_stable_tangent([steep, shallow], liquid, 0.0) is steep


def test_equal_slopes_are_broken_by_the_lower_line(liquid):
    """
    Parallel tangents leaving the same phase are ordered on mu2, the value of the
    tangent line at X = 0: the lower line is the one on the hull.
    """
    high = fake_tangent(liquid, 0.1, -100.0, -1.0e3)
    low = fake_tangent(liquid, 0.2, -100.0, -2.0e3)
    assert _next_stable_tangent([high, low], liquid, 0.0) is low
    assert _next_stable_tangent([low, high], liquid, 0.0) is low


def test_a_tangent_behind_the_walk_is_not_selected(liquid):
    """
    Eligibility is X_start >= X_reached: a tangent starting exactly at the point
    reached is still open, one starting before it is behind and is skipped even
    when its slope is the steepest available.
    """
    behind = fake_tangent(liquid, 0.29, -900.0, 0.0)
    here = fake_tangent(liquid, 0.3, -100.0, 0.0)
    assert _next_stable_tangent([behind, here], liquid, 0.3) is here


def test_a_tangent_on_another_phase_is_not_selected(liquid, solid):
    """The walk may only leave the phase it is standing on."""
    elsewhere = fake_tangent(solid, 0.1, -900.0, 0.0)
    assert _next_stable_tangent([elsewhere], liquid, 0.0) is None


# ---------------------------------------------------------------------------
# The container
# ---------------------------------------------------------------------------


def test_add_rejects_an_object_that_is_neither_phase_nor_tangent():
    """A sequence holds phases and coexistences; anything else is a mistake upstream."""
    sequence = stable_sequence(P_TEST, T_TEST)
    for bad in (None, 0.5, "solid", object()):
        with pytest.raises(TypeError):
            sequence.add(bad, 0.0)


@pytest.mark.parametrize("X", (-1.0e-6, 1.5))
def test_add_rejects_a_composition_outside_the_axis(liquid, X):
    """Compositions live in [0, 1]; a tangency point outside it is not a boundary."""
    sequence = stable_sequence(P_TEST, T_TEST)
    with pytest.raises(ValueError):
        sequence.add(liquid, X)


def test_add_rejects_a_backwards_step(liquid, solid):
    """
    The sequence is ordered by composition, so a segment beginning before the one
    before it is a walk that has gone backwards -- caught here rather than
    silently producing an unorderable diagram.
    """
    sequence = stable_sequence(P_TEST, T_TEST)
    sequence.add(liquid, 0.5)
    with pytest.raises(ValueError):
        sequence.add(solid, 0.4)


def test_at_reports_the_segment_a_boundary_opens(eutectic, eutectic_tangents):
    """
    A composition sitting exactly on a boundary belongs to the segment starting
    there, so the tangency point x1 is already inside the coexistence.
    """
    sequence = find_stability(eutectic, eutectic_tangents, P_TEST, T_TEST)
    left = sequence.tangents()[0]
    assert sequence.at(left.x1) is left
    assert sequence.at(0.0) is sequence[0].stable
    assert sequence.at(1.0) is sequence[-1].stable


@pytest.mark.parametrize("X", (-0.1, 1.1))
def test_at_rejects_a_composition_outside_the_axis(eutectic, eutectic_tangents, X):
    """Nothing is stable off the composition axis."""
    sequence = find_stability(eutectic, eutectic_tangents, P_TEST, T_TEST)
    with pytest.raises(ValueError):
        sequence.at(X)


def test_at_rejects_an_empty_sequence():
    """An empty sequence has nothing stable in it to report."""
    with pytest.raises(ValueError):
        stable_sequence(P_TEST, T_TEST).at(0.5)


def test_bounds_run_from_one_segment_to_the_next(eutectic, eutectic_tangents):
    """Each segment ends where the next begins, and the last one runs out to X = 1."""
    sequence = find_stability(eutectic, eutectic_tangents, P_TEST, T_TEST)
    for i in range(len(sequence) - 1):
        assert sequence.bounds(i) == (sequence.X[i], sequence.X[i + 1])
    assert sequence.bounds(len(sequence) - 1) == (sequence.X[-1], 1.0)
    assert sequence.bounds(-1) == (sequence.X[-1], 1.0)


def test_clear_empties_the_sequence(liquid):
    """Clearing leaves the sequence reusable at the same state point."""
    sequence = stable_sequence(P_TEST, T_TEST)
    sequence.add(liquid, 0.0)
    sequence.clear()
    assert len(sequence) == 0
    assert sequence.stable == [] and sequence.X == []
