"""
The three-phase coincidence field and the univariant curves traced from it.

``univariant.error(P, T)`` is zero where three phases coexist and positive
elsewhere, so everything downstream -- the curve tracer, and eventually the
phase diagram -- inherits whatever this function gets wrong. It is also a
function whose output is easy to make plausible and hard to make right: a field
that is merely small in roughly the right place will still produce curves that
look like a phase diagram. The tests are therefore split into two halves that
fail for different reasons.

The first half tests the geometric kernel, ``_min_pair_mismatch``, against
straight lines whose disagreement is known by hand. That is where the choice to
compare tangents at the ends of their *combined* span lives, and the case that
pins it down is two lines that cross in the middle of the span: they agree
exactly at one composition while describing completely different equilibria, and
a comparison made anywhere near that composition would call them coincident.

The second half tests the field against a system whose univariant curve is known
independently of the solver. Every phase is built with the same endmember on
both sides, so its Gibbs curve is symmetric about X = 0.5 and, where a
miscibility gap is open, its self-tangent is the horizontal line through its two
minima. Two such phases therefore share a horizontal tangent exactly when their
minima sit at the same height, and

    min G_alpha(P, T) == min G_beta(P, T)

is a statement about Gibbs energies alone -- no tangent construction, no
fsolve -- that can be solved for T at each P and used as the reference answer.
The asymmetric system that follows gives up that closed form deliberately: a
mirror-symmetric system cannot detect a composition convention applied
backwards, and both the crossing polynomial and the tangency-guess logic beneath
this module have exactly that failure mode.

Pressures here are of order gigapascals, where solids are the sensible phases,
so the endmembers use a Birch-Murnaghan EOS rather than the van der Waals
fixtures in ``conftest``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar

from model.curves.curve_tracer import CurveTracer
from model.curves.track import Track
from model.examples import OneFluidPhaseSpec, example
from model.solvers.envelope import undercut
from model.solvers.univariant import (COINCIDENCE_TOL, NOT_COINCIDENT,
                                      _best_pair, _min_pair_mismatch,
                                      _phase_triples, _shared_line,
                                      _tag_stability, trace_univariants,
                                      univariant)
from model.thermo.component import endmember
from model.thermo.eos.birch_murnaghan import BirchMurnaghan3rd
from model.thermo.heat_capacity.haas_fisher import HaasFisher
from model.thermo.phase import binary_phase, phase
from model.thermo.system import binary_system

from tests.conftest import constant_excess

P_REF, T_REF = 1.0e5, 298.15

# Pressures at which the univariant curve of the symmetric system below sits
# comfortably inside the window: both phases still have an open miscibility gap
# and both self-tangents exist. Outside roughly 1.4-2.8 GPa the gap of the
# W = 22 kJ/mol phase closes and the tangent set degenerates.
P_ON_CURVE = (1.5e9, 1.9e9, 2.3e9)

# Window for the tracing tests. The curve runs diagonally across it, entering
# through the west edge near 664 K and leaving through the east edge near 854 K,
# so both ends are seedable. It is kept small on purpose: every evaluation of the
# field solves several tangents, and the tracer asks for thousands of them.
WINDOW = (2.0e9, 640.0, 2.4e9, 880.0)
RESOLUTION = ((WINDOW[2] - WINDOW[0]) / 12.0, (WINDOW[3] - WINDOW[1]) / 12.0)
EDGE_DIVISIONS = 8

# The driver traces every phase triple, so it does the work of the plain tracer
# several times over. It is given a narrower window: what it has to demonstrate
# is which triples get searched and how the results are tagged, not the reach of
# the march, which the tracer test above covers.
SMALL_WINDOW = (2.2e9, 740.0, 2.4e9, 880.0)
SMALL_RESOLUTION = ((SMALL_WINDOW[2] - SMALL_WINDOW[0]) / 6.0,
                    (SMALL_WINDOW[3] - SMALL_WINDOW[1]) / 6.0)
SMALL_EDGE_DIVISIONS = 4


# ---------------------------------------------------------------------------
# The geometric kernel
# ---------------------------------------------------------------------------


class _line:
    """A straight line standing in for a solved common tangent.

    ``_min_pair_mismatch`` uses only the four things a tangent exposes as a
    line: its two feet, its value at a composition, and whether it is the same
    tangent as another. Supplying those directly is what lets the disagreement
    between two lines be known exactly, which a solved ``common_tangent`` -- whose
    feet come out of fsolve -- cannot offer.

    :ivar label: Identity used by :meth:`same_as`; equal labels mean one tangent.
    """

    def __init__(self, slope: float, intercept: float,
                 x1: float = 0.2, x2: float = 0.8, label: object = None):
        self.slope_ = slope
        self.intercept_ = intercept
        self.x1 = x1
        self.x2 = x2
        self.label = object() if label is None else label

    def value_at(self, X: float) -> float:
        return self.slope_ * X + self.intercept_

    def same_as(self, other: "_line") -> bool:
        return self.label is other.label


def test_mismatch_of_too_few_tangents_is_not_coincident():
    """
    A coincidence is a statement about two tangents. With fewer than two there is
    nothing to compare and the answer must be the sentinel, not zero: zero would
    mark every (P, T) where the tangent construction found nothing as a univariant
    point, which is most of the diagram.
    """
    assert _min_pair_mismatch([]) == NOT_COINCIDENT
    assert _min_pair_mismatch([_line(0.0, 0.0)]) == NOT_COINCIDENT


def test_parallel_tangents_disagree_by_their_offset():
    """
    Two parallel lines are the same distance apart everywhere, so the summed
    squared gap over the two ends of the span is 2 d^2 and its root is d sqrt(2).
    """
    offset = 250.0
    pair = [_line(-1000.0, 5000.0), _line(-1000.0, 5000.0 + offset)]
    assert _min_pair_mismatch(pair) == pytest.approx(offset * np.sqrt(2.0))


def test_coincident_tangents_have_no_mismatch():
    """The whole point: two distinct tangents lying on one line disagree by nothing."""
    pair = [_line(-1000.0, 5000.0), _line(-1000.0, 5000.0)]
    assert _min_pair_mismatch(pair) == pytest.approx(0.0, abs=1.0e-12)


def test_tangents_crossing_mid_span_are_not_called_coincident():
    """
    Two lines that cross in the middle of their span agree exactly at the
    crossing and disagree everywhere else, so they must not be called
    coincident. They are compared at X = 0 and X = 1, the chemical potentials
    each line assigns, where lines crossing at X = 0.5 with slopes of +s and -s
    are s apart at each end.
    """
    slope = 1000.0
    crossing = [_line(+slope, -slope * 0.5), _line(-slope, +slope * 0.5)]
    assert _min_pair_mismatch(crossing) == pytest.approx(slope * np.sqrt(2.0))


def test_the_comparison_does_not_depend_on_where_the_feet_are():
    """
    The mismatch is a statement about the two lines -- the chemical potentials
    they assign -- not about the stretch of axis their feet happen to cover.
    Moving the feet leaves it unchanged.
    """
    wide = [_line(-2000.0, 700.0, x1=0.0, x2=1.0), _line(+2000.0, -700.0, x1=0.0, x2=1.0)]
    narrow = [_line(-2000.0, 700.0, x1=0.3, x2=0.4), _line(+2000.0, -700.0, x1=0.34, x2=0.36)]
    assert _min_pair_mismatch(wide) == pytest.approx(_min_pair_mismatch(narrow))
    assert _min_pair_mismatch(wide) == pytest.approx(np.hypot(1400.0, 2600.0))


def test_sliver_tangents_with_different_slopes_are_not_coincident():
    """
    Regression: two narrow tie lines at almost the same composition agree at
    both ends of their combined span whatever their slopes, because the span
    itself has collapsed. Example 7 traced a false three-phase curve out of such
    pairs -- slopes 6.9e4 J/mol apart, a span 7.5e-8 wide, and a span-end
    mismatch of 4e-3 J/mol. Compared at the ends of the axis, the pair below is
    tens of kJ/mol apart, as its lines really are.
    """
    X0, width = 0.4973, 7.5e-8
    shallow = _line(-120165.0, 0.0, x1=X0, x2=X0 + width)
    steep = _line(-51565.0, (-120165.0 + 51565.0) * X0, x1=X0, x2=X0 + width)
    assert abs(shallow.value_at(X0) - steep.value_at(X0)) < 1.0e-6
    assert _min_pair_mismatch([shallow, steep]) > 3.0e4


def test_duplicate_tangents_are_not_a_coincidence():
    """
    A tangent agrees with a copy of itself perfectly. Duplicates arise whenever
    two phase pairs of a triple collapse onto one, so leaving them in would report
    a coincidence across the whole window rather than on a curve.
    """
    shared = object()
    duplicates = [_line(-1000.0, 5000.0, label=shared),
                  _line(-1000.0, 5000.0, label=shared)]
    assert _min_pair_mismatch(duplicates) == NOT_COINCIDENT


def test_mismatch_is_the_smallest_over_all_pairs():
    """
    The reported error is the closest any two tangents come to coinciding, so one
    agreeing pair is enough however badly the other pairs disagree.
    """
    tangents = [_line(-1000.0, 5000.0),
                _line(-1000.0, 5000.0 + 1.0e-9),
                _line(+4000.0, -20000.0)]
    assert _min_pair_mismatch(tangents) < 1.0e-6


# ---------------------------------------------------------------------------
# A system whose univariant curve is known independently
# ---------------------------------------------------------------------------


def _solid(V0: float, K0: float, H0: float, S0: float) -> endmember:
    """Build a solid endmember; all share one Cp model so that mu differences
    reduce to reference-state and volume terms."""
    return endmember(BirchMurnaghan3rd(V0, K0, 4.0),
                     HaasFisher(30.0, -100.0, -1.0e5, 1.0e7),
                     np.array([P_REF, T_REF, H0, S0]))


@pytest.fixture(scope="module")
def phase_alpha() -> binary_phase:
    """Symmetric phase with the wider miscibility gap (Tc ~ 1804 K)."""
    a = _solid(1.20e-5, 120.0e9, -1.0000e5, 100.0)
    return binary_phase(a, a, constant_excess(30000.0, P_REF))


@pytest.fixture(scope="module")
def phase_beta() -> binary_phase:
    """Symmetric phase with the narrower gap (Tc ~ 1323 K), denser and stiffer.

    Its smaller reference volume is what makes the coincidence with
    ``phase_alpha`` move with pressure, so the univariant locus is a curve in
    (P, T) rather than a single temperature.
    """
    b = _solid(1.00e-5, 150.0e9, -0.9930e5, 95.0)
    return binary_phase(b, b, constant_excess(22000.0, P_REF))


@pytest.fixture(scope="module")
def coincidence(phase_alpha, phase_beta) -> univariant:
    """The coincidence field of alpha's miscibility gap against beta."""
    return univariant(phase_alpha, phase_alpha, phase_beta)


def _G_min(ph: phase, P: float, T: float) -> float:
    """Height of a symmetric phase's Gibbs minimum; both minima are equal."""
    return float(ph.G(ph.minima(P, T)[0], P, T))


def _T_univariant(phase_alpha: phase, phase_beta: phase,
                  P: float) -> float:
    """Temperature at which the two phases' Gibbs minima sit at the same height.

    This is the univariant condition for these symmetric phases, derived from
    the Gibbs energies alone, and is the reference the coincidence field is
    checked against.
    """
    return float(brentq(
        lambda T: _G_min(phase_alpha, P, T) - _G_min(phase_beta, P, T),
        400.0, 1200.0))


@pytest.mark.parametrize("P", P_ON_CURVE)
def test_error_vanishes_on_the_independently_computed_curve(
        coincidence, phase_alpha, phase_beta, P):
    """
    At the temperature where the two phases' Gibbs minima coincide, the field
    must be zero to well within any tolerance the tracer would use. The reference
    temperature comes from the Gibbs energies alone, so this is not the solver
    confirming its own answer.
    """
    T = _T_univariant(phase_alpha, phase_beta, P)
    assert coincidence(P, T) < 1.0e-3


@pytest.mark.parametrize("P", P_ON_CURVE)
def test_error_grows_away_from_the_curve(coincidence, phase_alpha, phase_beta, P):
    """
    The field must actually locate the curve rather than being small everywhere.

    Off the curve the mismatch between alpha's self-tangent and the alpha-beta
    tangent is the gap in height between the two phases' Gibbs minima, which
    opens linearly in ``T`` at a rate set by their entropy difference -- about
    5 J/(mol K) here, from the reference entropies 100 and 95. So the field must
    grow in proportion to the distance off the curve, and ten kelvin off it must
    already stand well clear of the tracer's threshold, or the traced curve
    would be a band rather than a line.

    The seeded solve used to miss the alpha-beta tangents entirely away from the
    curve, which made the field infinite there and hid this structure; the slope
    solver finds them, and the field is the clean V it should be.
    """
    T = _T_univariant(phase_alpha, phase_beta, P)
    for sign in (-1.0, +1.0):
        e5, e10 = coincidence(P, T + 5.0 * sign), coincidence(P, T + 10.0 * sign)
        assert e10 == pytest.approx(2.0 * e5, rel=0.05)
        assert e10 > 10.0 * COINCIDENCE_TOL


@pytest.mark.parametrize("P", P_ON_CURVE)
def test_the_coinciding_tangents_share_a_slope_and_an_intercept(
        coincidence, phase_alpha, phase_beta, P):
    """
    Three phases coexist when their tangents are one line, so on the curve some
    pair of collected tangents must agree in both slope and intercept. The field
    reports a distance between line values; this checks the geometric statement
    behind it, which the field could satisfy accidentally by comparing two lines
    that happen to be close at two compositions.
    """
    T = _T_univariant(phase_alpha, phase_beta, P)
    tangents = coincidence.tangents(P, T)
    assert len(tangents) >= 2

    agreeing = [
        (t1, t2)
        for i, t1 in enumerate(tangents)
        for t2 in tangents[i + 1:]
        if not t1.same_as(t2)
        and abs(float(t1.slope()) - float(t2.slope())) < 1.0e-3
        and abs(float(t1.intercept()) - float(t2.intercept())) < 1.0e-3
    ]
    assert agreeing, (
        "no two distinct tangents share a line at the univariant point: "
        f"{[(float(t.slope()), float(t.intercept())) for t in tangents]}")


def test_error_is_invariant_under_permutation_of_the_phases(
        phase_alpha, phase_beta):
    """
    The three phases enter symmetrically -- the field collects the tangents of
    every distinct pair -- so the order they are given in cannot change which
    curve is found.

    The agreement is not exact and cannot be: which phase of a pair is passed
    first decides which curve ``intersection_with`` is asked about and which foot
    of the tangent is seeded first, and fsolve then converges from a different
    starting point. What must not happen is a change large enough to move the
    curve, so the comparison is made against the tracer's own threshold.
    """
    P = 2.1e9
    T = _T_univariant(phase_alpha, phase_beta, P)
    orderings = (
        univariant(phase_alpha, phase_alpha, phase_beta),
        univariant(phase_alpha, phase_beta, phase_alpha),
        univariant(phase_beta, phase_alpha, phase_alpha),
    )
    for T_probe in (T, T + 25.0):
        errors = [field(P, T_probe) for field in orderings]
        for other in errors[1:]:
            assert other == pytest.approx(
                errors[0], rel=1.0e-6, abs=1.0e-3 * COINCIDENCE_TOL)


def test_a_repeated_phase_contributes_its_self_tangent_once(
        coincidence, phase_alpha, phase_beta):
    """
    Naming a phase twice collapses two of the three pairs into one. The pair must
    not be collected twice: duplicate tangents are skipped by ``same_as``, but a
    duplicated collection also doubles the cost of every evaluation of a field
    that the tracer calls thousands of times.
    """
    P = 2.1e9
    T = _T_univariant(phase_alpha, phase_beta, P)
    pairs = coincidence._distinct_pairs()
    assert len(pairs) == 2
    assert sum(1 for a, b in pairs if a == b) == 1, "expected one self-pair"

    all_distinct = univariant(phase_alpha, phase_beta,
                              binary_phase(phase_beta.component1,
                                           phase_beta.component2, constant_excess(1000.0, P_REF)))
    assert len(all_distinct._distinct_pairs()) == 3


def test_error_is_not_coincident_where_the_tangents_run_out(
        coincidence, phase_alpha, phase_beta):
    """
    Above the critical temperature of the narrower gap there is no self-tangent
    to compare against, and the field must say so rather than returning a small
    number. The tracer treats a non-finite error as unreachable; a finite
    fabricated value would draw a curve through it.
    """
    T_hot = 1.05 * phase_beta.excess.W(P_REF) / (2.0 * 8.314462618)
    assert phase_beta.is_one_canyon(3.0e9, T_hot), "fixture gap has not closed"
    assert coincidence(3.0e9, T_hot) == NOT_COINCIDENT


# ---------------------------------------------------------------------------
# Tracing
# ---------------------------------------------------------------------------


def test_the_traced_curve_follows_the_independently_computed_one(
        coincidence, phase_alpha, phase_beta):
    """
    End to end: the tracer must recover the univariant curve across the window,
    and every vertex it reports must sit on the locus computed from the Gibbs
    minima. A curve that merely stays inside the tolerance band of the field
    would pass the pointwise error check below but drift away from the reference.
    """
    tracer = CurveTracer(coincidence, WINDOW, RESOLUTION,
                         tol=COINCIDENCE_TOL, edge_divisions=EDGE_DIVISIONS)
    tracks = tracer.trace()
    assert tracks, "no univariant curve was traced"

    track = max(tracks, key=len)
    assert len(track) > 8, "the march stopped almost immediately"

    for P, T in track:
        assert coincidence(P, T) < COINCIDENCE_TOL
        assert abs(T - _T_univariant(phase_alpha, phase_beta, P)) < 0.5

    pressures = [P for P, _ in track]
    assert max(pressures) - min(pressures) > 0.5 * (WINDOW[2] - WINDOW[0]), (
        "the track covers only a small part of the window")


def test_phase_triples_cover_repeated_and_distinct_combinations(
        phase_alpha, phase_beta):
    """
    All three families of triple must be searched. The one with a repeated phase
    is the easy one to leave out and the expensive one to lose: it is where a
    miscibility gap meets a tangent to another phase, which is the only kind of
    univariant curve a two-phase system has at all. The one with a phase
    repeated three times is a three-phase line inside a single phase, the only
    kind a one-phase system has.

    For n phases that is n(n-1) ordered pairs as (i, i, j), plus the
    combinations of three distinct phases, plus the n triples (i, i, i).
    """
    two = binary_system(phase_alpha, phase_beta)
    # (a,a,b) and (b,b,a); no distinct triple; (a,a,a) and (b,b,b)
    assert len(_phase_triples(two)) == 2 + 2

    gamma = binary_phase(phase_beta.component1, phase_beta.component2, constant_excess(1000.0, P_REF))
    three = binary_system(phase_alpha, phase_beta, gamma)
    triples = _phase_triples(three)
    assert len(triples) == 3 * 2 + 1 + 3
    repeated = [t for t in triples if t[0] == t[1] != t[2]]
    distinct = [t for t in triples if t[0] != t[1] and t[1] != t[2] and t[0] != t[2]]
    single = [t for t in triples if t[0] == t[1] == t[2]]
    assert len(repeated) == 6 and len(distinct) == 1 and len(single) == 3
    assert triples[-3:] == single  # searched last, after the other families


def test_trace_univariants_tags_each_track_with_its_phase_triple(
        phase_alpha, phase_beta):
    """
    A track is only useful downstream if it knows which phases it belongs to, and
    the driver must search the triples with a repeated phase: this curve is the
    coincidence of one phase's miscibility gap with a tangent to another, and a
    driver that only looked at triples of distinct phases would miss it entirely.
    """
    tracks = trace_univariants(binary_system(phase_alpha, phase_beta),
                               SMALL_WINDOW, SMALL_RESOLUTION,
                               tol=COINCIDENCE_TOL,
                               edge_divisions=SMALL_EDGE_DIVISIONS)
    assert tracks, "the driver found no univariant curves"
    for track in tracks:
        assert len(track.phases) == 3
        assert sum(1 for ph in track.phases if ph == phase_alpha) >= 1
        assert sum(1 for ph in track.phases if ph == phase_beta) >= 1
        assert any(track.phases[i] == track.phases[j]
                   for i, j in ((0, 1), (0, 2), (1, 2))), (
            "a two-phase system can only give a univariant curve from a triple "
            "with a repeated phase")


# ---------------------------------------------------------------------------
# Stability: which stretches of a univariant curve the equilibrium visits
# ---------------------------------------------------------------------------


def _on_curve_track(phase_alpha, phase_beta) -> Track:
    """A track through the independently computed univariant points.

    Every flag starts False, so a passing stability test shows the tagging set
    it rather than inheriting ``Track``'s default of True.
    """
    track = Track()
    for P in P_ON_CURVE:
        track.add(P, _T_univariant(phase_alpha, phase_beta, P), stable=False)
    return track


def test_a_univariant_curve_with_nothing_below_it_is_stable(
        coincidence, phase_alpha, phase_beta):
    """In a system of just its own phases the shared line supports everything.

    On this curve the shared line is horizontal through both phases' minima,
    which lie on or above it by construction.
    """
    track = _on_curve_track(phase_alpha, phase_beta)
    _tag_stability(track, binary_system(phase_alpha, phase_beta), coincidence)
    assert all(track.stable)


def test_a_fourth_phase_below_the_shared_line_makes_the_curve_metastable(
        coincidence, phase_alpha, phase_beta):
    """The coincidence field cannot see a phase outside its triple; the tag can.

    ``deep`` is alpha with its endmember enthalpy lowered by 5 kJ/mol, so its
    Gibbs curve lies 5 kJ/mol below alpha's everywhere -- below the shared line
    on the whole curve. The error field is unchanged by adding it, because the
    triple does not contain it; only the stability tag reflects it.
    """
    deep = binary_phase(_solid(1.20e-5, 120.0e9, -1.0500e5, 100.0),
                        _solid(1.20e-5, 120.0e9, -1.0500e5, 100.0), constant_excess(30000.0, P_REF))
    track = _on_curve_track(phase_alpha, phase_beta)
    track.stable = [True] * len(track)
    _tag_stability(track, binary_system(phase_alpha, phase_beta, deep),
                   coincidence)
    assert not any(track.stable)


@pytest.fixture(scope="module")
def example_8():
    """The applet's example 8: phases A, B, C and Liquid."""
    return example(8)


@pytest.fixture(scope="module")
def example_8_abl(example_8) -> univariant:
    """The A-B-Liquid univariant field of example 8."""
    by_name = {ph.name: ph for ph in example_8}
    return univariant(by_name["A"], by_name["B"], by_name["Liquid"])


class TestSchreinemakersExample8:
    """The A-B-Liquid curve of the applet's example 8 changes stability at an
    invariant point.

    Schreinemakers' rules require every univariant curve through an invariant
    point to be stable on one side of it and metastable on the other, the
    metastable side being where the one phase absent from the curve -- here C --
    lies below the three-phase line. Tracks used to carry no stability at all,
    so this curve was drawn solid straight through the invariant point, near
    1040 K and 7100 bar, and on to 20 kbar.

    The two state points are consecutive points of the traced curve either side
    of that invariant point, recorded at full precision: the tracer puts them on
    the curve only to within :data:`COINCIDENCE_TOL`, so rounding them moves
    them off it.
    """

    P_STABLE, T_STABLE = 7.0e8, 1038.134366463394
    P_META, T_META = 8.0e8, 1053.3074201867746

    def test_both_state_points_are_on_the_curve(self, example_8_abl):
        field = example_8_abl
        assert field.error(self.P_STABLE, self.T_STABLE) < COINCIDENCE_TOL
        assert field.error(self.P_META, self.T_META) < COINCIDENCE_TOL

    def test_the_curve_is_stable_below_the_invariant_point_and_not_above(
            self, example_8, example_8_abl):
        system, field = example_8, example_8_abl
        track = Track()
        track.add(self.P_STABLE, self.T_STABLE, stable=False)
        track.add(self.P_META, self.T_META, stable=True)
        _tag_stability(track, system, field)
        assert track.stable == [True, False]

    def test_the_phase_below_the_metastable_extension_is_the_absent_one(
            self, example_8, example_8_abl):
        """It is C -- the phase the A-B-Liquid curve lacks -- that undercuts it.

        C is a line compound at X = 1, and its foot there lies past the float64
        ceiling, so the envelope test finds it at the endpoint. About 1.07
        kJ/mol at 8000 bar, a kilobar past the invariant point.
        """
        system, field = example_8, example_8_abl
        _, pair = _best_pair(field.tangents(self.P_META, self.T_META))
        slope, intercept = _shared_line(pair)
        margin, culprit, X = undercut(system, slope, intercept,
                                      self.P_META, self.T_META)
        assert culprit.name == "C"
        assert X == pytest.approx(1.0, abs=1.0e-12)
        assert margin == pytest.approx(-1073.6, abs=5.0)


# ---------------------------------------------------------------------------
# An asymmetric system, where no closed form is available
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def asymmetric_field() -> univariant:
    """
    The same construction with the two endmembers of each phase made different.

    Nothing here is symmetric about X = 0.5, so the crossing polynomial and the
    tangency guesses are exercised in the orientation they will actually be used
    in. The price is that the univariant temperature is no longer available in
    closed form and has to be located by minimising the field itself -- which is
    why the check below is on the geometry of the tangents, not on the value of
    the minimum.
    """
    a1 = _solid(1.20e-5, 120.0e9, -1.0000e5, 100.0)
    a2 = _solid(1.25e-5, 120.0e9, -0.9500e5, 102.0)
    b1 = _solid(1.00e-5, 150.0e9, -0.9930e5, 95.0)
    b2 = _solid(1.05e-5, 150.0e9, -0.9430e5, 97.0)
    return univariant(binary_phase(a1, a2, constant_excess(30000.0, P_REF)),
                      binary_phase(b1, b2, constant_excess(22000.0, P_REF)),
                      binary_phase(b1, b2, constant_excess(22000.0, P_REF)))


@pytest.fixture(scope="module")
def asymmetric_point(asymmetric_field) -> tuple[float, float]:
    """Locate the univariant temperature of the asymmetric system at 2.3 GPa.

    The field is +inf wherever it has fewer than two tangents to compare, which
    no minimiser can work with, so non-finite values are replaced by a large
    finite penalty -- the same device ``CurveTracer`` uses internally.
    """
    P = 2.3e9

    def penalised(T: float) -> float:
        value = asymmetric_field(P, T)
        return value if np.isfinite(value) else 1.0e30

    found = minimize_scalar(penalised, bounds=(600.0, 1000.0),
                            method="bounded", options={"xatol": 1.0e-7})
    return P, float(found.x)


def test_asymmetric_system_has_a_univariant_point_with_coincident_tangents(
        asymmetric_field, asymmetric_point):
    """
    On an asymmetric system the field must still fall to zero somewhere, and the
    two tangents that achieve it must lie on one line. Slope and intercept are
    checked directly because there is no independent reference curve here; what
    makes the test meaningful is that the minimum is deep -- a field that merely
    dipped could not put two tangents on the same line to within a millijoule.
    """
    P, T = asymmetric_point
    assert asymmetric_field(P, T) < 1.0e-3

    tangents = asymmetric_field.tangents(P, T)
    agreeing = [
        (t1, t2)
        for i, t1 in enumerate(tangents)
        for t2 in tangents[i + 1:]
        if not t1.same_as(t2)
        and abs(float(t1.slope()) - float(t2.slope())) < 1.0e-2
        and abs(float(t1.intercept()) - float(t2.intercept())) < 1.0e-2
    ]
    assert agreeing, (
        "the minimum of the field is not a coincidence of two tangents: "
        f"{[(float(t.slope()), float(t.intercept())) for t in tangents]}")


def test_asymmetric_tangents_are_not_mirror_images(asymmetric_field,
                                                   asymmetric_point):
    """
    Guards the guard: if the fixture were accidentally symmetric this file's
    asymmetric half would test nothing, and a composition convention applied
    backwards would go unnoticed here exactly as it did in the crossing tests.
    """
    P, T = asymmetric_point
    tangents = asymmetric_field.tangents(P, T)
    feet = sorted((float(t.x1), float(t.x2)) for t in tangents)
    mirrored = sorted((1.0 - x2, 1.0 - x1) for x1, x2 in feet)
    assert not np.allclose(feet, mirrored, atol=1.0e-6), (
        "the asymmetric fixture is symmetric about X = 0.5 after all")


# ---------------------------------------------------------------------------
# A three-phase line inside one phase. The van Konynenburg-Scott (1980) figure 7
# type-II van der Waals one-fluid mixture has a liquid-liquid-vapour line ending
# at an upper critical endpoint, and all three of its phases are dips of the one
# stable-root Gibbs curve: the line is a tangent touching a single phase at three
# feet, the triple (i, i, i). The reference is the independent van der Waals
# three-phase solve of tests/analytic/vdw_three_phase_line.py.
# ---------------------------------------------------------------------------

_LLV = json.loads((Path(__file__).parent / "data" / "vdw_three_phase_line.json").read_text())
_LLV_T = np.array([point["T"] for point in _LLV["points"]])
_LLV_P = np.array([point["P"] for point in _LLV["points"]])
_LLV_TC1, _LLV_PC1 = _LLV["system"]["Tc1"], _LLV["system"]["Pc1"]


@pytest.fixture(scope="module")
def type_ii_fluid() -> phase:
    """The vK-S figure 7 mixture, as one stable-root one-fluid phase."""
    s = _LLV["system"]
    return OneFluidPhaseSpec(name="Fluid", a1=s["a1"], b1=s["b1"], a2=s["a2"],
                             b2=s["b2"], k12=s["k12"]).build()


@pytest.mark.parametrize("point", _LLV["points"][::10],
                         ids=lambda p: f"Tr={p['T'] / _LLV_TC1:.3f}")
def test_one_phase_supplies_all_three_feet_of_a_three_phase_line(type_ii_fluid, point):
    """At a reference three-phase state the phase's three self-tangents are one line.

    Each of the three tie lines -- liquid-liquid, liquid-vapour and the outer
    liquid-vapour one -- must survive the admissibility filter, although the
    middle liquid's foot lies between the outermost canyons: it is a tangency
    to a middle canyon, not a reach across a gap.
    """
    P, T = point["P"], point["T"]
    field = univariant(type_ii_fluid, type_ii_fluid, type_ii_fluid)
    tangents = field.tangents(P, T)
    assert len(tangents) == 3
    feet = sorted({round(float(X), 5) for tangent in tangents for X in (tangent.x1, tangent.x2)})
    assert np.allclose(feet, point["X"], atol=1e-4)
    assert field.error(P, T) < 1e-6


def test_a_phase_with_one_gap_has_no_three_phase_line_of_its_own(phase_alpha):
    """Two canyons give one self-tangent, and so nothing for it to coincide with."""
    field = univariant(phase_alpha, phase_alpha, phase_alpha)
    for P in P_ON_CURVE:
        for T in (600.0, 800.0, 1000.0):
            assert field.error(P, T) == NOT_COINCIDENT


def test_single_phase_three_phase_line_matches_the_independent_vdw_solution(type_ii_fluid):
    """The traced liquid-liquid-vapour line is the reference line, up to its endpoint.

    The window's west edge, Tr = 0.8, crosses the line, so an edge scan seeds
    it. The track is the (i, i, i) triple's, is stable throughout (nothing else
    in a one-phase system can undercut it), lies on the reference to within a
    few Pa, and runs on past the reference's last point, Tr = 0.90, to the upper
    critical endpoint near Tr = 0.905, where the two liquids' canyons merge.
    """
    window = (0.2 * _LLV_PC1, 0.8 * _LLV_TC1, 0.7 * _LLV_PC1, 0.95 * _LLV_TC1)
    resolution = ((window[2] - window[0]) / 100, (window[3] - window[1]) / 100)
    (track,) = trace_univariants(binary_system(type_ii_fluid), window, resolution,
                                 edge_divisions=2, interior_divisions=1)
    assert track.phases == (type_ii_fluid,) * 3
    assert all(track.stable)
    P = np.array([p.P for p in track])
    T = np.array([p.T for p in track])
    on_reference = T <= _LLV_T[-1]
    assert np.max(np.abs(P[on_reference] - np.interp(T[on_reference], _LLV_T, _LLV_P))) < 50.0
    assert T.min() == pytest.approx(0.8 * _LLV_TC1)
    assert 0.900 < T.max() / _LLV_TC1 < 0.91
