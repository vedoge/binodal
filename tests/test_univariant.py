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

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar

from model.curves.curve_tracer import CurveTracer
from model.solvers.univariant import (COINCIDENCE_TOL, NOT_COINCIDENT,
                                      _min_pair_mismatch, _phase_triples,
                                      trace_univariants, univariant)
from model.thermo.component import endmember
from model.thermo.eos.birch_murnaghan import BirchMurnaghan3rd
from model.thermo.heat_capacity.haas_fisher import HaasFisher
from model.thermo.phase import binary_phase
from model.thermo.system import binary_system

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
    Two lines that cross in the middle of the span agree exactly at the crossing
    and disagree everywhere else. This is the case that decides where the
    comparison is made: measured at the crossing they are indistinguishable,
    measured at the ends of the span they are as far apart as they ever get.

    The lines below cross at X = 0.5, the midpoint of the [0.2, 0.8] span, and
    are ``separation`` apart at each end.
    """
    separation = 600.0
    # Equal and opposite slopes about X = 0.5: each line is separation/2 from
    # the crossing value at an end 0.3 away, so the slope is separation/0.6.
    slope = separation / 0.6
    crossing = [_line(+slope, -slope * 0.5), _line(-slope, +slope * 0.5)]
    assert _min_pair_mismatch(crossing) == pytest.approx(separation * np.sqrt(2.0))


def test_comparison_spans_the_union_of_the_two_tangents():
    """
    The span compared is the union of the two tangents' feet, not their overlap.
    A tangent reaching further out than its partner carries the disagreement out
    with it, and clipping to the shared range would hide exactly that.

    Here the two lines are made to intersect at X = 0.35, the midpoint of the
    narrow tangent's own span, so any comparison confined to the narrow tangent
    would report a far smaller disagreement than the union does.
    """
    narrow = _line(+2000.0, -2000.0 * 0.35, x1=0.3, x2=0.4)
    wide = _line(-2000.0, +2000.0 * 0.35, x1=0.0, x2=1.0)
    union = _min_pair_mismatch([narrow, wide])
    # Union span [0.0, 1.0]: the lines differ by 2*2000*|X - 0.35| at each end.
    expected = np.hypot(2.0 * 2000.0 * 0.35, 2.0 * 2000.0 * 0.65)
    assert union == pytest.approx(expected)
    overlap = np.hypot(2.0 * 2000.0 * 0.05, 2.0 * 2000.0 * 0.05)
    assert union > 5.0 * overlap, "the union span is not being used"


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
    return binary_phase(a, a, 30000.0)


@pytest.fixture(scope="module")
def phase_beta() -> binary_phase:
    """Symmetric phase with the narrower gap (Tc ~ 1323 K), denser and stiffer.

    Its smaller reference volume is what makes the coincidence with
    ``phase_alpha`` move with pressure, so the univariant locus is a curve in
    (P, T) rather than a single temperature.
    """
    b = _solid(1.00e-5, 150.0e9, -0.9930e5, 95.0)
    return binary_phase(b, b, 22000.0)


@pytest.fixture(scope="module")
def coincidence(phase_alpha, phase_beta) -> univariant:
    """The coincidence field of alpha's miscibility gap against beta."""
    return univariant(phase_alpha, phase_alpha, phase_beta)


def _G_min(phase: binary_phase, P: float, T: float) -> float:
    """Height of a symmetric phase's Gibbs minimum; both minima are equal."""
    return float(phase.G(phase.min_1(P, T), P, T))


def _T_univariant(phase_alpha: binary_phase, phase_beta: binary_phase,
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
    Ten kelvin off, the disagreement must be larger than the tracer's threshold
    by orders of magnitude, or the traced curve would be a band.
    """
    T = _T_univariant(phase_alpha, phase_beta, P)
    for dT in (-10.0, +10.0):
        assert coincidence(P, T + dT) > 100.0 * COINCIDENCE_TOL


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
                                           phase_beta.component2, 1000.0))
    assert len(all_distinct._distinct_pairs()) == 3


def test_error_is_not_coincident_where_the_tangents_run_out(
        coincidence, phase_alpha, phase_beta):
    """
    Above the critical temperature of the narrower gap there is no self-tangent
    to compare against, and the field must say so rather than returning a small
    number. The tracer treats a non-finite error as unreachable; a finite
    fabricated value would draw a curve through it.
    """
    T_hot = 1.05 * phase_beta.mixing_parameter / (2.0 * 8.314462618)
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
    Both families of triple must be searched. The one with a repeated phase is
    the easy one to leave out and the expensive one to lose: it is where a
    miscibility gap meets a tangent to another phase, which is the only kind of
    univariant curve a two-phase system has at all.

    For n phases that is n(n-1) ordered pairs as (i, i, j), plus the
    combinations of three distinct phases.
    """
    two = binary_system(phase_alpha, phase_beta)
    assert len(_phase_triples(two)) == 2  # (a,a,b) and (b,b,a); no distinct triple

    gamma = binary_phase(phase_beta.component1, phase_beta.component2, 1000.0)
    three = binary_system(phase_alpha, phase_beta, gamma)
    triples = _phase_triples(three)
    assert len(triples) == 3 * 2 + 1
    repeated = [t for t in triples if t[0] == t[1]]
    distinct = [t for t in triples if t[0] != t[1] and t[1] != t[2] and t[0] != t[2]]
    assert len(repeated) == 6 and len(distinct) == 1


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
    return univariant(binary_phase(a1, a2, 30000.0),
                      binary_phase(b1, b2, 22000.0),
                      binary_phase(b1, b2, 22000.0))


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
