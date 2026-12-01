"""
Tests for :mod:`model.solvers.coincidence`.

Two tiers, following ``tests/test_univariant.py``. The pure-kernel tier
leans on a fully closed-form negative control: two phases sharing both
components and differing only in ``mixing_parameter`` have
``G1(X) - G2(X) == (W1 - W2) * X * (1 - X)`` exactly (the endmember terms and
the ideal-mixing term cancel identically), which has roots only at the
composition endpoints and never an interior double root -- so no coincidence
curve should exist between them anywhere. A true interior tangency is not
available in closed form for this G(X) (it solves a transcendental equation
mixing logs and the interaction parameter), so the positive case is checked
the way ``test_univariant.py``'s own "asymmetric system" section checks its
answer: independently, by directly counting how many times the two Gibbs
curves cross on either side of what the tracer reports, rather than trusting
:class:`~model.solvers.coincidence.coincidence`'s own internals.
"""

from __future__ import annotations

import numpy as np
import pytest

from model.examples import example
from model.solvers.coincidence import (TANGENCY_TOL, coincidence, degenerate_coincidence,
                                       trace_coincidences, _is_degenerate, _is_realized)
from model.solvers.slope_tangent import slope_tangents
from model.solvers.solver import build_tangents
from model.thermo import binary_system
from model.thermo.phase import binary_phase

from tests.conftest import P_GRID, T_GRID

SLIVER_MAX_SPAN = 1.0e-2
"""Widest composition span still counted as a sliver, for tangent selection.

Used only to separate the razor-thin Liquid-Olivine tangents that sit on a
coincidence -- a few times 1e-5 wide -- from the wide tie lines crossing most
of the axis, which are some 1e-1. Two orders of magnitude of clear air either
side, so this sorts by kind rather than by a tuned margin.
"""

# ---------------------------------------------------------------------------
# Pure-kernel tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("P", P_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_h_matches_closed_form_for_shared_components(
        phase_regular: binary_phase, phase_ideal: binary_phase, P: float, T: float) -> None:
    """G1 - G2 == (W1 - W2) * X * (1 - X) when only mixing_parameter differs.

    Regression check on the derivation the rest of this module's tests lean
    on: if this ever stops holding (e.g. the mixing model gains a term that
    does not cancel between two phases sharing both endmembers), the
    negative-control tests below would silently stop meaning what they claim.
    """
    dW = phase_regular.excess.W(P) - phase_ideal.excess.W(P)
    for X in (0.1, 0.3, 0.5, 0.7, 0.9):
        h = phase_regular.G(X, P, T) - phase_ideal.G(X, P, T)
        assert h == pytest.approx(dW * X * (1.0 - X), rel=1.0e-9)


@pytest.mark.parametrize("P", P_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_no_interior_coincidence_when_only_W_differs(
        phase_regular: binary_phase, phase_ideal: binary_phase, P: float, T: float) -> None:
    """(W1 - W2) * X * (1 - X) has no interior root, so error stays positive."""
    field = coincidence(phase_regular, phase_ideal)
    assert field.error(P, T) > 0.0


def test_trace_coincidences_empty_when_only_W_differs(
        phase_regular: binary_phase, phase_ideal: binary_phase) -> None:
    """No curve of any of the three families: the interior field has no root
    (see test_no_interior_coincidence_when_only_W_differs) and both endmember
    fields are degenerate rather than curve-shaped (see
    test_trace_coincidences_degenerate_guard_prevents_spurious_tracks)."""
    sys = binary_system(phase_regular, phase_ideal)
    window = (1.0e5, 250.0, 1.0e8, 1200.0)
    tracks = trace_coincidences(sys, window, (1.0e7, 50.0))
    assert tracks == []


def test_error_zero_for_a_phase_against_itself(phase_regular: binary_phase) -> None:
    """h and h' are identically zero when comparing a phase to itself."""
    field = coincidence(phase_regular, phase_regular)
    for P in P_GRID:
        for T in T_GRID:
            assert field.error(P, T) == pytest.approx(0.0, abs=1.0e-6)


def test_error_symmetric_under_phase_order(phase_regular: binary_phase, phase_ideal: binary_phase) -> None:
    forward = coincidence(phase_regular, phase_ideal)
    backward = coincidence(phase_ideal, phase_regular)
    for P in P_GRID:
        for T in T_GRID:
            assert forward.error(P, T) == pytest.approx(backward.error(P, T), rel=1.0e-9)


# ---------------------------------------------------------------------------
# degenerate_coincidence: the endmember (X = 0 / X = 1) coincidence fields.
#
# G(X=0) and G(X=1) reduce to a pure endmember chemical potential with no
# entropy-of-mixing or interaction-parameter contribution at all (see
# binary_phase.G), so for two phases sharing the relevant component exactly
# -- phase_regular/phase_ideal share both -- the field is identically zero
# everywhere rather than zero on a curve: a genuine closed-form degenerate
# case, not just a negative control. phase_solid uses entirely different
# endmembers, so it is the pair used to exercise a proper, non-degenerate
# field.
# ---------------------------------------------------------------------------


def test_degenerate_coincidence_rejects_bad_X(phase_regular: binary_phase, phase_ideal: binary_phase) -> None:
    with pytest.raises(ValueError):
        degenerate_coincidence(phase_regular, phase_ideal, 0.5)


@pytest.mark.parametrize("X", (0.0, 1.0))
@pytest.mark.parametrize("P", P_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_degenerate_coincidence_zero_when_endmember_is_shared(
        phase_regular: binary_phase, phase_ideal: binary_phase, X: float, P: float, T: float) -> None:
    """Shared component1/component2 makes G(0) and G(1) agree exactly."""
    field = degenerate_coincidence(phase_regular, phase_ideal, X)
    assert field.error(P, T) == pytest.approx(0.0, abs=1.0e-9)


@pytest.mark.parametrize("X", (0.0, 1.0))
def test_degenerate_coincidence_nonzero_for_different_endmembers(
        phase_solid: binary_phase, phase_regular: binary_phase, X: float) -> None:
    """A genuinely different phase pair does not coincide at every (P, T)."""
    field = degenerate_coincidence(phase_solid, phase_regular, X)
    assert field.error(P_GRID[0], T_GRID[0]) > TANGENCY_TOL


def test_degenerate_coincidence_locate_reports_its_fixed_X(phase_solid: binary_phase,
                                                           phase_regular: binary_phase) -> None:
    field = degenerate_coincidence(phase_solid, phase_regular, 1.0)
    X, residual = field._locate(P_GRID[0], T_GRID[0])
    assert X == 1.0
    assert residual == field.error(P_GRID[0], T_GRID[0])


def test_track_tag_distinguishes_interior_from_degenerate(
        phase_regular: binary_phase, phase_ideal: binary_phase) -> None:
    assert coincidence(phase_regular, phase_ideal).track_tag() == (phase_regular, phase_ideal)
    assert (degenerate_coincidence(phase_regular, phase_ideal, 0.0).track_tag()
            == (phase_regular, phase_ideal, 0.0))


# ---------------------------------------------------------------------------
# _is_degenerate: the guard that keeps an all-zero field away from CurveTracer.
# ---------------------------------------------------------------------------

_GUARD_WINDOW = (1.0e5, 250.0, 1.0e8, 1200.0)


def test_is_degenerate_true_when_endmember_is_shared(
        phase_regular: binary_phase, phase_ideal: binary_phase) -> None:
    field = degenerate_coincidence(phase_regular, phase_ideal, 0.0)
    assert _is_degenerate(field, _GUARD_WINDOW, TANGENCY_TOL) is True


def test_is_degenerate_false_for_a_genuine_field(phase_solid: binary_phase, phase_regular: binary_phase) -> None:
    field = degenerate_coincidence(phase_solid, phase_regular, 0.0)
    assert _is_degenerate(field, _GUARD_WINDOW, TANGENCY_TOL) is False


def test_trace_coincidences_degenerate_guard_prevents_spurious_tracks(
        phase_regular: binary_phase, phase_ideal: binary_phase) -> None:
    """The all-zero endmember fields must not reach CurveTracer at all.

    Without the guard, CurveTracer -- documented to expect an error field
    that is zero on a curve and positive elsewhere -- produces a handful of
    meaningless tracks when handed a field that is zero over the whole
    window (confirmed directly against CurveTracer while designing this
    fix). trace_coincidences must come back empty here, not just "small".
    """
    sys = binary_system(phase_regular, phase_ideal)
    tracks = trace_coincidences(sys, _GUARD_WINDOW, (1.0e7, 50.0))
    assert tracks == []


# ---------------------------------------------------------------------------
# End-to-end tracer test, against Example 5
# ---------------------------------------------------------------------------


def _crossing_count(ph1: binary_phase, ph2: binary_phase, P: float, T: float,
                     n: int = 2001) -> int:
    """Independently count sign changes of G1 - G2 over a fine composition grid.

    This does not go through :mod:`model.solvers.coincidence` at all -- it is
    the ground truth the traced curve is supposed to be a boundary of.
    """
    X = np.linspace(1.0e-6, 1.0 - 1.0e-6, n)
    h = np.array([ph1.G(x, P, T) - ph2.G(x, P, T) for x in X])
    signs = np.sign(h)
    signs = signs[signs != 0]
    return int(np.sum(signs[:-1] != signs[1:]))


def test_trace_coincidences_example_5_finds_a_genuine_boundary() -> None:
    """Example 5 (Liquid w=0, Olivine w=30000) is the applet's coincidence demo.

    Its description calls out "a coincidence and a miscibility gap"; this
    checks that at least one traced point really does sit on a boundary where
    the independently-counted crossing count of the two phases' G(X) curves
    changes between the two sides of it.
    """
    sys = example(5)
    liquid, olivine = sys[0], sys[1]
    window = (1.0e5, 500.0, 1.0e8, 2500.0)
    resolution = (1.0e7, 50.0)
    tracks = trace_coincidences(sys, window, resolution)
    assert len(tracks) > 0

    dT = resolution[1]
    found_genuine_boundary = False
    for track in tracks:
        for point in track:
            below = _crossing_count(liquid, olivine, point.P, point.T - dT)
            above = _crossing_count(liquid, olivine, point.P, point.T + dT)
            if below != above:
                found_genuine_boundary = True
                break
        if found_genuine_boundary:
            break
    assert found_genuine_boundary


# ---------------------------------------------------------------------------
# _is_realized: the stability-tagging kernel.
#
# Asks whether the pair's shared tangent at X supports every phase in the
# system, exactly and with no tangent construction, rather than walking a
# pre-built stable_sequence: a convex-hull reconstruction can miss an
# arbitrarily narrow single-phase window when the tangent solver seeded near it
# fails to converge, which is exactly what happens on Example 5's
# Liquid/Olivine coincidence where it rides the edge of Olivine's own
# self-tangent (the two tests below pin that case, cross-checked against the
# Java reference).
# ---------------------------------------------------------------------------

_P_TEST = 1.0e5
_T_TEST = 500.0  # below phase_regular's Tc (~722 K), so it has a real gap


def test_is_realized_true_with_no_competitor(phase_ideal: binary_phase) -> None:
    """Nothing to undercut a phase against itself with no other candidates."""
    sys = binary_system(phase_ideal)
    assert _is_realized(sys, phase_ideal, phase_ideal, 0.5, _P_TEST, _T_TEST) is True


def test_is_realized_false_when_another_phase_is_lower(
        phase_regular: binary_phase, phase_ideal: binary_phase) -> None:
    """A third phase's raw curve undercutting ph1/ph2 rules it out.

    G_regular - G_ideal == W_REGULAR * X * (1 - X) > 0 in (0, 1) (see
    test_h_matches_closed_form_for_shared_components), so phase_ideal is
    strictly lower than phase_regular everywhere interior -- a plain
    raw-curve competitor, no tangent involved.
    """
    sys = binary_system(phase_regular, phase_ideal)
    assert _is_realized(sys, phase_regular, phase_regular, 0.5, _P_TEST, _T_TEST) is False


@pytest.mark.parametrize("X0", [0.0, 1.0])
def test_is_realized_at_an_endmember_compares_the_endmember_values(
        phase_regular: binary_phase, phase_ideal: binary_phase, X0: float) -> None:
    """At X = 0 or 1 the envelope is the lowest phase there; slopes are infinite.

    The two phases share both endmembers, so they tie at each end and neither
    undercuts the other there.
    """
    sys = binary_system(phase_regular, phase_ideal)
    assert _is_realized(sys, phase_regular, phase_ideal, X0, _P_TEST, _T_TEST) is True


def test_is_realized_false_inside_the_phase_own_gap(
        phase_regular: binary_phase) -> None:
    """A composition inside a phase's own miscibility gap is not realized.

    This is the general form of the bug the envelope check was written to
    fix: a self-tangent's chord lies strictly below its own phase's raw
    curve between its two contact points (that is what makes it a
    miscibility gap), so a coincidence that lands there must not be counted
    realized even though no *other* phase in the system is involved.
    """
    tangent = slope_tangents(phase_regular, phase_regular, _P_TEST, _T_TEST)[0]
    assert tangent.valid
    X_inside = 0.5 * (tangent.x1 + tangent.x2)
    sys = binary_system(phase_regular)
    assert _is_realized(sys, phase_regular, phase_regular,
                        X_inside, _P_TEST, _T_TEST) is False


def test_is_realized_true_outside_the_gap(phase_regular: binary_phase) -> None:
    """Outside the gap's span the phase is its own envelope."""
    tangent = slope_tangents(phase_regular, phase_regular, _P_TEST, _T_TEST)[0]
    X_outside = 0.5 * tangent.x1  # inside (0, x1): phase_regular's own field
    sys = binary_system(phase_regular)
    assert _is_realized(sys, phase_regular, phase_regular,
                        X_outside, _P_TEST, _T_TEST) is True


def test_trace_coincidences_example_5_rejects_a_narrow_tangent_the_wide_one_beats() -> None:
    """Pins the point the envelope-check fix was written for -- and corrects
    an assumption that motivated it.

    At P = 7601 bar, T ~ 1573.525 K, the Java BinaryApplet reference dumps
    the Liquid-Olivine coincidence as *stable*: its own local search there
    finds a razor-thin (~2e-4 wide) window where a Liquid-Olivine tangent
    reports Liquid as lower than raw Olivine, sandwiched between two lobes
    of Olivine's own self-tangent, and its stability check credits that
    window to Liquid.

    Direct computation shows that window is not actually the system's true
    minimum: Olivine's own self-tangent line, spanning 0.206588-0.793412,
    sits strictly below every one of the narrow Liquid-Olivine slivers near
    X = 0.680 by roughly 74 J/mol across each sliver's *entire* span, not
    merely at this one point. A genuine two-phase Olivine-Olivine tie line
    always beats a single-phase field at any interior composition it spans,
    so the Liquid window is not physically realized, whatever a
    locally-steeper tangent slope might suggest to a greedy hull walk that
    never revisits an earlier, shallower candidate once its composition falls
    behind. That makes the self-tangent -- not any sliver -- the correct
    answer here, and this is a case where this check should *not* reproduce
    the Java dump, even though that is the case it was originally written to
    match.

    Both ends are selected by *what they are* rather than by where a foot
    happens to fall. An earlier version took the first valid tangent with
    ``x1 < 0.5`` as the self-tangent, which silently stopped being one once
    the seeding in the since-removed seeded solve began finding a second
    *wide* Olivine-Liquid tangent at (0.213858, 0.697723). That tangent is
    not a counterexample to anything here -- it runs so nearly parallel to
    the self-tangent that the two agree to about 0.5 J/mol, well inside
    :data:`TANGENCY_TOL` -- but the assertions were passing against it rather
    than against the line the test is named for.
    """
    sys = example(5)
    liquid, olivine = sys[0], sys[1]
    P, T = 7601.0 * 1.0e5, 1573.525284646363
    field = coincidence(liquid, olivine)
    X, residual = field._locate(P, T)
    assert residual < 1.0  # confirms (P, T, X) is genuinely on the coincidence

    tangents = build_tangents(sys, P, T)
    wide = next(t for t in tangents
                if t.valid and t.ph1 == olivine and t.ph2 == olivine)
    # The slivers are the Liquid-Olivine tangents the coincidence check is
    # about: two orders of magnitude narrower than either wide tangent here,
    # so the threshold separates them by kind rather than by a tuned margin.
    slivers = [t for t in tangents
               if t.valid and float(t.x2 - t.x1) < SLIVER_MAX_SPAN]
    assert slivers, "there must be a sliver for this to be a test"
    # The self-tangent beats each sliver everywhere that sliver claims to be
    # valid, not merely at X -- confirming this is a real disagreement rather
    # than one of boundary precision.
    for sliver in slivers:
        for x in np.linspace(sliver.x1, sliver.x2, 5):
            assert wide.value_at(x) < sliver.value_at(x) - TANGENCY_TOL

    assert _is_realized(sys, liquid, olivine, X, P, T) is False


def test_trace_coincidences_example_5_accepts_the_sliver_near_the_critical_end_point() -> None:
    """Near the critical end point the sliver genuinely is the minimum.

    At P = 9800 bar, T ~ 1730 K -- close to where Olivine's own gap and the
    Liquid-Olivine tangency converge -- Olivine's self-tangent line and the
    coincidence composition agree to within :data:`TANGENCY_TOL`, so nothing
    undercuts the coincidence there and it is genuinely realized. Java's dump
    agrees at this point.
    """
    sys = example(5)
    liquid, olivine = sys[0], sys[1]
    P, T = 9800.0 * 1.0e5, 1730.337
    field = coincidence(liquid, olivine)
    X, residual = field._locate(P, T)
    assert residual < 1.0

    assert _is_realized(sys, liquid, olivine, X, P, T) is True


def test_example_5_coincidence_turns_metastable_at_the_invariant_point() -> None:
    """The stable stretch of the Liquid-Olivine coincidence ends on the univariant.

    Just below the Liquid-Olivine-Olivine invariant point, Olivine at X ~ 0.3
    dips tens of J/mol below the coincidence's tangent, yet the envelope at the
    coincidence composition itself lies under the curves by less than
    :data:`TANGENCY_TOL`: the new tie line pivots in about a point near X, so the
    drop there is second order. The point is metastable, and must be tagged so,
    not only once the drop at X exceeds the tolerance a few pixels later.
    """
    sys = example(5)
    liquid, olivine = sys[0], sys[1]
    field = coincidence(liquid, olivine)
    window = (1.0e5, 298.15, 2.0e9, 4000.0)
    for px, pt, stable in ((193.14, 153.70, False), (196.14, 154.81, True)):
        P = window[0] + px * (window[2] - window[0]) / 400.0
        T = window[1] + pt * (window[3] - window[1]) / 400.0
        X, residual = field._locate(P, T)
        assert residual < 1.0
        assert _is_realized(sys, liquid, olivine, X, P, T) is stable


def test_trace_coincidences_example_5_tagging_runs_without_error() -> None:
    """Stability tagging completes over Example 5's whole traced curve."""
    sys = example(5)
    window = (1.0e5, 200.0, 1.0e8, 3000.0)
    resolution = (1.0e7, 100.0)
    tracks = trace_coincidences(sys, window, resolution)
    assert len(tracks) > 0


# ---------------------------------------------------------------------------
# End-to-end tracer test, against Example 3 -- the applet's own degenerate-
# coincidence demo ("two degenerate coincidences plus the binary
# coincidence", model/examples.py:201). Oracle T values below were solved
# independently of this module, via scipy.optimize.brentq on
# G_liquid(X,P,T) = G_olivine(X,P,T) at the fixed X, and cross-checked
# against the Java BinaryApplet reference's own dumped output (matching to
# 4+ significant figures) in a separate, read-only validation exercise.
# ---------------------------------------------------------------------------

_EXAMPLE_3_WINDOW = (1.0e5, 298.15, 2.0e9, 4000.0)
# Coarser than the module's other examples deliberately: every marched point
# re-solves the whole system's tangents for stability tagging, and this
# window spans the full 1-20000 bar range the Java reference itself used, so
# a fine step here is materially slower for no benefit -- only the values at
# the two P edges are checked below, not the resolution in between.
_EXAMPLE_3_RESOLUTION = (2.0e8, 200.0)


def test_trace_coincidences_example_3_finds_all_three_curve_families() -> None:
    sys = example(3)
    tracks = trace_coincidences(sys, _EXAMPLE_3_WINDOW, _EXAMPLE_3_RESOLUTION)
    assert len(tracks) == 3

    interior = [t for t in tracks if len(t.phases) == 2]
    degenerate = [t for t in tracks if len(t.phases) == 3]
    assert len(interior) == 1
    assert len(degenerate) == 2
    assert {t.phases[2] for t in degenerate} == {0.0, 1.0}


@pytest.mark.parametrize("X, T_at_P_min, T_at_P_max", [
    (0.0, 2393.7664, 3438.0151),
    (1.0, 966.0043, 2433.8579),
])
def test_trace_coincidences_example_3_degenerate_curves_match_independent_roots(
        X: float, T_at_P_min: float, T_at_P_max: float) -> None:
    sys = example(3)
    tracks = trace_coincidences(sys, _EXAMPLE_3_WINDOW, _EXAMPLE_3_RESOLUTION)
    track = next(t for t in tracks if len(t.phases) == 3 and t.phases[2] == X)

    P_min, T_min, P_max, T_max = _EXAMPLE_3_WINDOW
    T_lo = min(pt.T for pt in track if abs(pt.P - P_min) < 1.0)
    T_hi = min(pt.T for pt in track if abs(pt.P - P_max) < 1.0)
    assert T_lo == pytest.approx(T_at_P_min, abs=0.01)
    assert T_hi == pytest.approx(T_at_P_max, abs=0.01)

    all_flags = [flag for track in tracks for flag in track.stable]
    assert all(isinstance(flag, bool) for flag in all_flags)
