"""
Tests for :mod:`model.solvers.critical`.

Follows the two-tier strategy used throughout ``tests/test_univariant.py``:
pure-kernel checks of ``critical._critical_curvature``/``error`` against the
closed-form ``Tc = W / (2R)`` available for the regular-solution model
implemented today, then end-to-end checks that :func:`trace_critical` finds
the same line via the generic tracer.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import R

from model.examples import EXAMPLES, REFERENCE_P, example
from model.solvers.critical import critical, trace_critical
from model.thermo import binary_system
from model.thermo.component import endmember
from model.thermo.excess import LinearExcess
from model.thermo.phase import binary_phase, vdw_one_fluid_phase

from tests.conftest import P_GRID, T_GRID, W_REGULAR

# ---------------------------------------------------------------------------
# Pure-kernel tests
# ---------------------------------------------------------------------------

TC_REGULAR = W_REGULAR / (2.0 * R)


@pytest.mark.parametrize("P", P_GRID)
def test_critical_curvature_sign_below_and_above_Tc(phase_regular: binary_phase, P: float) -> None:
    """Below Tc the curve is concave somewhere; above it, convex everywhere."""
    field = critical(phase_regular)
    assert field._critical_curvature(P, TC_REGULAR - 50.0) < 0.0
    assert field._critical_curvature(P, TC_REGULAR + 50.0) > 0.0


@pytest.mark.parametrize("P", P_GRID)
def test_critical_curvature_vanishes_at_Tc(phase_regular: binary_phase, P: float) -> None:
    """At the closed-form Tc, min curvature is zero to solver precision."""
    field = critical(phase_regular)
    assert field._critical_curvature(P, TC_REGULAR) == pytest.approx(0.0, abs=1.0e-4)
    assert field.error(P, TC_REGULAR) == pytest.approx(0.0, abs=1.0e-4)


def test_critical_curvature_Tc_is_pressure_independent(phase_regular: binary_phase) -> None:
    """The bisected Tc should agree across the whole pressure grid.

    Nothing in :class:`critical` hardcodes pressure-independence -- it falls
    out of ``binary_phase.d2G`` having none. This is the property that makes
    the Java reference's flat critical line correct for this model without
    treating it as a special case.
    """
    field = critical(phase_regular)
    for P in P_GRID:
        assert field._critical_curvature(P, TC_REGULAR) == pytest.approx(0.0, abs=1.0e-4)


@pytest.mark.parametrize("P", P_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_ideal_phase_never_critical(phase_ideal: binary_phase, P: float, T: float) -> None:
    """W = 0 has no miscibility gap anywhere, so curvature never dips negative."""
    field = critical(phase_ideal)
    assert field._critical_curvature(P, T) > 0.0


def test_error_symmetric_regardless_of_sign(phase_regular: binary_phase) -> None:
    """error() reports the magnitude, not the signed curvature."""
    field = critical(phase_regular)
    below = field.error(P_GRID[0], TC_REGULAR - 50.0)
    above = field.error(P_GRID[0], TC_REGULAR + 50.0)
    assert below > 0.0
    assert above > 0.0


# ---------------------------------------------------------------------------
# End-to-end tracer tests
# ---------------------------------------------------------------------------

_WINDOW_REGULAR = (1.0e5, TC_REGULAR - 100.0, 1.0e8, TC_REGULAR + 100.0)
_RESOLUTION_REGULAR = (1.0e7, 20.0)


def test_trace_critical_finds_known_Tc(phase_regular: binary_phase) -> None:
    sys = binary_system(phase_regular)
    tracks = trace_critical(sys, _WINDOW_REGULAR, _RESOLUTION_REGULAR)
    assert len(tracks) == 1
    track = tracks[0]
    assert track.phases == (phase_regular,)
    for point in track:
        assert point.T == pytest.approx(TC_REGULAR, rel=1.0e-2)


def test_trace_critical_empty_when_no_gap(phase_ideal: binary_phase) -> None:
    sys = binary_system(phase_ideal)
    tracks = trace_critical(sys, _WINDOW_REGULAR, _RESOLUTION_REGULAR)
    assert tracks == []


def test_trace_critical_empty_when_window_below_Tc(phase_regular: binary_phase) -> None:
    """Gap still open throughout the window: no critical point to find inside it."""
    sys = binary_system(phase_regular)
    window = (1.0e5, TC_REGULAR - 200.0, 1.0e8, TC_REGULAR - 100.0)
    tracks = trace_critical(sys, window, _RESOLUTION_REGULAR)
    assert tracks == []


def test_trace_critical_empty_when_window_above_Tc(phase_regular: binary_phase) -> None:
    """Gap already closed throughout the window: no critical point to find inside it."""
    sys = binary_system(phase_regular)
    window = (1.0e5, TC_REGULAR + 100.0, 1.0e8, TC_REGULAR + 200.0)
    tracks = trace_critical(sys, window, _RESOLUTION_REGULAR)
    assert tracks == []


def test_trace_critical_example_1() -> None:
    """Example 1's single Liquid phase (w=35000) is the applet's own critical-point demo."""
    sys = example(1)
    liquid = sys[0]
    Tc = liquid.excess.W(REFERENCE_P) / (2.0 * R)
    window = (1.0e5, Tc - 100.0, 1.0e8, Tc + 100.0)
    tracks = trace_critical(sys, window, (1.0e7, 20.0))
    assert len(tracks) == 1
    for point in tracks[0]:
        assert point.T == pytest.approx(Tc, rel=1.0e-2)


def test_trace_critical_example_1a_is_not_vertical() -> None:
    """Example 1a tilts Example 1's critical line through a linear ``W(P)``.

    Over the applet's full pressure range the traced line must follow the
    closed form ``Tc(P) = W(P) / (2R)`` everywhere, and so rise by
    ``dW/dP * dP / (2R)``, about 600 K between 1 bar and 20 kbar.
    """
    sys = example("1a")
    excess = sys[0].excess
    P_lo, P_hi = 1.0e5, 2.0e9
    Tc_lo, Tc_hi = excess.W(P_lo) / (2.0 * R), excess.W(P_hi) / (2.0 * R)
    assert Tc_hi - Tc_lo == pytest.approx(excess.dW_dP(P_lo) * (P_hi - P_lo) / (2.0 * R))
    window = (P_lo, Tc_lo - 100.0, P_hi, Tc_hi + 100.0)

    tracks = trace_critical(sys, window, (2.0e7, 20.0))
    assert len(tracks) == 1
    points = tracks[0].points
    Ps = [point.P for point in points]
    assert min(Ps) < P_lo + 0.05 * (P_hi - P_lo) and max(Ps) > P_hi - 0.05 * (P_hi - P_lo)
    for point in points:
        assert point.T == pytest.approx(excess.W(point.P) / (2.0 * R), rel=1.0e-3)


def test_trace_critical_line_curves_with_a_pressure_dependent_excess_model(
        comp_a: endmember, comp_b: endmember) -> None:
    """A nonzero ``dW/dP`` gives the traced critical line real curvature.

    Every other fixture in this module uses a pressure-independent excess
    model (``dW/dP = 0``), where the flat line is a property of the model, not
    of :class:`~model.solvers.critical.critical` -- see
    :meth:`test_critical_curvature_Tc_is_pressure_independent`. This is the
    complementary check: nothing in ``critical`` or the tracer assumes P
    independence either, so a phase whose excess model does depend on
    pressure must trace a genuinely curved line, matching the closed form
    ``Tc(P) = W(P) / (2R)`` at both ends of the traced window. This is the
    physical payoff of ``binary_phase.d2V_dX2`` no longer being hardcoded to
    zero.
    """
    P0 = 1.0e5
    excess = LinearExcess(24000.0, 2.0e-6, P0)
    ph = binary_phase(comp_a, comp_b, excess)
    sys = binary_system(ph)

    P_lo, P_hi = 1.0e5, 1.0e9
    Tc_lo, Tc_hi = excess.W(P_lo) / (2.0 * R), excess.W(P_hi) / (2.0 * R)
    assert Tc_hi > Tc_lo + 50.0, "fixture must make the line move well beyond noise"
    window = (P_lo, Tc_lo - 100.0, P_hi, Tc_hi + 100.0)

    tracks = trace_critical(sys, window, (1.0e7, 20.0))
    assert len(tracks) == 1
    points = tracks[0].points

    Ts = [point.T for point in points]
    assert max(Ts) - min(Ts) > 50.0, "line should not come out flat"
    for point in (points[0], points[-1]):
        assert point.T == pytest.approx(
            excess.W(point.P) / (2.0 * R), rel=1.0e-2)


# ---------------------------------------------------------------------------
# Stability of the traced line
# ---------------------------------------------------------------------------


def test_nearest_critical_point_is_the_midpoint_for_a_regular_solution(
        phase_regular: binary_phase) -> None:
    """``d2G = RT / (X (1 - X)) - 2W`` has its minimum at X = 0.5.

    That composition is where the stability tag draws its tangent, so it is
    checked against the closed form rather than trusted.
    """
    X, value = critical(phase_regular)._nearest_critical(P_GRID[0], TC_REGULAR)
    assert X == pytest.approx(0.5, abs=1.0e-4)
    assert value == pytest.approx(0.0, abs=1.0)


def test_trace_critical_marks_an_uncontested_critical_line_stable(
        phase_regular: binary_phase) -> None:
    """With no other phase, the tangent at the critical composition supports
    the curve: it rises away from that tangent on both sides."""
    tracks = trace_critical(binary_system(phase_regular),
                            _WINDOW_REGULAR, _RESOLUTION_REGULAR)
    assert tracks
    assert all(all(track.stable) for track in tracks)


def test_trace_critical_marks_a_critical_line_metastable_under_a_lower_phase(
        phase_regular: binary_phase, phase_ideal: binary_phase) -> None:
    """A critical point another phase lies below is not part of the diagram.

    The ideal solution over the same endmembers is lower than the regular one
    by ``W X (1 - X)``, which is ``W / 4`` at the critical composition 0.5, so
    it undercuts the tangent there at every point of the line. The critical
    condition itself belongs to one phase and cannot see this; before tracks
    carried stability the line was drawn as though it were stable.
    """
    tracks = trace_critical(binary_system(phase_regular, phase_ideal),
                            _WINDOW_REGULAR, _RESOLUTION_REGULAR)
    assert len(tracks) == 1, "only the regular phase has a critical line"
    assert tracks[0].phases == (phase_regular,)
    assert not any(tracks[0].stable)


# ---------------------------------------------------------------------------
# vdw_one_fluid_phase: a non-unimodal d2G(X), which is what motivated
# critical._nearest_critical's grid-then-refine rewrite. The N2/CH4 endmembers
# (comp_a, comp_b) have very different pure critical temperatures (~126 K,
# ~190 K), so d2G(X) at a generic (P, T) can have a shallow, always-positive
# hump near X=0.5 alongside a separate, deeper, genuinely negative dip
# elsewhere -- a single bounded Brent search over the whole axis is not
# guaranteed to find the deeper one. Before the rewrite, trace_critical found
# 0 tracks for this phase over any window tried; verified empirically as part
# of this fix's diagnosis, not asserted here from memory.
# ---------------------------------------------------------------------------

# A state deep inside the composition miscibility gap this mixture develops
# between its two pure critical points, found and cross-checked by hand while
# diagnosing the tracer failure: for this fixture's k12=0.05 the true minimum
# sits near X=0.586 (d2G ~ -6150 J/mol), off-centre enough from the shallow,
# always-positive hump near X=0.5 that a naive search can lock onto the wrong
# one instead.
_VDW_GAP_P, _VDW_GAP_T = 4.0e6, 150.0

# A (P, T) window whose lower T edge (150 K) cuts through the middle of the
# critical line's own extent (roughly 127-190 K), so the line is seeded from
# that edge. A window that merely contains the line -- which ends at the two
# pure critical points, both inside it -- is seeded from the interior scan
# lines instead; see _VDW_WIDE_WINDOW below.
_VDW_WINDOW = (2.0e6, 150.0, 5.0e6, 200.0)
_VDW_RESOLUTION = (1.0e5, 1.0)

# A window containing the whole critical line, from the pure-N2 to the pure-CH4
# critical point, without any edge crossing it: an edge-only seed scan finds
# nothing here. The line spans about 64 K of the 120 K T range, more than a
# quarter, so an interior isotherm of the 4 x 4 scan grid crosses it.
_VDW_WIDE_WINDOW = (1.0e6, 100.0, 8.0e6, 220.0)
_VDW_WIDE_RESOLUTION = ((8.0e6 - 1.0e6) / 200.0, (220.0 - 100.0) / 200.0)

# The pure-component vdW critical temperatures 8a / 27Rb of the N2 and CH4
# fixtures (tests/conftest.py), where the line ends as X -> 1 and X -> 0.
_TC_N2 = 8.0 * 0.1370 / (27.0 * R * 3.87e-5)
_TC_CH4 = 8.0 * 0.2303 / (27.0 * R * 4.31e-5)


@pytest.fixture
def vdw_phase(comp_a: endmember, comp_b: endmember) -> vdw_one_fluid_phase:
    """One-fluid mixture of the project's literature N2/CH4 fixtures."""
    return vdw_one_fluid_phase(comp_a, comp_b, k12=0.05)


def test_nearest_critical_finds_the_deeper_off_center_dip(
        vdw_phase: vdw_one_fluid_phase) -> None:
    """The global minimum of d2G(X) here is a narrow dip well away from 0.5.

    Regression guard for the grid-then-refine rewrite: a single bounded
    Brent search from a poorly-chosen bracket can converge to the shallow,
    always-positive hump near X=0.5 instead, which never gets close to zero
    and would misreport this state as far from critical.
    """
    X, value = critical(vdw_phase)._nearest_critical(_VDW_GAP_P, _VDW_GAP_T)
    assert 0.55 < X < 0.70
    assert value < -1000.0


# The independent reference for the N2/CH4 critical line: the Helmholtz
# critical conditions L = M = 0, solved by tests/analytic/vdw_critical_line.py
# with no code shared with model/. Stored in descending T, so reversed here for
# interpolation in T, which decreases monotonically along it from pure CH4 to
# pure N2.
_VDW_REFERENCE = json.loads(
    (Path(__file__).parent / "data" / "vdw_critical_line.json").read_text())["points"][::-1]
_VDW_REF_T = np.array([point["T"] for point in _VDW_REFERENCE])
_VDW_REF_P = np.array([point["P"] for point in _VDW_REFERENCE])

# How far a traced critical point may lie from the reference line, in Pa, at
# the same T. The traced line agrees to about 60 Pa; linear interpolation
# between reference points about 0.4 K apart contributes the rest.
_VDW_REF_P_TOL = 200.0

# A state inside Example 11's two-phase region, 4 bar below the critical line,
# where the stable-root Gibbs curve is concave only on a stretch between the
# liquid sheet's spinodal and a kink, narrower than the cells
# critical._nearest_critical excludes around the kink.
_VDW_KINK_P, _VDW_KINK_T = 3.7695e6, 148.195


@pytest.mark.parametrize("pixels", [200, 450, 800])
def test_example_11_critical_line_matches_the_helmholtz_critical_conditions(
        pixels: int) -> None:
    """The traced line is the reference line, and nothing else is traced.

    At each of these resolutions a spurious fragment used to appear inside the
    two-phase region beside the true line (at 800 pixels one ran 1234 points).
    Every traced point must instead lie on the independently computed line,
    whose pressure maximum -- a fold of the line in P -- it must also reach.
    """
    spec = EXAMPLES[11]
    (T_lo, T_hi), (P_lo, P_hi) = spec.T_range, spec.P_range
    window = (P_lo, T_lo, P_hi, T_hi)
    resolution = ((P_hi - P_lo) / pixels, (T_hi - T_lo) / pixels)
    (track,) = trace_critical(spec.build(), window, resolution)
    assert all(track.stable)
    P = np.array([point.P for point in track])
    T = np.array([point.T for point in track])
    assert _VDW_REF_T[0] <= T.min() and T.max() <= _VDW_REF_T[-1]
    assert np.max(np.abs(P - np.interp(T, _VDW_REF_T, _VDW_REF_P))) < _VDW_REF_P_TOL
    assert P.max() == pytest.approx(_VDW_REF_P.max(), abs=_VDW_REF_P_TOL)


def test_nearest_critical_is_far_from_zero_where_the_curve_is_concave_only_by_a_kink(
        ) -> None:
    """No stationary minimum of d2G exists here, so the state is not critical.

    The lowest d2G the scan sees lies against the excluded cells around the
    kink, at a grid point the liquid spinodal is passing through, where d2G is
    near zero but still falling. Reporting that value made this state look
    critical and seeded a spurious track.
    """
    (ph,) = example(11)
    assert ph.corners(_VDW_KINK_P, _VDW_KINK_T)
    _, value = critical(ph)._nearest_critical(_VDW_KINK_P, _VDW_KINK_T)
    assert value < -100.0


def test_trace_critical_finds_a_track_for_vdw_one_fluid_phase(
        vdw_phase: vdw_one_fluid_phase) -> None:
    """``trace_critical`` must find the N2/CH4 critical line, not 0 tracks.

    Before the ``_nearest_critical`` rewrite this returned 0 tracks in 0.2 s
    (seeding never got close enough to zero anywhere in the window to start
    either tracer). The traced line should terminate close to pure CH4's own
    vdW critical temperature (~190.4 K for these parameters, ~190.6 K in the
    literature) as X -> 0.
    """
    tracks = trace_critical(binary_system(vdw_phase), _VDW_WINDOW, _VDW_RESOLUTION)
    assert tracks, "expected at least one critical track"
    Ts = [point.T for track in tracks for point in track]
    assert min(Ts) == pytest.approx(150.0, abs=1.0)
    assert max(Ts) == pytest.approx(190.4, abs=2.0)


@pytest.mark.parametrize("method", ["continuation", "march"])
def test_trace_critical_finds_the_whole_vdw_line_inside_one_window(
        vdw_phase: vdw_one_fluid_phase, method: str) -> None:
    """The N2/CH4 critical line is found in a window no edge of which crosses it.

    The line runs between the two pure critical points, both inside the
    window, so only the interior scan lines can seed it. It must come back as
    one track -- seeded once, followed both ways and joined, not as fragments
    from several seeds -- reaching both pure-component critical temperatures.
    The session that found this traced it through two hand-picked windows
    instead, landing within 0.85 K of Tc(N2) and 0.1 K of Tc(CH4); one window
    must do as well.

    The marching reference gets within 3 K of each end rather than 1 K. Near
    X -> 1 and X -> 0 the error field is so steep that a bounded minimiser over a pixel
    cell no longer lands below ``tol``, and the march stops early. That is a
    limit of the marcher, not of the seeding: edge-only from a window whose
    upper edge crosses the line at 140 K, it stops at 127.6 K too, where
    continuation reaches 126.2 K. A coarser pixel stops it sooner, since the
    minimiser's tolerance scales with the cell.
    """
    end_tol = 1.0 if method == "continuation" else 3.0
    system = binary_system(vdw_phase)
    assert trace_critical(system, _VDW_WIDE_WINDOW, _VDW_WIDE_RESOLUTION,
                          method=method, interior_divisions=1) == []
    (track,) = trace_critical(system, _VDW_WIDE_WINDOW, _VDW_WIDE_RESOLUTION,
                              method=method)
    Ts = sorted([track.point(0).T, track.point(-1).T])
    assert Ts[0] == pytest.approx(_TC_N2, abs=end_tol)
    assert Ts[1] == pytest.approx(_TC_CH4, abs=end_tol)
