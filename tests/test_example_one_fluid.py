"""
Example 11: the van der Waals one-fluid N2-CH4 mixture.

The first example that is not a port of the Java applet, and the first whose
phase is not a :class:`~model.thermo.phase.binary_phase.binary_phase`. Checks
that it builds the phase it describes, that its window frames the physics it
is meant to show, and that the applet actually uses that window.
"""

from __future__ import annotations

import tkinter as tk

import pytest
from scipy.constants import R
from scipy.optimize import brentq

from tests._app_helpers import drain
from app.app import binodal_app
from model.examples import EXAMPLES, example
from model.solvers import sweep_isobaric_section, sweep_isothermal_section
from model.solvers.coincidence import trace_coincidences
from model.solvers.critical import trace_critical
from model.solvers.parallel import trace_map
from model.solvers.slope_tangent import slope_tangents
from model.thermo.eos.van_der_waals import VanDerWaals
from model.thermo.phase import vdw_one_fluid_phase

_A_N2, _B_N2 = 0.1370, 3.87e-5
_A_CH4, _B_CH4 = 0.2303, 4.31e-5


def _critical_point(a: float, b: float) -> tuple[float, float]:
    """Pure-component van der Waals critical point ``(Tc, Pc)`` in (K, Pa).

    :param a: Attraction parameter, in Pa m^6/mol^2.
    :param b: Excluded volume, in m^3/mol.
    :return: ``(8a / 27Rb, a / 27b^2)``.
    """
    return 8.0 * a / (27.0 * R * b), a / (27.0 * b**2)


_TC_N2, _PC_N2 = _critical_point(_A_N2, _B_N2)
_TC_CH4, _PC_CH4 = _critical_point(_A_CH4, _B_CH4)


def _boiling_T(a: float, b: float, P: float) -> float:
    """Pure-component van der Waals boiling temperature at P, by Maxwell's rule.

    Found independently of any phase or solver: the temperature at which the
    liquid and vapour roots of the pure cubic have equal Gibbs energy,
    ``-int_{V_l}^{V_v} P dV + P (V_v - V_l) = 0``.
    """
    eos = VanDerWaals(a, b)

    def gap(T: float) -> float:
        roots = eos.volume_roots(P, T)
        return -eos.PdVint(T, roots[0], roots[-1]) + P * (roots[-1] - roots[0])

    # Bracket inside the three-root range of the isobar, below Tc.
    Ts = [T for T in range(40, int(_critical_point(a, b)[0]))
          if eos.volume_roots(P, float(T)).size == 3]
    return brentq(gap, float(Ts[0]), float(Ts[-1]))


def test_example_11_is_one_n2_ch4_one_fluid_phase() -> None:
    """X counts N2: the mixture reduces to pure N2 at X = 1, pure CH4 at X = 0."""
    (ph,) = example(11)
    assert isinstance(ph, vdw_one_fluid_phase)
    assert ph.root == "stable"
    P, T = 1.0e6, 250.0
    assert ph.V(1.0, P, T) == pytest.approx(VanDerWaals(_A_N2, _B_N2).V(P, T), rel=1e-12)
    assert ph.V(0.0, P, T) == pytest.approx(VanDerWaals(_A_CH4, _B_CH4).V(P, T), rel=1e-12)


def test_example_11_window_contains_both_pure_critical_points() -> None:
    """The whole critical line must fall inside the window the applet opens on."""
    spec = EXAMPLES[11]
    T_lo, T_hi = spec.T_range
    P_lo, P_hi = spec.P_range
    for Tc, Pc in ((_TC_N2, _PC_N2), (_TC_CH4, _PC_CH4)):
        assert T_lo < Tc < T_hi
        assert P_lo < Pc < P_hi


def test_java_examples_keep_the_applet_window() -> None:
    """Examples 1-10 name no window, so they keep the applet's own."""
    for number in range(1, 11):
        assert EXAMPLES[number].T_range is None
        assert EXAMPLES[number].P_range is None


def test_example_11_critical_line_joins_the_pure_critical_points() -> None:
    """Regression: the traced critical line runs from (Tc, Pc) of N2 to CH4's.

    Traced over Example 11's own window, which contains the whole line with
    no edge crossing it, so it is seeded from the interior scan lines. The
    line is stable along its whole length, and it is the only track.

    Stray fragments inside the two-phase region used to appear beside it, and
    none is a critical point: the Helmholtz critical conditions have no
    solution there (``tests/data/vdw_critical_line.json``). Each was the
    marching fallback following a zero of the error field at a point where
    d2G is not stationary: first a line along a kink, where d2G jumps (43
    points from 148 to 177 K, before corners were excluded in
    critical._nearest_critical); then a fragment near 183-186 K and 44 bar, at a
    kink :meth:`vdw_one_fluid_phase._kinks` missed because its three-root
    interval was narrower than its composition grid; then fragments near
    146-155 K, at a grid point beside the excluded corner cells that the
    spinodal swept across.
    """
    spec = EXAMPLES[11]
    (T_lo, T_hi), (P_lo, P_hi) = spec.T_range, spec.P_range
    window = (P_lo, T_lo, P_hi, T_hi)
    resolution = ((P_hi - P_lo) / 200.0, (T_hi - T_lo) / 200.0)
    (track,) = trace_critical(spec.build(), window, resolution)
    assert all(track.stable)
    ends = sorted([track.point(0), track.point(-1)], key=lambda p: p.T)
    assert ends[0].T == pytest.approx(_TC_N2, abs=1.0)
    assert ends[1].T == pytest.approx(_TC_CH4, abs=1.0)
    assert ends[0].P == pytest.approx(_PC_N2, rel=0.02)
    assert ends[1].P == pytest.approx(_PC_CH4, rel=0.02)


def _window() -> tuple[tuple[float, float, float, float], tuple[float, float]]:
    """Example 11's own P-T window, and the applet's 400-pixel resolution."""
    (T_lo, T_hi), (P_lo, P_hi) = EXAMPLES[11].T_range, EXAMPLES[11].P_range
    return (P_lo, T_lo, P_hi, T_hi), ((P_hi - P_lo) / 400.0, (T_hi - T_lo) / 400.0)


def test_only_a_stable_root_phase_has_two_sheets() -> None:
    """The liquid and vapour sheets are what the stable root is the minimum of;
    a phase on one root, or a regular solution, is a single sheet."""
    (ph,) = example(11)
    liquid, vapour = ph.branches()
    assert (liquid.root, vapour.root) == ("liquid", "vapour")
    assert (liquid.name, vapour.name) == ("Fluid (liquid)", "Fluid (vapour)")
    P, T = 2.0e6, 120.0              # three roots for 0.55 < X < 0.925
    for X in (0.6, 0.75, 0.9):
        assert ph.G(X, P, T) == pytest.approx(
            min(liquid.G(X, P, T), vapour.G(X, P, T)), rel=1e-12)
    with pytest.raises(ValueError):
        liquid.G(0.99, P, T)         # vapour-only there: no liquid sheet
    assert vapour.branches() == (vapour,)
    for ph_regular in example(1):
        assert ph_regular.branches() == (ph_regular,)
    with pytest.raises(ValueError, match="sheet of the stable-root phase"):
        liquid.canyons(P, T)


def test_pure_vapour_pressure_curves_are_the_sheet_coincidences() -> None:
    """Regression: a one-phase system still has endmember coincidences.

    Each pure component boils where the liquid and vapour sheets of the one
    Fluid phase cross at its endmember, and that curve ends at its critical
    point, where the two sheets merge. Both lie on the Maxwell boiling curve
    found from the pure cubic alone, and both are stable, since nothing else
    in the system can undercut the Fluid at an endmember.
    """
    window, resolution = _window()
    tracks = trace_coincidences(EXAMPLES[11].build(), window, resolution)
    by_X = {track.phases[-1]: track for track in tracks}
    assert len(tracks) == 2 and set(by_X) == {0.0, 1.0}
    for X, (a, b), (Tc, Pc) in ((0.0, (_A_CH4, _B_CH4), (_TC_CH4, _PC_CH4)),
                                (1.0, (_A_N2, _B_N2), (_TC_N2, _PC_N2))):
        track = by_X[X]
        assert [ph.name for ph in track.phases[:2]] == ["Fluid (liquid)", "Fluid (vapour)"]
        assert all(track.stable)
        hot = max(track.points, key=lambda p: p.T)
        assert hot.T == pytest.approx(Tc, abs=0.05)
        assert hot.P == pytest.approx(Pc, rel=1e-3)
        for point in track.points[::len(track) // 5][:-1]:
            assert point.T == pytest.approx(_boiling_T(a, b, point.P), abs=1e-3)


def test_parallel_map_traces_the_same_sheet_coincidences() -> None:
    """The applet's parallel trace must find the curves the sequential one does."""
    window, resolution = _window()
    system = EXAMPLES[11].build()
    expected = trace_coincidences(system, window, resolution)
    got = trace_map(system, window, resolution, families=("coincidence",),
                    max_workers=2)["coincidence"]
    assert [t.phases[-1] for t in got] == [t.phases[-1] for t in expected]
    for a, b in zip(got, expected):
        assert [(p.P, p.T) for p in a.points] == [(p.P, p.T) for p in b.points]
        assert a.stable == b.stable


def test_stable_root_kink_is_where_liquid_and_vapour_roots_tie() -> None:
    """At 20 bar and 120 K the root curve is Z-shaped: CH4-rich mixtures are
    liquid-only, N2-rich ones vapour-only, and three roots coexist between.
    The stable phase has exactly one kink there, splitting the axis into two
    canyons that meet at it, and at the kink the two roots' Gibbs energies
    agree -- the defining property of a kink."""
    (ph,) = example(11)
    P, T = 2.0e6, 120.0
    (kink,) = ph._kinks(P, T)
    assert ph.canyons(P, T) == [(0.0, kink), (kink, 1.0)]
    G_liq = ph.F(T, ph.V(kink, P, T, branch="liquid"), kink) + P * ph.V(kink, P, T, branch="liquid")
    G_vap = ph.F(T, ph.V(kink, P, T, branch="vapour"), kink) + P * ph.V(kink, P, T, branch="vapour")
    assert G_liq == pytest.approx(G_vap, abs=1e-6)


@pytest.mark.parametrize("P,T", [(2.0e6, 120.0), (3.0e6, 126.0), (4.2e6, 150.0),
                                 (4.2e6, 186.0)])
def test_vle_tie_line_straddles_the_gap_between_canyons(P: float, T: float) -> None:
    """Regression: every vapour-liquid tie line has one foot in each canyon,
    including near a pure boiling point (126 K) and near the critical line
    (150 K, 186 K), where it is only a few thousandths wide."""
    (ph,) = example(11)
    (lo, mid_lo), (mid_hi, hi) = ph.canyons(P, T)
    (tangent,) = slope_tangents(ph, ph, P, T)
    x1, x2 = sorted((tangent.x1, tangent.x2))
    assert lo < x1 <= mid_lo and mid_hi <= x2 < hi
    assert ph.dG(x1, P, T) == pytest.approx(ph.dG(x2, P, T), rel=1e-6)


@pytest.mark.parametrize("P", [5.0e5, 1.0e6, 3.0e6])
def test_vle_loop_closes_at_the_pure_boiling_points(P: float) -> None:
    """The T-X section's two-phase loop ends, at X = 0 and X = 1, at the
    Maxwell boiling temperatures of pure CH4 and pure N2 -- computed from
    the pure equation of state, independently of the mixture phase and the
    tangent solvers. Every step of the sweep must also solve."""
    spec = EXAMPLES[11]
    sec = sweep_isobaric_section(spec.build(), P, spec.T_range, 121)
    assert sec.skipped == ()
    points = [(X, T) for b in sec.boundaries() for X, T in zip(b.X, b.value)]
    T_near_CH4 = [T for X, T in points if X < 1e-3]
    T_near_N2 = [T for X, T in points if X > 1 - 1e-3]
    assert T_near_CH4 and T_near_N2
    assert min(T_near_CH4, key=lambda T: abs(T - _boiling_T(_A_CH4, _B_CH4, P))) == \
        pytest.approx(_boiling_T(_A_CH4, _B_CH4, P), abs=0.5)
    assert min(T_near_N2, key=lambda T: abs(T - _boiling_T(_A_N2, _B_N2, P))) == \
        pytest.approx(_boiling_T(_A_N2, _B_N2, P), abs=0.5)


def test_isothermal_section_solves_every_step() -> None:
    spec = EXAMPLES[11]
    sec = sweep_isothermal_section(spec.build(), 150.0, spec.P_range, 121)
    assert sec.skipped == ()
    assert len(sec.boundaries()) == 2


def test_applet_opens_example_11_on_its_own_window() -> None:
    """The applet's axes, default state point and clicks follow Example 11."""
    root = tk.Tk()
    root.withdraw()
    try:
        app = binodal_app(root)
        assert 11 in app._controls._example_numbers
        app._on_example(11)
        state = app._state
        assert (state.T_axis.lo, state.T_axis.hi) == EXAMPLES[11].T_range
        assert (state.P_axis.lo, state.P_axis.hi) == EXAMPLES[11].P_range
        assert (state.P, state.T) == EXAMPLES[11].state

        # A click far outside the window is clamped to it, not to the
        # applet's 298-4000 K default.
        app._on_tp_click(1000.0, 1.0e9)
        assert state.T == state.T_axis.hi and state.P == state.P_axis.hi

        drain(app, timeout=180.0)
        for key, panel in app._panels.items():
            assert panel._drawing is not None, f"{key} panel never received a drawing"
    finally:
        app._worker.shutdown()
        root.destroy()
