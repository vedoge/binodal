"""
The slope-parametrised common-tangent solver, :mod:`model.solvers.slope_tangent`.

Three kinds of check:

* an analytic answer -- the symmetric regular solution, whose tie line is
  ``ln(X / (1 - X)) = W (2X - 1) / RT`` with feet ``X`` and ``1 - X``;
* the limiting case with no tangent at all, a convex phase;
* regression against the seeded ``fsolve`` solve this solver replaced, at
  states that each exercise one feature: a solution tangent to both flanks
  of a line compound (a double root of ``F``), feet beyond or at the edge of
  float64 reach (pinned tangents), and canyons meeting at a corner of a
  one-fluid phase. The expected sequences were recorded from the slope solver
  after it was checked against the seeded solve at these states, agreeing to
  1e-9; the seeded solve has since been removed.

All quantities are SI (see CLAUDE.md).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import R
from scipy.optimize import brentq

from model.examples import example
from model.solvers.common_tangent import NO_COMMON_TANGENT, _X_HI, common_tangent
from model.solvers.slope_tangent import _safe_newton, slope_tangents
from model.solvers.solver import build_tangents, convex_hull
from model.thermo.phase import binary_phase

from tests.conftest import W_REGULAR, constant_excess

P_TEST = 1.0e5
T_TEST = 400.0


def test_symmetric_gap_matches_the_analytic_tie_line(phase_symmetric):
    """The feet of a symmetric regular solution's gap, against the closed form."""
    X = brentq(lambda X: np.log(X / (1 - X)) - W_REGULAR * (2 * X - 1) / (R * T_TEST),
               1e-12, 0.5 - 1e-9, xtol=1e-15)
    tangents = slope_tangents(phase_symmetric, phase_symmetric, P_TEST, T_TEST)
    assert len(tangents) == 1
    assert tangents[0].x1 == pytest.approx(X, abs=1e-12)
    assert tangents[0].x2 == pytest.approx(1 - X, abs=1e-12)


def test_a_convex_phase_has_no_self_tangent(comp_a):
    """One canyon, so no pair of distinct canyons to search: no tie line."""
    ph = binary_phase(comp_a, comp_a, constant_excess(0.0))
    assert len(slope_tangents(ph, ph, P_TEST, T_TEST)) == 0


def test_tangents_are_ordered_and_valid(phase_regular, phase_ideal):
    """Every tangent returned passes the same test a seeded solve must."""
    for t in slope_tangents(phase_regular, phase_ideal, P_TEST, T_TEST):
        assert t.valid and t.x1 < t.x2
        assert t.is_common_tangent()


def _signature(sys, tangents, P, T):
    seq = convex_hull(sys, tangents, P, T)
    names = [(s.stable.ph1.name, s.stable.ph2.name) if isinstance(s.stable, common_tangent)
             else s.stable.name for s in seq]
    return names, np.array([float(s.X) for s in seq])


@pytest.mark.parametrize("number, P, T, names, X", [
    # Liquid tangent to both flanks of B: a double root of F.
    (7, 1.0e5, 1200.0,
     ["A", ("A", "Liquid"), "Liquid", ("Liquid", "B"), "B", ("B", "Liquid"), "Liquid"],
     [0.0, 0.0105724696, 0.2138454796, 0.3972390981, 0.4981072287, 0.4996102762,
      0.600486131]),
    # Pinned tangents to line compound C.
    (8, 1.0e5, 1200.0,
     ["A", ("A", "Liquid"), "Liquid", ("Liquid", "C"), "C"],
     [0.0, 0.0, 0.5798078518, 0.8680476872, 1.0]),
    # Pinned feet, and Quartz's foot at 1 - X ~ 3e-13 among the metastable ones.
    (10, 1.0e5, 1200.0,
     ["Periclase", ("Periclase", "Forsterite"), "Forsterite", ("Forsterite", "Enstatite"),
      "Enstatite", ("Enstatite", "Liquid"), "Liquid", ("Liquid", "Quartz"), "Quartz"],
     [0.0, 0.0, 0.3330658532, 0.3331187249, 0.4997752734, 0.4997756636, 0.8117772968,
      0.8551787904, 1.0]),
    # Vapour-liquid canyons meeting at a corner of a one-fluid phase.
    (11, 1.0e6, 112.3076923076923,
     ["Fluid", ("Fluid", "Fluid"), "Fluid"], [0.0, 0.3137015684, 0.6861128208]),
    (11, 1.0e5, 80.0,
     ["Fluid", ("Fluid", "Fluid"), "Fluid"], [0.0, 0.0986065399, 0.667389731]),
])
def test_matches_the_seeded_solve(number, P, T, names, X):
    """Same stable assemblage and boundaries as the seeded solve gave."""
    sys = example(number)
    k_new, X_new = _signature(sys, build_tangents(sys, P, T), P, T)
    assert k_new == names
    np.testing.assert_allclose(X_new, X, atol=1e-9)


def test_feet_beyond_reach_come_back_pinned():
    """
    Example 10's Periclase-Cristobalite tangent meets Cristobalite past the last
    representable composition; it is reported pinned at the upper end.
    """
    sys = {ph.name: ph for ph in example(10)}
    tangents = slope_tangents(sys["Periclase"], sys["Cristobalite"], 1.0e5, 1200.0)
    pinned = [t for t in tangents if t.pinned]
    assert pinned and all(t.pinned == "hi" and t.x2 == _X_HI for t in pinned)
    assert all(t.is_common_tangent() for t in pinned)


def test_the_constructor_rejects_feet_that_are_not_a_tangent(phase_regular, phase_ideal):
    """Feet taken as given are still judged, and wrong ones report no geometry."""
    t = common_tangent(phase_regular, phase_ideal, 0.2, 0.7, P_TEST, T_TEST)
    assert not t.valid
    assert t.x1 == NO_COMMON_TANGENT and t.x2 == NO_COMMON_TANGENT


class TestSafeNewton:
    """The bracketed Newton search every solve here relies on."""

    def test_converges_on_a_stiff_function(self):
        """A step function in all but name: Newton alone overshoots, the bracket holds."""
        f = lambda x: (np.tanh(50 * (x - 0.3)), 50 / np.cosh(50 * (x - 0.3)) ** 2)
        root = _safe_newton(f, -5.0, 5.0, f(-5.0)[0], f(5.0)[0], 4.0)
        assert root == pytest.approx(0.3, abs=1e-12)

    def test_survives_an_infinite_derivative(self):
        """Overflowing curvature falls back to bisection rather than stalling."""
        f = lambda x: (x - 1.0, np.inf)
        assert _safe_newton(f, 0.0, 3.0, -1.0, 2.0, 2.5) == pytest.approx(1.0, abs=1e-12)

    def test_refuses_an_unbracketed_interval(self):
        with pytest.raises(ValueError):
            _safe_newton(lambda x: (x * x + 1, 2 * x), -1.0, 1.0, 2.0, 2.0, 0.0)
