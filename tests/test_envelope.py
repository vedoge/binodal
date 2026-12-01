"""
``model.solvers.envelope``: whether a straight line lies on the lower
Gibbs-energy envelope of a system.

Every stability tag on a traced curve rests on this one test, and a test that
is merely *usually* right is worse than none here: a wrong verdict does not
look like a failure, it looks like a curve drawn solid that should be dashed.
So the expected margins below are written down in closed form wherever the
geometry allows it, rather than reproduced from the function under test.

The regular-solution fixtures make that easy. A symmetric phase's self-tangent
is the horizontal line through its two minima, so raising that line by a known
amount must be undercut by exactly that amount, and a line resting on the
concave hump at X = 0.5 must be undercut by exactly the depth of the gap. An
ideal and a regular solution over the same endmembers differ by W X (1 - X),
so the ideal one lies W / 4 below the regular one at the midpoint.

Two cases are about reach rather than geometry. A line compound's tangency
foot can sit near X = 1e-18, far below the 1e-10 clamp used elsewhere, and a
root search stopped short of it would report the minimum at the wrong place.
And past the float64 ceiling at X = 1 the foot cannot be represented at all,
which is exactly where the applet's example 8 has compound C undercutting a
univariant curve: the endpoint has to stand in for it.

All quantities are SI (see CLAUDE.md).
"""

from __future__ import annotations

import pytest

from model.solvers.envelope import (_X_HI, _X_LO, lowest_below, supports,
                                    undercut)
from model.thermo.system import binary_system

from tests.conftest import W_REGULAR

P_TEST = 1.0e5
T_GAP = 400.0      # below Tc = W_REGULAR / 2R ~ 722 K: a miscibility gap
T_OPEN = 900.0     # above Tc: one canyon


def _self_tangent_height(ph, P, T):
    """Height of a symmetric phase's minima, where its self-tangent sits."""
    X_min = ph.minima(P, T)
    assert len(X_min) == 2, "fixture must have an open miscibility gap"
    return float(ph.G(X_min[0], P, T)), X_min


class TestMarginsInClosedForm:
    """Margins that follow from the fixtures' geometry alone."""

    def test_a_phase_supports_its_own_self_tangent(self, phase_symmetric):
        """The line through both minima touches the curve and never crosses it."""
        G_min, X_min = _self_tangent_height(phase_symmetric, P_TEST, T_GAP)
        margin, X = lowest_below(phase_symmetric, 0.0, G_min, P_TEST, T_GAP)
        assert margin == pytest.approx(0.0, abs=1.0e-6)
        assert min(abs(X - X_min[0]), abs(X - X_min[1])) < 1.0e-6

    @pytest.mark.parametrize("delta", [1.0e-3, 1.0, 250.0])
    def test_raising_the_self_tangent_is_undercut_by_exactly_the_rise(
            self, phase_symmetric, delta):
        G_min, _ = _self_tangent_height(phase_symmetric, P_TEST, T_GAP)
        margin, _ = lowest_below(phase_symmetric, 0.0, G_min + delta,
                                 P_TEST, T_GAP)
        assert margin == pytest.approx(-delta, abs=1.0e-6)

    def test_a_line_on_the_concave_hump_is_undercut_by_the_depth_of_the_gap(
            self, phase_symmetric):
        """The concave stretch is where a sampled test would look first.

        A horizontal line through G(0.5) rests on the local maximum between the
        two canyons; the curve reaches below it by the full depth of the gap,
        at the minima, which the canyon brackets must find.
        """
        G_min, _ = _self_tangent_height(phase_symmetric, P_TEST, T_GAP)
        G_hump = float(phase_symmetric.G(0.5, P_TEST, T_GAP))
        margin, _ = lowest_below(phase_symmetric, 0.0, G_hump, P_TEST, T_GAP)
        assert margin == pytest.approx(G_min - G_hump, abs=1.0e-6)
        assert margin < 0.0

    def test_a_lower_phase_is_found_and_named(self, phase_regular, phase_ideal):
        """The ideal solution lies W X (1 - X) below the regular one.

        The regular phase is convex above its critical temperature, so its
        tangent at the midpoint supports it; the ideal phase over the same
        endmembers is W / 4 lower right there, so the deepest undercut is at
        least that deep and belongs to it.
        """
        ph = phase_regular
        slope = float(ph.dG(0.5, P_TEST, T_OPEN))
        intercept = float(ph.G(0.5, P_TEST, T_OPEN)) - 0.5 * slope
        sys_ = binary_system(phase_regular, phase_ideal)

        own, _ = lowest_below(ph, slope, intercept, P_TEST, T_OPEN)
        assert own == pytest.approx(0.0, abs=1.0e-6)

        margin, culprit, _ = undercut(sys_, slope, intercept, P_TEST, T_OPEN)
        assert culprit is phase_ideal
        assert margin <= -W_REGULAR / 4.0 + 1.0e-6


class TestReach:
    """The composition range searched is the tangent solver's own."""

    def test_the_root_search_reaches_far_below_the_usual_clamp(self, phase_regular):
        """A tangency foot at X = 1e-20 is found where it is.

        ``config._EPS_CLAMP`` is 1e-10. A search stopped there would still
        return a margin near zero -- the curve barely moves over that range --
        but at the wrong composition, and the composition is what reports
        which part of a phase undercuts a line.
        """
        X_f = 1.0e-20
        assert X_f > _X_LO
        ph = phase_regular
        slope = float(ph.dG(X_f, P_TEST, T_GAP))
        intercept = float(ph.G(X_f, P_TEST, T_GAP)) - slope * X_f
        margin, X = lowest_below(ph, slope, intercept, P_TEST, T_GAP)
        assert X == pytest.approx(X_f, rel=1.0e-6)
        assert margin == pytest.approx(0.0, abs=1.0e-9)

    def test_a_foot_past_the_float64_ceiling_is_stood_in_for_by_the_endpoint(
            self, phase_ideal):
        """Where no representable composition has dG = slope, X = 1 is used.

        A slope steeper than ``dG`` anywhere below 1 - 2.2e-16 puts the true
        foot beyond what float64 can write down. The difference between G and
        the line there and at X = 1 itself is far below any tolerance, so the
        endpoint carries the verdict -- which is how compound C, sitting at
        X = 1, is seen undercutting example 8's A-B-Liquid curve.
        """
        ph = phase_ideal
        slope = float(ph.dG(_X_HI, P_TEST, T_GAP)) + 1.0e5
        G_1 = float(ph.G(1.0, P_TEST, T_GAP))
        rise = 10.0
        intercept = (G_1 + rise) - slope
        margin, X = lowest_below(ph, slope, intercept, P_TEST, T_GAP)
        assert margin == pytest.approx(-rise, abs=1.0e-6)
        assert X >= _X_HI


class TestSupports:
    """The verdict, and the tolerance it is given."""

    def test_the_tolerance_is_how_deep_a_phase_may_reach(self, phase_symmetric):
        G_min, _ = _self_tangent_height(phase_symmetric, P_TEST, T_GAP)
        sys_ = binary_system(phase_symmetric)
        assert supports(sys_, 0.0, G_min + 0.5, P_TEST, T_GAP, tol=1.0)
        assert not supports(sys_, 0.0, G_min + 2.0, P_TEST, T_GAP, tol=1.0)

    def test_an_empty_system_is_refused(self):
        with pytest.raises(ValueError, match="no phases"):
            undercut(binary_system(), 0.0, 0.0, P_TEST, T_GAP)
