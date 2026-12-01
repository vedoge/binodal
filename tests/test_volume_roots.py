"""
Branch-aware volume roots (``eos.volume_roots`` and ``eos.V(..., branch=...)``).

Below the critical temperature a cubic equation of state has three real volume
roots at a given (P, T): liquid, mechanically unstable, and vapour. Before this
module's subject existed, ``eos.V`` always returned the largest one, so a
caller below Tc had no way to reach the liquid branch, and ``phase.F`` -- built
on ``phase.P_at_V``, which inverts ``phase.V`` -- silently tracked the vapour
branch even where the liquid branch was the physically relevant one.

The tests below check three things: that the branch selection reproduces the
project's own frozen "largest root" behaviour by default (a regression guard,
since nothing that already worked should change); that "liquid" and "unstable"
are refused where they do not exist (above Tc); and that "stable" agrees with
an independently computed Maxwell equal-area coexistence pressure, since that
agreement is the actual physics claim behind the "stable" branch.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from model.thermo.eos.birch_murnaghan import BirchMurnaghan3rd
from model.thermo.eos.redlich_kwong import RedlichKwong
from model.thermo.eos.van_der_waals import VanDerWaals
from model.thermo.eos.virial import Virial

# vdw_a / rk_a from conftest.py have Tc ~ 126 K; this (P, T) pair sits inside
# the two-phase loop for both, verified to give three real roots.
T_SUB = 100.0
P_SUB = 1.0e6
T_SUPER = 200.0


def _maxwell_pressure(eos, T: float) -> float:
    """Independent reference implementation of the equal-area construction.

    Deliberately not shared code with :mod:`model.thermo.eos.eos`: this is
    the check that ``branch="stable"`` agrees with the textbook Maxwell
    construction, ported directly from
    ``exploration/wolfram_convexity_surface.py``, so it must not reuse
    ``_select_branch``'s own "stable" logic.
    """
    a, b = float(eos.a), float(eos.b)

    def dPdV(V: float) -> float:
        return -8.314462618 * T / (V - b) ** 2 + 2.0 * a / V ** 3

    Vc = 3.0 * b
    V_s1 = brentq(dPdV, b * (1.0 + 1e-12), Vc)
    V_s2 = brentq(dPdV, Vc, b * 1e9)

    def branch_volumes(P: float) -> tuple[float, float]:
        def residual(V: float) -> float:
            return float(eos.P(T, V)) - P
        return (brentq(residual, b * (1.0 + 1e-12), V_s1),
                brentq(residual, V_s2, b * 1e9))

    P_min, P_max = float(eos.P(T, V_s1)), float(eos.P(T, V_s2))
    span = P_max - P_min
    lo = max(P_min, 1e-4 * P_max) + 1e-6 * span
    hi = P_max - 1e-6 * span

    def area_residual(P: float) -> float:
        V_l, V_v = branch_volumes(P)
        return float(eos.PdVint(T, V_l, V_v)) - P * (V_v - V_l)

    return brentq(area_residual, lo, hi, xtol=1e-12, rtol=8.9e-16)


class TestVolumeRootsCubic:
    """``volume_roots`` on the two cubic equations of state."""

    def test_three_roots_below_tc(self, vdw_a):
        roots = vdw_a.volume_roots(P_SUB, T_SUB)
        assert roots.shape == (3,)
        assert np.all(np.diff(roots) > 0.0), "roots must be strictly ascending"

    def test_one_root_above_tc(self, vdw_a):
        roots = vdw_a.volume_roots(P_SUB, T_SUPER)
        assert roots.shape == (1,)

    def test_redlich_kwong_also_finds_three_roots_below_tc(self, rk_a):
        roots = rk_a.volume_roots(P_SUB, T_SUB)
        assert roots.shape == (3,)
        assert np.all(np.diff(roots) > 0.0)


class TestBranchSelectionRegression:
    """Default and explicit "vapour" reproduce the pre-existing behaviour."""

    def test_default_branch_is_vapour(self, vdw_a):
        roots = vdw_a.volume_roots(P_SUB, T_SUB)
        assert float(vdw_a.V(P_SUB, T_SUB)) == pytest.approx(roots[-1])

    def test_vapour_branch_is_the_largest_root_above_tc_too(self, vdw_a):
        roots = vdw_a.volume_roots(P_SUB, T_SUPER)
        assert float(vdw_a.V(P_SUB, T_SUPER, branch="vapour")) == pytest.approx(roots[-1])

    @pytest.mark.parametrize("eos_name", ["bm3_a", "virial_a"])
    def test_single_branch_equations_of_state_are_unaffected(self, request, eos_name):
        """A monotone EOS (one root everywhere) reports the same volume as before."""
        model = request.getfixturevalue(eos_name)
        P, T = 1.0e8, 800.0
        roots = model.volume_roots(P, T)
        assert roots.shape == (1,)
        assert float(model.V(P, T)) == pytest.approx(roots[0])


class TestBranchSelectionBelowTc:
    """Liquid, unstable and stable branches below Tc."""

    def test_liquid_is_the_smallest_root(self, vdw_a):
        roots = vdw_a.volume_roots(P_SUB, T_SUB)
        assert float(vdw_a.V(P_SUB, T_SUB, branch="liquid")) == pytest.approx(roots[0])

    def test_unstable_is_the_middle_root(self, vdw_a):
        roots = vdw_a.volume_roots(P_SUB, T_SUB)
        assert float(vdw_a.V(P_SUB, T_SUB, branch="unstable")) == pytest.approx(roots[1])

    def test_liquid_volume_is_smaller_than_vapour_volume(self, vdw_a):
        V_liq = float(vdw_a.V(P_SUB, T_SUB, branch="liquid"))
        V_vap = float(vdw_a.V(P_SUB, T_SUB, branch="vapour"))
        assert V_liq < V_vap


class TestBranchSelectionAboveTc:
    """Liquid and unstable branches do not exist above Tc, and say so."""

    def test_liquid_branch_raises(self, vdw_a):
        with pytest.raises(ValueError, match="liquid"):
            vdw_a.V(P_SUB, T_SUPER, branch="liquid")

    def test_unstable_branch_raises(self, vdw_a):
        with pytest.raises(ValueError, match="unstable"):
            vdw_a.V(P_SUB, T_SUPER, branch="unstable")

    def test_stable_branch_is_the_sole_root(self, vdw_a):
        roots = vdw_a.volume_roots(P_SUB, T_SUPER)
        assert float(vdw_a.V(P_SUB, T_SUPER, branch="stable")) == pytest.approx(roots[0])


class TestStableBranchMatchesMaxwellConstruction:
    """"stable" agrees with an independently computed equal-area pressure.

    This is the physics claim behind "stable": at the true Maxwell pressure
    the liquid and vapour roots have equal Gibbs energy, so the branch that
    "stable" reports must flip from vapour to liquid there, and nowhere else.
    """

    def test_stable_branch_flips_at_the_maxwell_pressure(self, vdw_a):
        P_sat = _maxwell_pressure(vdw_a, T_SUB)

        below = vdw_a.V(0.99 * P_sat, T_SUB, branch="stable")
        above = vdw_a.V(1.01 * P_sat, T_SUB, branch="stable")

        roots_below = vdw_a.volume_roots(0.99 * P_sat, T_SUB)
        roots_above = vdw_a.volume_roots(1.01 * P_sat, T_SUB)

        assert float(below) == pytest.approx(roots_below[-1]), \
            "just below the Maxwell pressure, the vapour root is stable"
        assert float(above) == pytest.approx(roots_above[0]), \
            "just above the Maxwell pressure, the liquid root is stable"

    def test_unknown_branch_name_raises(self, vdw_a):
        with pytest.raises(ValueError, match="Unknown branch"):
            vdw_a.V(P_SUB, T_SUB, branch="solid")  # type: ignore[arg-type]
