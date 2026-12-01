"""
Branch-aware volume threaded through the phase layer.

``phase.V``, ``phase.P_at_V`` and ``phase.F`` each gained a ``branch``
parameter forwarded to the constituent equations of state (see
``tests/test_volume_roots.py`` for the EOS-level behaviour this rests on).
These tests check the threading itself: that the default reproduces the
pre-existing behaviour exactly, and that asking for a different branch on
each of the three methods actually reaches the equations of state and comes
back with a different, self-consistent answer.

``phase_regular`` (from conftest.py) is built from two van der Waals
components (Tc ~ 126 K and ~ 190 K), so at T = 100 K -- below both -- every
composition has three volume roots on each endmember and the branch choice is
not vacuous.
"""

from __future__ import annotations

import numpy as np
import pytest

from config import TOLERANCE

T_SUB = 100.0
P_SUB = 5.0e5
X_TEST = 0.4


def test_default_branch_matches_unbranched_call(phase_regular):
    """``phase.V`` with no ``branch`` argument is exactly today's "vapour"."""
    explicit = float(phase_regular.V(X_TEST, P_SUB, T_SUB, branch="vapour"))
    default = float(phase_regular.V(X_TEST, P_SUB, T_SUB))
    assert default == explicit


def test_liquid_branch_gives_a_smaller_volume_than_vapour(phase_regular):
    """Below Tc, the liquid mixture is denser than the vapour mixture."""
    V_liq = float(phase_regular.V(X_TEST, P_SUB, T_SUB, branch="liquid"))
    V_vap = float(phase_regular.V(X_TEST, P_SUB, T_SUB, branch="vapour"))
    assert V_liq < V_vap


def test_volume_on_a_branch_is_still_the_ideal_mixture(phase_regular):
    """Whichever branch is requested, the phase still mixes volume ideally."""
    for branch in ("liquid", "vapour"):
        V1 = phase_regular.component1.equation_of_state.V(P_SUB, T_SUB, branch=branch)
        V2 = phase_regular.component2.equation_of_state.V(P_SUB, T_SUB, branch=branch)
        expected = X_TEST * V1 + (1.0 - X_TEST) * V2
        actual = float(phase_regular.V(X_TEST, P_SUB, T_SUB, branch=branch))
        assert actual == pytest.approx(expected)


def test_P_at_V_recovers_the_pressure_on_the_requested_branch(phase_symmetric):
    """Round-tripping V -> P_at_V -> V on the same branch is the identity.

    Uses ``phase_symmetric`` (both endmembers the same van der Waals
    component) rather than ``phase_regular``: mixing two *different* cubic
    equations of state narrows the pressure range over which both endmembers
    have a liquid branch at once, which is a real numerical hazard of
    combining dissimilar equations of state but not a property of branch
    selection itself, and not one this test is about.
    """
    for branch in ("liquid", "vapour"):
        V_target = float(phase_symmetric.V(X_TEST, P_SUB, T_SUB, branch=branch))
        P_recovered = phase_symmetric.P_at_V(X_TEST, V_target, T_SUB, branch=branch)
        assert float(P_recovered) == pytest.approx(P_SUB, rel=1.0e-6)


def test_P_at_V_default_branch_matches_unbranched_call(phase_regular):
    V_target = float(phase_regular.V(X_TEST, P_SUB, T_SUB))
    explicit = float(phase_regular.P_at_V(X_TEST, V_target, T_SUB, branch="vapour"))
    default = float(phase_regular.P_at_V(X_TEST, V_target, T_SUB))
    assert default == explicit


def test_F_default_branch_matches_unbranched_call(phase_regular):
    V = float(phase_regular.V(X_TEST, P_SUB, T_SUB, branch="vapour"))
    explicit = float(phase_regular.F(T_SUB, V, X_TEST, branch="vapour"))
    default = float(phase_regular.F(T_SUB, V, X_TEST))
    assert default == explicit


def test_F_agrees_with_the_Legendre_transform_on_the_requested_branch(phase_symmetric):
    """F = G(X, P, T) - P V holds for whichever branch produced (P, V).

    See :func:`test_P_at_V_recovers_the_pressure_on_the_requested_branch` for
    why this uses ``phase_symmetric`` rather than ``phase_regular``.
    """
    for branch in ("liquid", "vapour"):
        V = float(phase_symmetric.V(X_TEST, P_SUB, T_SUB, branch=branch))
        F = phase_symmetric.F(T_SUB, V, X_TEST, branch=branch)
        P = phase_symmetric.P_at_V(X_TEST, V, T_SUB, branch=branch)
        G = phase_symmetric.G(X_TEST, P, T_SUB)
        assert float(F) == pytest.approx(float(G) - float(P) * V, rel=1.0e-8)
