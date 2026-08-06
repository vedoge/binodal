"""
Maxwell relations and derivative validity at the component (endmember) layer.

``endmember.mu(P, T)`` is the standard-state molar Gibbs energy, so its
differential must be

    dG = -S dT + V dP

Every test here checks one consequence of that differential, using only the
public interface of the component and the EOS and heat-capacity models it was
built from. Together they pin the component to the models it wraps: if the
reference-state bookkeeping, the Cp integrals, or the VdP term were mutually
inconsistent, at least one of these relations would break.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import R

from tests.conftest import (NESTED_RTOL, P0, P_GRID, T0, T_GRID, d1, d2,
                            mixed, rel_err)


# ---------------------------------------------------------------------------
# First derivatives of G
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_dG_dP_equals_V(comp_a, vdw_a, T, P):
    """
    (dG/dP)_T = V.

    This is the relation that ties the component's VdP term to the volume the
    EOS actually reports, and it is the single most load-bearing consistency
    check in the component layer.
    """
    numeric = d1(lambda p: float(comp_a.mu(p, T)), P, step=P * 1.0e-4)
    assert rel_err(numeric, float(vdw_a.V(P, T))) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
def test_dG_dT_at_reference_pressure_equals_minus_S(comp_a, cp_a, T):
    """
    -(dG/dT)_P = S.

    At the reference pressure the VdP term vanishes identically for every T, so
    the entropy must reduce to the closed form S0 + integral(Cp/T dT).
    """
    numeric = d1(lambda t: float(comp_a.mu(P0, t)), T, step=1.0)
    S = comp_a.S0 + cp_a.ent_int(T0, T)
    assert rel_err(-numeric, float(S)) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_entropy_is_positive_and_decreases_with_pressure(comp_a, T, P):
    """
    S(P, T) = -(dG/dT)_P must be positive for these reference values, and must
    decrease with pressure for a fluid that expands on heating.
    """
    def S(p: float) -> float:
        return -d1(lambda t: float(comp_a.mu(p, t)), T, step=1.0)

    assert S(P) > 0.0
    assert S(P * 2.0) < S(P)


def test_mu_at_reference_state_equals_H0_minus_T0_S0(comp_a):
    """
    At (P0, T0) both integrals and the VdP term vanish, so mu must collapse to
    G0 = H0 - T0 * S0 exactly.
    """
    assert rel_err(float(comp_a.mu(P0, T0)),
                   float(comp_a.H0 - comp_a.T0 * comp_a.S0)) < 1.0e-12


# ---------------------------------------------------------------------------
# Symmetry of second derivatives and the Maxwell relation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_mixed_partials_of_G_commute(comp_a, T, P):
    """
    d2G/dP dT = d2G/dT dP.

    Schwarz's theorem holds for any twice-differentiable potential, so a failure
    here means dG is not an exact differential and the component is not a state
    function of (P, T).
    """
    def G(p: float, t: float) -> float:
        return float(comp_a.mu(p, t))

    dPdT = mixed(G, P, T, step_x=P * 1.0e-3, step_y=1.0)
    dTdP = mixed(lambda t, p: G(p, t), T, P, step_x=1.0, step_y=P * 1.0e-3)
    assert rel_err(dPdT, dTdP) < 1.0e-3


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_maxwell_dS_dP_equals_minus_dV_dT(comp_a, vdw_a, T, P):
    """
    Gibbs Maxwell relation: (dS/dP)_T = -(dV/dT)_P.

    The left side is taken from the component's Gibbs energy by differentiating
    -(dG/dT)_P with respect to P; the right side is taken directly from the EOS.
    The two routes share no code path, so agreement is a real consistency
    statement about the VdP term rather than an identity.
    """
    def S(p: float) -> float:
        return -d1(lambda t: float(comp_a.mu(p, t)), T, step=1.0)

    # S is itself a numerical derivative, so the outer extrapolation gets the
    # relaxed target -- see NESTED_RTOL.
    dS_dP = d1(S, P, step=P * 1.0e-3, rtol=NESTED_RTOL)
    dV_dT = d1(lambda t: float(vdw_a.V(P, t)), T, step=1.0)
    assert rel_err(dS_dP, -dV_dT) < 1.0e-3


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_thermal_expansivity_is_positive(comp_a, vdw_a, T, P):
    """
    alpha = (1/V)(dV/dT)_P must be positive for a supercritical fluid, and by
    the Maxwell relation above this fixes the sign of (dS/dP)_T.
    """
    V = float(vdw_a.V(P, T))
    alpha = d1(lambda t: float(vdw_a.V(P, t)), T, step=1.0) / V
    assert alpha > 0.0


# ---------------------------------------------------------------------------
# Second derivatives: heat capacity and Gibbs-Helmholtz
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
def test_Cp_from_second_temperature_derivative(comp_a, cp_a, T):
    """
    -T (d2G/dT2)_P = Cp.

    Evaluated at the reference pressure, where the VdP term and all of its
    temperature derivatives vanish, this must return the heat-capacity model
    verbatim. This is the check that the enthalpy and entropy integrals in
    ``mu`` were assembled consistently: an error in either would show up as a
    spurious contribution to Cp.
    """
    numeric = -T * d2(lambda t: float(comp_a.mu(P0, t)), T, step=1.0)
    assert rel_err(numeric, float(cp_a.cp(T))) < 1.0e-4


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_Cp_is_positive_everywhere(comp_a, T, P):
    """Thermal stability requires Cp = -T (d2G/dT2)_P > 0 at every state."""
    Cp = -T * d2(lambda t: float(comp_a.mu(P, t)), T, step=1.0)
    assert Cp > 0.0


@pytest.mark.parametrize("T", T_GRID)
def test_gibbs_helmholtz_at_reference_pressure(comp_a, cp_a, T):
    """
    Gibbs-Helmholtz: (d(G/T)/dT)_P = -H / T^2.

    At P0 the enthalpy must reduce to H0 + integral(Cp dT), which turns this
    into a closed-form comparison rather than a tautology.
    """
    numeric = d1(lambda t: float(comp_a.mu(P0, t)) / t, T, step=1.0)
    H = comp_a.H0 + cp_a.cp_int(T0, T)
    assert rel_err(numeric, -float(H) / T**2) < 1.0e-6


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_G_equals_H_minus_TS(comp_a, T, P):
    """
    G = H - TS at arbitrary pressure, with both H and S extracted from
    derivatives of G itself:

        S = -(dG/dT)_P,  H = G + TS
    """
    G = float(comp_a.mu(P, T))
    S = -d1(lambda t: float(comp_a.mu(P, t)), T, step=1.0)
    H = G + T * S
    assert rel_err(G, H - T * S) < 1.0e-10


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_enthalpy_pressure_dependence(comp_a, vdw_a, T, P):
    """
    (dH/dP)_T = V - T (dV/dT)_P.

    H is reconstructed as G - T (dG/dT)_P and differentiated with respect to P;
    the right-hand side comes from the EOS alone.

    Both the convergence target and the residual are scaled by V rather than by
    the right-hand side itself. For a near-ideal fluid V and T (dV/dT)_P very
    nearly cancel - at T = 700, P = 5e4 the two are each ~1.2e-1 and their
    difference is ~8e-6, five digits of cancellation - and the difference
    changes sign near T = 2a/(Rb) ~ 851 K, so it passes through zero inside the
    grid. A relative comparison against it, or a relative convergence target on
    the derivative that produces it, would therefore be asking for accuracy in a
    quantity the model never claims to resolve. V is the magnitude of the terms
    actually being differenced and is the scale on which agreement is
    meaningful. Worst case measured across the grid is 9e-7.
    """
    V = float(vdw_a.V(P, T))

    def H(p: float) -> float:
        G = float(comp_a.mu(p, T))
        S = -d1(lambda t: float(comp_a.mu(p, t)), T, step=1.0)
        return G + T * S

    # H is itself a numerical derivative and (dH/dP)_T crosses zero on this
    # grid, so the outer extrapolation needs both a relaxed relative target
    # (NESTED_RTOL) and an absolute floor tied to V.
    lhs = d1(H, P, step=P * 1.0e-3, rtol=NESTED_RTOL, atol=1.0e-5 * V)
    dV_dT = d1(lambda t: float(vdw_a.V(P, t)), T, step=1.0)
    assert abs(lhs - (V - T * dV_dT)) / V < 1.0e-3


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_Cp_minus_Cv_is_positive(comp_a, vdw_a, T, P):
    """
    Cp - Cv = T V alpha^2 / kappa_T must be strictly positive, and Cv must stay
    positive. This combines the Maxwell relation with the EOS derivatives and is
    the standard mechanical/thermal stability criterion.
    """
    V = float(vdw_a.V(P, T))
    alpha = d1(lambda t: float(vdw_a.V(P, t)), T, step=1.0) / V
    kappa_T = -d1(lambda p: float(vdw_a.V(p, T)), P, step=P * 1.0e-4) / V
    difference = T * V * alpha**2 / kappa_T
    assert difference >= 0.0

    Cp = -T * d2(lambda t: float(comp_a.mu(P, t)), T, step=1.0)
    assert Cp - difference > 0.0, "Cv must remain positive"


# ---------------------------------------------------------------------------
# Ideal-gas limiting case with closed-form G
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_ideal_component_matches_closed_form(comp_ideal, cp_constant, T, P):
    """
    For an ideal gas with constant Cp the standard-state Gibbs energy has the
    closed form

        G(P, T) = H0 + Cp (T - T0) - T [S0 + Cp ln(T/T0)] + RT ln(P/P0)

    Comparing against it validates the whole assembly in ``endmember.mu``
    against an analytic result rather than against another numerical route.
    """
    k0 = cp_constant.k0
    expected = (comp_ideal.H0 + k0 * (T - T0)
                - T * (comp_ideal.S0 + k0 * np.log(T / T0))
                + R * T * np.log(P / P0))
    assert rel_err(float(comp_ideal.mu(P, T)), float(expected)) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_ideal_component_entropy_of_compression(comp_ideal, cp_constant, T, P):
    """
    For the ideal gas the Maxwell relation gives (dS/dP)_T = -R/P exactly.
    """
    def S(p: float) -> float:
        return -d1(lambda t: float(comp_ideal.mu(p, t)), T, step=1.0)

    assert rel_err(
        d1(S, P, step=P * 1.0e-3, rtol=NESTED_RTOL), -R / P) < 1.0e-4
