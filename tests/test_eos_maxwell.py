"""
Maxwell relations and derivative validity at the equation-of-state layer.

The EOS interface exposes P(T, V), V(P, T), Z(T, V) and the two work integrals
PdVint and VdPint. Everything tested here follows from those alone, so the
tests are written against the abstract behaviour and use the van der Waals
implementation only as the concrete instance under test. Where van der Waals
admits a closed form (dP/dT, the internal pressure) the analytic result is used
as the reference; elsewhere numerical differentiation or quadrature is.

The central Maxwell relation available at this layer comes from the Helmholtz
free energy A(T, V), whose differential is dA = -S dT - P dV:

    (dS/dV)_T = (dP/dT)_V
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import R
from scipy.integrate import quad

from tests.conftest import (NESTED_RTOL, P_GRID, T_GRID, d1, elementwise,
                            rel_err)


# ---------------------------------------------------------------------------
# Consistency of P(T, V) and V(P, T)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("V", [1.0e-4, 5.0e-4, 2.0e-3, 1.0e-2, 1.0e-1])
def test_P_and_V_are_mutual_inverses(vdw_a, T, V):
    """V(P(T, V), T) must recover V on the single-root supercritical branch."""
    P = float(vdw_a.P(T, V))
    assert P > 0.0, f"expected a positive pressure on the vapour branch, got {P}"
    assert rel_err(float(vdw_a.V(P, T)), V) < 1.0e-10


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_dP_dT_at_constant_V(vdw_a, T, P):
    """
    (dP/dT)_V must equal the analytic van der Waals result R / (V - b).

    This derivative is one half of the Helmholtz Maxwell relation, so its
    correctness is a precondition for the entropy test below.
    """
    V = float(vdw_a.V(P, T))
    numeric = d1(lambda t: float(vdw_a.P(t, V)), T, step=1.0)
    analytic = R / (V - vdw_a.b)
    assert rel_err(numeric, analytic) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_isothermal_compressibility_is_positive(vdw_a, T, P):
    """
    Mechanical stability requires (dV/dP)_T < 0, i.e. a positive isothermal
    compressibility. A violation would mean V(P, T) has jumped branches.
    """
    dV_dP = d1(lambda p: float(vdw_a.V(p, T)), P, step=P * 1.0e-4)
    assert dV_dP < 0.0
    kappa_T = -dV_dP / float(vdw_a.V(P, T))
    assert kappa_T > 0.0


@pytest.mark.parametrize("T", T_GRID)
def test_V_is_monotone_and_continuous_in_P(vdw_a, T):
    """
    V(P, T) must decrease smoothly with pressure over three decades.

    ``VanDerWaals.V`` selects the largest real root of the cubic. If that
    selection ever picked a different branch the sweep would show a jump, which
    would silently corrupt every quantity derived from VdPint.
    """
    Ps = np.logspace(4.0, 7.0, 60)
    Vs = np.array([float(vdw_a.V(p, T)) for p in Ps])
    assert np.all(np.isfinite(Vs))
    assert np.all(
        np.diff(Vs) < 0.0), "V(P, T) is not monotonically decreasing in P"
    # No neighbouring pair may differ by more than the ideal-gas ratio allows.
    ratios = Vs[:-1] / Vs[1:]
    assert np.all(
        ratios < 1.5), f"discontinuous jump in V(P, T): max ratio {ratios.max()}"


# ---------------------------------------------------------------------------
# The work integrals as antiderivatives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
def test_PdVint_matches_quadrature(vdw_a, T):
    """The analytic integral of P dV must agree with numerical quadrature of P."""
    V0, Vf = 1.0e-2, 2.0e-4
    numeric, _ = quad(lambda v: float(vdw_a.P(T, v)), V0, Vf, limit=200)
    assert rel_err(float(vdw_a.PdVint(T, V0, Vf)), numeric) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
def test_VdPint_matches_quadrature(vdw_a, T):
    """The integral of V dP must agree with numerical quadrature of V(P, T)."""
    Pa, Pb = 1.0e5, 5.0e6
    numeric, _ = quad(lambda p: float(vdw_a.V(p, T)), Pa, Pb, limit=200)
    assert rel_err(float(vdw_a.VdPint(T, Pa, Pb)), numeric) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("Vf", [3.0e-4, 1.0e-3, 5.0e-3])
def test_PdVint_differentiates_back_to_P(vdw_a, T, Vf):
    """d/dVf of the integral of P dV must return P(T, Vf) (fundamental theorem)."""
    V0 = 1.0e-2
    numeric = d1(lambda v: float(vdw_a.PdVint(T, V0, v)), Vf, step=Vf * 1.0e-4)
    assert rel_err(numeric, float(vdw_a.P(T, Vf))) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("Pf", P_GRID)
def test_VdPint_differentiates_back_to_V(vdw_a, T, Pf):
    """
    d/dPf of the integral of V dP must return V(Pf, T).

    VdPint is implemented by integration by parts against PdVint rather than as
    an independent closed form, so this test is what pins that construction to
    the volume the EOS actually reports.
    """
    Pa = 1.0e5
    numeric = d1(lambda p: float(vdw_a.VdPint(T, Pa, p)), Pf, step=Pf * 1.0e-4)
    assert rel_err(numeric, float(vdw_a.V(Pf, T))) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
def test_integration_by_parts_identity(vdw_a, T):
    """
    The two work integrals must satisfy the Legendre identity

        integral(V dP) + integral(P dV) = [P V]

    taken between the same pair of states.
    """
    Pa, Pb = 2.0e5, 3.0e6
    Va, Vb = float(vdw_a.V(Pa, T)), float(vdw_a.V(Pb, T))
    lhs = float(vdw_a.VdPint(T, Pa, Pb)) + float(vdw_a.PdVint(T, Va, Vb))
    rhs = Pb * Vb - Pa * Va
    assert rel_err(lhs, rhs) < 1.0e-12


@pytest.mark.parametrize("T", T_GRID)
def test_work_integrals_are_path_additive(vdw_a, T):
    """
    Both integrals must vanish on a null path, reverse sign under exchange of
    limits, and be additive across a split path. These are properties of any
    state-function integral and catch sign or bookkeeping errors directly.
    """
    V0, Vm, Vf = 1.0e-2, 1.0e-3, 2.0e-4
    assert abs(float(vdw_a.PdVint(T, V0, V0))) < 1.0e-12
    assert rel_err(float(vdw_a.PdVint(T, V0, Vf)),
                   -float(vdw_a.PdVint(T, Vf, V0))) < 1.0e-12
    split = float(vdw_a.PdVint(T, V0, Vm)) + float(vdw_a.PdVint(T, Vm, Vf))
    assert rel_err(split, float(vdw_a.PdVint(T, V0, Vf))) < 1.0e-12

    Pa, Pm, Pb = 1.0e5, 8.0e5, 5.0e6
    assert abs(float(vdw_a.VdPint(T, Pa, Pa))) < 1.0e-9
    assert rel_err(float(vdw_a.VdPint(T, Pa, Pb)),
                   -float(vdw_a.VdPint(T, Pb, Pa))) < 1.0e-12
    split = float(vdw_a.VdPint(T, Pa, Pm)) + float(vdw_a.VdPint(T, Pm, Pb))
    assert rel_err(split, float(vdw_a.VdPint(T, Pa, Pb))) < 1.0e-12


# ---------------------------------------------------------------------------
# Maxwell relations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("V", [3.0e-4, 1.0e-3, 5.0e-3])
def test_maxwell_dS_dV_equals_dP_dT(vdw_a, T, V):
    """
    Helmholtz Maxwell relation: (dS/dV)_T = (dP/dT)_V.

    The isothermal entropy change relative to a reference volume is recovered
    from the model's own work integral,

        S(T, V) - S(T, V_ref) = d/dT integral_{V_ref}^{V} P dV,

    since A = U - TS and (dA/dT)_V = -S. Differentiating that with respect to V
    must reproduce (dP/dT)_V. The relation is therefore a genuine cross-check of
    PdVint against P, not an algebraic identity.
    """
    V_ref = 1.0e-2

    def entropy_change(v: float) -> float:
        return d1(lambda t: float(vdw_a.PdVint(t, V_ref, v)), T, step=1.0)

    # entropy_change is itself a numerical derivative, so the outer
    # extrapolation gets the relaxed target -- see NESTED_RTOL. That leaves the
    # nesting itself, rather than the model, as the accuracy limit: the measured
    # worst case across the grid is 1.7e-6, hence the 1e-5 tolerance.
    lhs = d1(entropy_change, V, step=V * 1.0e-4, rtol=NESTED_RTOL)
    rhs = R / (V - vdw_a.b)
    assert rel_err(lhs, rhs) < 1.0e-5


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("V", [3.0e-4, 1.0e-3, 5.0e-3])
def test_internal_pressure(vdw_a, T, V):
    """
    The thermodynamic equation of state (dU/dV)_T = T (dP/dT)_V - P must give
    the van der Waals internal pressure a / V^2.
    """
    dP_dT = d1(lambda t: float(vdw_a.P(t, V)), T, step=1.0)
    internal_pressure = T * dP_dT - float(vdw_a.P(T, V))
    assert rel_err(internal_pressure, vdw_a.a / V**2) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("V", [1.0e-3, 5.0e-3])
def test_energy_along_isotherm_is_independent_of_path(vdw_a, T, V):
    """
    Along an isotherm, dU = T dS - P dV, so

        U(T, V) - U(T, V_ref) = T * [S(T, V) - S(T, V_ref)] - integral(P dV).

    For van der Waals this must equal a * (1/V_ref - 1/V) exactly, independent
    of the reference volume chosen.
    """
    V_ref = 1.0e-2
    delta_S = d1(lambda t: float(vdw_a.PdVint(t, V_ref, V)), T, step=1.0)
    delta_U = T * delta_S - float(vdw_a.PdVint(T, V_ref, V))
    assert rel_err(delta_U, vdw_a.a * (1.0 / V_ref - 1.0 / V)) < 1.0e-6


# ---------------------------------------------------------------------------
# Limiting cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_ideal_gas_limit(vdw_ideal, T, P):
    """With a = 0 and b -> 0 the EOS must reduce to PV = RT and Z = 1."""
    V = float(vdw_ideal.V(P, T))
    assert rel_err(V, R * T / P) < 1.0e-9
    assert rel_err(float(vdw_ideal.Z(T, V)), 1.0) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
def test_ideal_gas_work_integrals(vdw_ideal, T):
    """
    In the ideal limit both work integrals must reduce to RT ln(V2/V1) and
    RT ln(P2/P1) respectively.
    """
    V0, Vf = 1.0e-2, 1.0e-3
    assert rel_err(float(vdw_ideal.PdVint(T, V0, Vf)),
                   R * T * np.log(Vf / V0)) < 1.0e-9
    Pa, Pb = 1.0e5, 1.0e6
    assert rel_err(float(vdw_ideal.VdPint(T, Pa, Pb)),
                   R * T * np.log(Pb / Pa)) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
def test_compressibility_factor_approaches_unity_at_low_density(vdw_a, T):
    """Z -> 1 as V -> infinity, monotonically in the low-density regime."""
    Vs = np.array([1.0e-1, 1.0, 1.0e1, 1.0e2])
    Zs = np.array([float(vdw_a.Z(T, v)) for v in Vs])
    assert np.all(np.abs(Zs - 1.0) < 1.0e-2)
    assert abs(Zs[-1] - 1.0) < abs(Zs[0] - 1.0)


@pytest.mark.parametrize("T", T_GRID)
def test_second_virial_coefficient(vdw_a, T):
    """
    Expanding van der Waals in density gives Z = 1 + B(T)/V + O(1/V^2) with

        B(T) = b - a / (RT).

    Recovering B validates both P(T, V) and Z against an independently known
    analytic result.

    B cannot be read off by differentiating Z at zero density: there Z - 1 is
    ~1e-10, which double precision cannot resolve against Z ~ 1, and the
    numerical derivative of that is dominated by cancellation. Instead B is
    extrapolated from finite density. With

        g(rho) = (Z - 1) / rho = B + C rho + O(rho^2),

    the combination 2 g(rho) - g(2 rho) cancels the third virial term and leaves
    B to O(rho^2). At rho = 5 the quantity being measured is Z - 1 ~ 1e-5, well
    clear of the precision floor.

    The residual is scaled by b rather than by B. These parameters put the Boyle
    temperature, where B changes sign, at a / (R b) ~ 426 K, so B passes through
    zero inside the test grid and a relative comparison against B is
    meaningless near it (at T = 400, B ~ -2.5e-6, a hundredth of b). b is the
    fixed molar scale B is measured on.
    """
    def g(rho: float) -> float:
        return (float(vdw_a.Z(T, 1.0 / rho)) - 1.0) / rho

    B_numeric = 2.0 * g(5.0) - g(10.0)
    B_analytic = vdw_a.b - vdw_a.a / (R * T)
    assert abs(B_numeric - B_analytic) / vdw_a.b < 1.0e-6


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("Pf", P_GRID[1:])
def test_default_dVdPint_dT_matches_a_direct_difference(vdw_a, T, Pf):
    """
    van der Waals has no closed-form override, so this exercises the numerical
    default in the base class against an independent central difference of
    VdPint. The entropy of every EOS without an override rests on it.
    """
    P0 = P_GRID[0]
    numeric = d1(lambda t: float(vdw_a.VdPint(t, P0, Pf)), T, step=T * 1.0e-4)
    assert rel_err(vdw_a.dVdPint_dT(T, P0, Pf), numeric) < 1.0e-6
