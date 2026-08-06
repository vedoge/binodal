"""
Thermodynamic consistency of the Redlich-Kwong equation of state.

Mirrors ``test_eos_maxwell.py`` (van der Waals), adapted for the additional
sqrt(T) attraction term and the V(V+b) form of the excluded-volume
denominator. Where van der Waals admits a closed form (dP/dT, the internal
pressure, the second virial coefficient) the corresponding Redlich-Kwong
closed form is used as the reference; elsewhere numerical differentiation or
quadrature is.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import R
from scipy.integrate import quad

from tests.conftest import NESTED_RTOL, P_GRID, T_GRID, d1, rel_err


# ---------------------------------------------------------------------------
# Consistency of P(T, V) and V(P, T)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("V", [1.0e-4, 5.0e-4, 2.0e-3, 1.0e-2, 1.0e-1])
def test_P_and_V_are_mutual_inverses(rk_a, T, V):
    """V(P(T, V), T) must recover V on the single-root supercritical branch."""
    P = float(rk_a.P(T, V))
    assert P > 0.0, f"expected a positive pressure on the vapour branch, got {P}"
    assert rel_err(float(rk_a.V(P, T)), V) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_dP_dT_at_constant_V(rk_a, T, P):
    """
    (dP/dT)_V must equal the analytic Redlich-Kwong result

        R/(V - b) + a / (2 T^(3/2) V (V + b))

    obtained by differentiating the T^(-1/2) attraction term. This is one half
    of the Helmholtz Maxwell relation, so its correctness is a precondition
    for the entropy test below.
    """
    V = float(rk_a.V(P, T))
    numeric = d1(lambda t: float(rk_a.P(t, V)), T, step=1.0)
    analytic = R / (V - rk_a.b) + rk_a.a / (2.0 * T**1.5 * V * (V + rk_a.b))
    assert rel_err(numeric, analytic) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_isothermal_compressibility_is_positive(rk_a, T, P):
    """
    Mechanical stability requires (dV/dP)_T < 0, i.e. a positive isothermal
    compressibility. A violation would mean V(P, T) has jumped branches.
    """
    dV_dP = d1(lambda p: float(rk_a.V(p, T)), P, step=P * 1.0e-4)
    assert dV_dP < 0.0
    kappa_T = -dV_dP / float(rk_a.V(P, T))
    assert kappa_T > 0.0


@pytest.mark.parametrize("T", T_GRID)
def test_V_is_monotone_and_continuous_in_P(rk_a, T):
    """
    V(P, T) must decrease smoothly with pressure over three decades.

    ``RedlichKwong.V`` selects the largest real root of the cubic. If that
    selection ever picked a different branch the sweep would show a jump,
    which would silently corrupt every quantity derived from VdPint.
    """
    Ps = np.logspace(4.0, 7.0, 60)
    Vs = np.array([float(rk_a.V(p, T)) for p in Ps])
    assert np.all(np.isfinite(Vs))
    assert np.all(
        np.diff(Vs) < 0.0), "V(P, T) is not monotonically decreasing in P"
    ratios = Vs[:-1] / Vs[1:]
    assert np.all(
        ratios < 1.5), f"discontinuous jump in V(P, T): max ratio {ratios.max()}"


# ---------------------------------------------------------------------------
# The work integrals as antiderivatives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
def test_PdVint_matches_quadrature(rk_a, T):
    """The analytic integral of P dV must agree with numerical quadrature of P."""
    V0, Vf = 1.0e-2, 2.0e-4
    numeric, _ = quad(lambda v: float(rk_a.P(T, v)), V0, Vf, limit=200)
    assert rel_err(float(rk_a.PdVint(T, V0, Vf)), numeric) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
def test_VdPint_matches_quadrature(rk_a, T):
    """The integral of V dP must agree with numerical quadrature of V(P, T)."""
    Pa, Pb = 1.0e5, 5.0e6
    numeric, _ = quad(lambda p: float(rk_a.V(p, T)), Pa, Pb, limit=200)
    assert rel_err(float(rk_a.VdPint(T, Pa, Pb)), numeric) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("Vf", [3.0e-4, 1.0e-3, 5.0e-3])
def test_PdVint_differentiates_back_to_P(rk_a, T, Vf):
    """d/dVf of the integral of P dV must return P(T, Vf) (fundamental theorem)."""
    V0 = 1.0e-2
    numeric = d1(lambda v: float(rk_a.PdVint(T, V0, v)), Vf, step=Vf * 1.0e-4)
    assert rel_err(numeric, float(rk_a.P(T, Vf))) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("Pf", P_GRID)
def test_VdPint_differentiates_back_to_V(rk_a, T, Pf):
    """
    d/dPf of the integral of V dP must return V(Pf, T).

    VdPint is implemented by integration by parts against PdVint rather than
    as an independent closed form, so this test is what pins that
    construction to the volume the EOS actually reports.
    """
    Pa = 1.0e5
    numeric = d1(lambda p: float(rk_a.VdPint(T, Pa, p)), Pf, step=Pf * 1.0e-4)
    assert rel_err(numeric, float(rk_a.V(Pf, T))) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
def test_integration_by_parts_identity(rk_a, T):
    """
    The two work integrals must satisfy the Legendre identity

        integral(V dP) + integral(P dV) = [P V]

    taken between the same pair of states.
    """
    Pa, Pb = 2.0e5, 3.0e6
    Va, Vb = float(rk_a.V(Pa, T)), float(rk_a.V(Pb, T))
    lhs = float(rk_a.VdPint(T, Pa, Pb)) + float(rk_a.PdVint(T, Va, Vb))
    rhs = Pb * Vb - Pa * Va
    assert rel_err(lhs, rhs) < 1.0e-12


@pytest.mark.parametrize("T", T_GRID)
def test_work_integrals_are_path_additive(rk_a, T):
    """
    Both integrals must vanish on a null path, reverse sign under exchange of
    limits, and be additive across a split path.
    """
    V0, Vm, Vf = 1.0e-2, 1.0e-3, 2.0e-4
    assert abs(float(rk_a.PdVint(T, V0, V0))) < 1.0e-12
    assert rel_err(float(rk_a.PdVint(T, V0, Vf)),
                   -float(rk_a.PdVint(T, Vf, V0))) < 1.0e-12
    split = float(rk_a.PdVint(T, V0, Vm)) + float(rk_a.PdVint(T, Vm, Vf))
    assert rel_err(split, float(rk_a.PdVint(T, V0, Vf))) < 1.0e-12

    Pa, Pm, Pb = 1.0e5, 8.0e5, 5.0e6
    assert abs(float(rk_a.VdPint(T, Pa, Pa))) < 1.0e-9
    assert rel_err(float(rk_a.VdPint(T, Pa, Pb)),
                   -float(rk_a.VdPint(T, Pb, Pa))) < 1.0e-12
    split = float(rk_a.VdPint(T, Pa, Pm)) + float(rk_a.VdPint(T, Pm, Pb))
    assert rel_err(split, float(rk_a.VdPint(T, Pa, Pb))) < 1.0e-12


# ---------------------------------------------------------------------------
# Maxwell relations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("V", [3.0e-4, 1.0e-3, 5.0e-3])
def test_maxwell_dS_dV_equals_dP_dT(rk_a, T, V):
    """
    Helmholtz Maxwell relation: (dS/dV)_T = (dP/dT)_V.

    The isothermal entropy change relative to a reference volume is recovered
    from the model's own work integral,

        S(T, V) - S(T, V_ref) = d/dT integral_{V_ref}^{V} P dV,

    since A = U - TS and (dA/dT)_V = -S. Differentiating that with respect to
    V must reproduce (dP/dT)_V, which is a genuine cross-check of PdVint
    against P, not an algebraic identity.
    """
    V_ref = 1.0e-2

    def entropy_change(v: float) -> float:
        return d1(lambda t: float(rk_a.PdVint(t, V_ref, v)), T, step=1.0)

    lhs = d1(entropy_change, V, step=V * 1.0e-4, rtol=NESTED_RTOL)
    rhs = R / (V - rk_a.b) + rk_a.a / (2.0 * T**1.5 * V * (V + rk_a.b))
    assert rel_err(lhs, rhs) < 1.0e-5


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("V", [3.0e-4, 1.0e-3, 5.0e-3])
def test_internal_pressure(rk_a, T, V):
    """
    The thermodynamic equation of state (dU/dV)_T = T (dP/dT)_V - P must give
    the Redlich-Kwong internal pressure

        (dU/dV)_T = (3/2) a / (sqrt(T) V (V + b))

    obtained from T dP/dT - P after the RT/(V-b) terms cancel.
    """
    dP_dT = d1(lambda t: float(rk_a.P(t, V)), T, step=1.0)
    internal_pressure = T * dP_dT - float(rk_a.P(T, V))
    analytic = 1.5 * rk_a.a / (np.sqrt(T) * V * (V + rk_a.b))
    assert rel_err(internal_pressure, analytic) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("V", [1.0e-3, 5.0e-3])
def test_energy_along_isotherm_is_independent_of_path(rk_a, T, V):
    """
    Along an isotherm, dU = T dS - P dV, so

        U(T, V) - U(T, V_ref) = T * [S(T, V) - S(T, V_ref)] - integral(P dV).

    For Redlich-Kwong this must equal the closed-form internal-energy change

        (3a) / (2 b sqrt(T)) * [ln(V/(V+b)) - ln(V_ref/(V_ref+b))]

    obtained by integrating the internal pressure of the test above, and must
    hold independent of the reference volume chosen.
    """
    V_ref = 1.0e-2
    delta_S = d1(lambda t: float(rk_a.PdVint(t, V_ref, V)), T, step=1.0)
    delta_U = T * delta_S - float(rk_a.PdVint(T, V_ref, V))
    analytic = (1.5 * rk_a.a / (rk_a.b * np.sqrt(T))) * (
        np.log(V / (V + rk_a.b)) - np.log(V_ref / (V_ref + rk_a.b)))
    assert rel_err(delta_U, analytic) < 1.0e-6


# ---------------------------------------------------------------------------
# Limiting cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_ideal_gas_limit(rk_ideal, T, P):
    """With a = 0 and b -> 0 the EOS must reduce to PV = RT and Z = 1."""
    V = float(rk_ideal.V(P, T))
    assert rel_err(V, R * T / P) < 1.0e-9
    assert rel_err(float(rk_ideal.Z(T, V)), 1.0) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
def test_ideal_gas_work_integrals(rk_ideal, T):
    """
    In the ideal limit both work integrals must reduce to RT ln(V2/V1) and
    RT ln(P2/P1) respectively.
    """
    V0, Vf = 1.0e-2, 1.0e-3
    assert rel_err(float(rk_ideal.PdVint(T, V0, Vf)),
                   R * T * np.log(Vf / V0)) < 1.0e-9
    Pa, Pb = 1.0e5, 1.0e6
    assert rel_err(float(rk_ideal.VdPint(T, Pa, Pb)),
                   R * T * np.log(Pb / Pa)) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
def test_compressibility_factor_approaches_unity_at_low_density(rk_a, T):
    """Z -> 1 as V -> infinity, monotonically in the low-density regime."""
    Vs = np.array([1.0e-1, 1.0, 1.0e1, 1.0e2])
    Zs = np.array([float(rk_a.Z(T, v)) for v in Vs])
    assert np.all(np.abs(Zs - 1.0) < 1.0e-2)
    assert abs(Zs[-1] - 1.0) < abs(Zs[0] - 1.0)


@pytest.mark.parametrize("T", T_GRID)
def test_second_virial_coefficient(rk_a, T):
    """
    Expanding Redlich-Kwong in density gives Z = 1 + B(T)/V + O(1/V^2) with

        B(T) = b - a / (R T^(3/2))

    obtained from V/(V-b) - a/(R T^1.5 (V+b)) by expanding both terms to
    first order in 1/V. See ``test_eos_maxwell.test_second_virial_coefficient``
    for why the extrapolation g(rho) = (Z-1)/rho, B ~= 2 g(5) - g(10), is used
    instead of a direct low-density derivative.
    """
    def g(rho: float) -> float:
        return (float(rk_a.Z(T, 1.0 / rho)) - 1.0) / rho

    B_numeric = 2.0 * g(5.0) - g(10.0)
    B_analytic = rk_a.b - rk_a.a / (R * T**1.5)
    assert abs(B_numeric - B_analytic) / rk_a.b < 1.0e-6


# ---------------------------------------------------------------------------
# Domain validation and finiteness
# ---------------------------------------------------------------------------


def test_eos_rejects_invalid_parameters():
    """The constructor must reject a < 0 and b <= 0."""
    from model.thermo.eos.redlich_kwong import RedlichKwong

    with pytest.raises(ValueError):
        RedlichKwong(-1.0, 1.0e-5)
    with pytest.raises(ValueError):
        RedlichKwong(0.1, 0.0)
    with pytest.raises(ValueError):
        RedlichKwong(0.1, -1.0e-5)


def test_eos_rejects_volumes_inside_the_excluded_volume(rk_a):
    """
    P(T, V) must raise for V <= b rather than returning a negative or
    infinite pressure. V = b exactly is a pole and must not be silently
    clipped.
    """
    with pytest.raises(ValueError):
        rk_a.P(300.0, rk_a.b)
    with pytest.raises(ValueError):
        rk_a.P(300.0, rk_a.b * 0.5)
    with pytest.raises(ValueError):
        rk_a.PdVint(300.0, rk_a.b, 1.0e-3)
    with pytest.raises(ValueError):
        rk_a.PdVint(300.0, 1.0e-3, rk_a.b * 0.5)

    assert np.isfinite(float(rk_a.P(300.0, rk_a.b * 1.0001)))


def test_eos_rejects_non_positive_pressure(rk_a):
    """V(P, T) must raise for P <= 0 rather than returning a spurious root."""
    with pytest.raises(ValueError):
        rk_a.V(0.0, 300.0)
    with pytest.raises(ValueError):
        rk_a.V(-1.0e5, 300.0)


def test_eos_rejects_non_positive_temperature(rk_a):
    """
    P, V and PdVint must reject T <= 0 rather than letting sqrt(T) return NaN
    silently.
    """
    with pytest.raises(ValueError):
        rk_a.P(0.0, 1.0e-3)
    with pytest.raises(ValueError):
        rk_a.P(-300.0, 1.0e-3)
    with pytest.raises(ValueError):
        rk_a.V(1.0e5, 0.0)
    with pytest.raises(ValueError):
        rk_a.V(1.0e5, -300.0)
    with pytest.raises(ValueError):
        rk_a.PdVint(0.0, 1.0e-3, 1.0e-2)


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_eos_stays_finite_over_a_wide_PT_grid(rk_a, P, T):
    """No NaN or infinity may appear anywhere in the modeled P-T domain."""
    V = float(rk_a.V(P, T))
    assert np.isfinite(V) and V > rk_a.b
    assert np.isfinite(float(rk_a.Z(T, V)))
    assert np.isfinite(float(rk_a.VdPint(T, 1.0e5, P)))


@pytest.mark.parametrize("T", T_GRID)
def test_evaluations_are_deterministic(rk_a, T):
    """
    Repeated evaluation must be bit-identical. ``RedlichKwong.V`` selects a
    root from ``np.roots``, so any instability in root ordering would surface
    here.
    """
    P = 1.0e6
    assert float(rk_a.V(P, T)) == float(rk_a.V(P, T))
    assert float(rk_a.P(T, 1.0e-3)) == float(rk_a.P(T, 1.0e-3))
