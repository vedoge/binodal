"""
Thermodynamic consistency of the virial equation of state, truncated at the
third coefficient.

Structurally mirrors ``test_eos_maxwell.py`` and ``test_redlich_kwong_maxwell.py``,
but two features specific to this model change what the reference values look
like:

* Because P(T, V) is exactly linear in T (B and C are constants, not
  functions of T; see ``Virial``'s docstring), (dP/dT)_V has the closed form
  P/T exactly, and the internal pressure (dU/dV)_T = T(dP/dT)_V - P is
  identically zero -- there is no residual energy of mixing/attraction at
  fixed T, unlike van der Waals or Redlich-Kwong. That is a property of this
  specific (T-independent-coefficient) truncation, not a general feature of
  real gases, so it is tested here as a limiting case rather than assumed
  elsewhere.
* Because Z - 1 = B/V + C/V^2 holds exactly (not just asymptotically as
  V -> infinity), the virial coefficients can be recovered from Z to near
  machine precision rather than the extrapolated-density estimate the cubic
  EOS tests need to cancel a truncated higher-order term.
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
def test_P_and_V_are_mutual_inverses(virial_a, T, V):
    """V(P(T, V), T) must recover V on the single-root physical branch."""
    P = float(virial_a.P(T, V))
    assert P > 0.0, f"expected a positive pressure, got {P}"
    assert rel_err(float(virial_a.V(P, T)), V) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_dP_dT_at_constant_V(virial_a, T, P):
    """
    (dP/dT)_V must equal the analytic result R/V (1 + B/V + C/V^2), which is
    exactly P/T since B and C carry no T dependence in this model.
    """
    V = float(virial_a.V(P, T))
    numeric = d1(lambda t: float(virial_a.P(t, V)), T, step=1.0)
    analytic = (R / V) * (1.0 + virial_a.B / V + virial_a.C / V**2)
    assert rel_err(numeric, analytic) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_isothermal_compressibility_is_positive(virial_a, T, P):
    """
    Mechanical stability requires (dV/dP)_T < 0, i.e. a positive isothermal
    compressibility. A violation would mean V(P, T) has jumped branches.
    """
    dV_dP = d1(lambda p: float(virial_a.V(p, T)), P, step=P * 1.0e-4)
    assert dV_dP < 0.0
    kappa_T = -dV_dP / float(virial_a.V(P, T))
    assert kappa_T > 0.0


@pytest.mark.parametrize("T", T_GRID)
def test_V_is_monotone_and_continuous_in_P(virial_a, T):
    """
    V(P, T) must decrease smoothly with pressure over three decades.
    ``Virial.V`` selects the largest real positive root of the cubic. If that
    selection ever picked a different branch the sweep would show a jump,
    which would silently corrupt every quantity derived from VdPint.
    """
    Ps = np.logspace(4.0, 7.0, 60)
    Vs = np.array([float(virial_a.V(p, T)) for p in Ps])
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
def test_PdVint_matches_quadrature(virial_a, T):
    """The analytic integral of P dV must agree with numerical quadrature of P."""
    V0, Vf = 1.0e-2, 2.0e-4
    numeric, _ = quad(lambda v: float(virial_a.P(T, v)), V0, Vf, limit=200)
    assert rel_err(float(virial_a.PdVint(T, V0, Vf)), numeric) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
def test_VdPint_matches_quadrature(virial_a, T):
    """The integral of V dP must agree with numerical quadrature of V(P, T)."""
    Pa, Pb = 1.0e5, 5.0e6
    numeric, _ = quad(lambda p: float(virial_a.V(p, T)), Pa, Pb, limit=200)
    assert rel_err(float(virial_a.VdPint(T, Pa, Pb)), numeric) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("Vf", [3.0e-4, 1.0e-3, 5.0e-3])
def test_PdVint_differentiates_back_to_P(virial_a, T, Vf):
    """d/dVf of the integral of P dV must return P(T, Vf) (fundamental theorem)."""
    V0 = 1.0e-2
    numeric = d1(lambda v: float(virial_a.PdVint(T, V0, v)), Vf, step=Vf * 1.0e-4)
    assert rel_err(numeric, float(virial_a.P(T, Vf))) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("Pf", P_GRID)
def test_VdPint_differentiates_back_to_V(virial_a, T, Pf):
    """
    d/dPf of the integral of V dP must return V(Pf, T). VdPint is implemented
    by integration by parts against PdVint rather than as an independent
    closed form, so this pins that construction to the volume the EOS
    actually reports.
    """
    Pa = 1.0e5
    numeric = d1(lambda p: float(virial_a.VdPint(T, Pa, p)), Pf, step=Pf * 1.0e-4)
    assert rel_err(numeric, float(virial_a.V(Pf, T))) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
def test_integration_by_parts_identity(virial_a, T):
    """
    The two work integrals must satisfy the Legendre identity

        integral(V dP) + integral(P dV) = [P V]

    taken between the same pair of states.
    """
    Pa, Pb = 2.0e5, 3.0e6
    Va, Vb = float(virial_a.V(Pa, T)), float(virial_a.V(Pb, T))
    lhs = float(virial_a.VdPint(T, Pa, Pb)) + float(virial_a.PdVint(T, Va, Vb))
    rhs = Pb * Vb - Pa * Va
    assert rel_err(lhs, rhs) < 1.0e-12


@pytest.mark.parametrize("T", T_GRID)
def test_work_integrals_are_path_additive(virial_a, T):
    """
    Both integrals must vanish on a null path, reverse sign under exchange of
    limits, and be additive across a split path.
    """
    V0, Vm, Vf = 1.0e-2, 1.0e-3, 2.0e-4
    assert abs(float(virial_a.PdVint(T, V0, V0))) < 1.0e-12
    assert rel_err(float(virial_a.PdVint(T, V0, Vf)),
                   -float(virial_a.PdVint(T, Vf, V0))) < 1.0e-12
    split = float(virial_a.PdVint(T, V0, Vm)) + float(virial_a.PdVint(T, Vm, Vf))
    assert rel_err(split, float(virial_a.PdVint(T, V0, Vf))) < 1.0e-12

    Pa, Pm, Pb = 1.0e5, 8.0e5, 5.0e6
    assert abs(float(virial_a.VdPint(T, Pa, Pa))) < 1.0e-9
    assert rel_err(float(virial_a.VdPint(T, Pa, Pb)),
                   -float(virial_a.VdPint(T, Pb, Pa))) < 1.0e-12
    split = float(virial_a.VdPint(T, Pa, Pm)) + float(virial_a.VdPint(T, Pm, Pb))
    assert rel_err(split, float(virial_a.VdPint(T, Pa, Pb))) < 1.0e-12


# ---------------------------------------------------------------------------
# Maxwell relations and the T-independent-coefficient limiting case
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("V", [3.0e-4, 1.0e-3, 5.0e-3])
def test_maxwell_dS_dV_equals_dP_dT(virial_a, T, V):
    """
    Helmholtz Maxwell relation: (dS/dV)_T = (dP/dT)_V.

    The isothermal entropy change relative to a reference volume is recovered
    from the model's own work integral,

        S(T, V) - S(T, V_ref) = d/dT integral_{V_ref}^{V} P dV,

    since A = U - TS and (dA/dT)_V = -S. Differentiating that with respect to
    V must reproduce (dP/dT)_V, a genuine cross-check of PdVint against P.
    """
    V_ref = 1.0e-2

    def entropy_change(v: float) -> float:
        return d1(lambda t: float(virial_a.PdVint(t, V_ref, v)), T, step=1.0)

    lhs = d1(entropy_change, V, step=V * 1.0e-4, rtol=NESTED_RTOL)
    rhs = (R / V) * (1.0 + virial_a.B / V + virial_a.C / V**2)
    assert rel_err(lhs, rhs) < 1.0e-5


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("V", [3.0e-4, 1.0e-3, 5.0e-3])
def test_internal_pressure_vanishes(virial_a, T, V):
    """
    (dU/dV)_T = T (dP/dT)_V - P must be identically zero for this model:
    P is exactly linear in T (B, C carry no T dependence), so T dP/dT
    reproduces P term-by-term and the two cancel. This is specific to the
    T-independent-coefficient truncation implemented here -- see the module
    docstring.
    """
    dP_dT = d1(lambda t: float(virial_a.P(t, V)), T, step=1.0)
    P = float(virial_a.P(T, V))
    internal_pressure = T * dP_dT - P
    assert abs(internal_pressure) / P < 1.0e-6


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("V", [1.0e-3, 5.0e-3])
def test_energy_along_isotherm_is_independent_of_volume(virial_a, T, V):
    """
    Along an isotherm, dU = T dS - P dV, so

        U(T, V) - U(T, V_ref) = T * [S(T, V) - S(T, V_ref)] - integral(P dV)

    must vanish for every V, since the internal pressure vanishes identically
    (see ``test_internal_pressure_vanishes``).
    """
    V_ref = 1.0e-2
    delta_S = d1(lambda t: float(virial_a.PdVint(t, V_ref, V)), T, step=1.0)
    delta_U = T * delta_S - float(virial_a.PdVint(T, V_ref, V))
    scale = abs(float(virial_a.PdVint(T, V_ref, V)))
    assert abs(delta_U) / scale < 1.0e-5


# ---------------------------------------------------------------------------
# Limiting cases and virial coefficients
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_ideal_gas_limit(virial_ideal, T, P):
    """With B = C = 0 the EOS must reduce to PV = RT and Z = 1."""
    V = float(virial_ideal.V(P, T))
    assert rel_err(V, R * T / P) < 1.0e-9
    assert rel_err(float(virial_ideal.Z(T, V)), 1.0) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
def test_ideal_gas_work_integrals(virial_ideal, T):
    """With B = C = 0 both work integrals must reduce to RT ln(V2/V1) and RT ln(P2/P1)."""
    V0, Vf = 1.0e-2, 1.0e-3
    assert rel_err(float(virial_ideal.PdVint(T, V0, Vf)),
                   R * T * np.log(Vf / V0)) < 1.0e-9
    Pa, Pb = 1.0e5, 1.0e6
    assert rel_err(float(virial_ideal.VdPint(T, Pa, Pb)),
                   R * T * np.log(Pb / Pa)) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
def test_compressibility_factor_approaches_unity_at_low_density(virial_a, T):
    """Z -> 1 as V -> infinity, monotonically in the low-density regime."""
    Vs = np.array([1.0e-1, 1.0, 1.0e1, 1.0e2])
    Zs = np.array([float(virial_a.Z(T, v)) for v in Vs])
    assert np.all(np.abs(Zs - 1.0) < 1.0e-2)
    assert abs(Zs[-1] - 1.0) < abs(Zs[0] - 1.0)


@pytest.mark.parametrize("T", T_GRID)
def test_second_and_third_virial_coefficients_are_recovered_exactly(virial_a, T):
    """
    Because Z - 1 = B/V + C/V^2 holds exactly for this model (not merely as
    V -> infinity), B and C can be recovered from two densities without the
    extrapolation the cubic EOS need to cancel a truncated higher-order term:

        g(rho) = (Z - 1) / rho = B + C * rho  (exactly, for any rho)

    so B = 2 g(5) - g(10) and C = [g(10) - g(5)] / 5 both hold to near
    machine precision.
    """
    def g(rho: float) -> float:
        return (float(virial_a.Z(T, 1.0 / rho)) - 1.0) / rho

    g5, g10 = g(5.0), g(10.0)
    B_numeric = 2.0 * g5 - g10
    C_numeric = (g10 - g5) / 5.0
    assert rel_err(B_numeric, virial_a.B) < 1.0e-9
    # C is a small difference of two close g values divided by 5, which
    # amplifies floating-point roundoff relative to B; empirically this stays
    # within a few 1e-9, an order of magnitude below the 1e-7 asserted here.
    assert rel_err(C_numeric, virial_a.C) < 1.0e-7


# ---------------------------------------------------------------------------
# Domain validation and finiteness
# ---------------------------------------------------------------------------


def test_eos_rejects_non_positive_volume(virial_a):
    """P(T, V) and PdVint must raise for V <= 0 rather than returning a NaN or complex value."""
    with pytest.raises(ValueError):
        virial_a.P(300.0, 0.0)
    with pytest.raises(ValueError):
        virial_a.P(300.0, -1.0e-6)
    with pytest.raises(ValueError):
        virial_a.PdVint(300.0, 0.0, 1.0e-3)
    with pytest.raises(ValueError):
        virial_a.PdVint(300.0, 1.0e-3, -1.0e-6)


def test_eos_rejects_non_positive_pressure(virial_a):
    """V(P, T) must raise for P <= 0 rather than returning a spurious root."""
    with pytest.raises(ValueError):
        virial_a.V(0.0, 300.0)
    with pytest.raises(ValueError):
        virial_a.V(-1.0e5, 300.0)


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_eos_stays_finite_over_a_wide_PT_grid(virial_a, P, T):
    """No NaN or infinity may appear anywhere in the modeled P-T domain."""
    V = float(virial_a.V(P, T))
    assert np.isfinite(V) and V > 0.0
    assert np.isfinite(float(virial_a.Z(T, V)))
    assert np.isfinite(float(virial_a.VdPint(T, 1.0e5, P)))


@pytest.mark.parametrize("T", T_GRID)
def test_evaluations_are_deterministic(virial_a, T):
    """
    Repeated evaluation must be bit-identical. ``Virial.V`` selects a root
    from ``np.roots``, so any instability in root ordering would surface here.
    """
    P = 1.0e6
    assert float(virial_a.V(P, T)) == float(virial_a.V(P, T))
    assert float(virial_a.P(T, 1.0e-3)) == float(virial_a.P(T, 1.0e-3))
