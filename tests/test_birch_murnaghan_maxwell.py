"""
Thermodynamic consistency of the third-order Birch-Murnaghan EOS.

Unlike van der Waals, this EOS is purely isothermal: V0, K0 and K0p are fixed
at a reference state and P depends only on V. T is still accepted throughout
the interface (see `BirchMurnaghan3rd`'s docstring), so the tests here check
both that P and V remain mutually consistent and that T genuinely plays no
role, rather than checking a Helmholtz Maxwell relation that would be trivial
(0 = 0) for a model with no T-dependence.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from tests.conftest import T_GRID, d1, rel_err


# ---------------------------------------------------------------------------
# Consistency of P(T, V) and V(P, T)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 1.0e9, 5.0e9, 3.0e10, 1.0e11))
def test_P_and_V_are_mutual_inverses(bm3_a, T, P):
    """V(P(T, V), T) must recover V to high precision via the bracketed root search."""
    V = float(bm3_a.V(P, T))
    assert rel_err(float(bm3_a.P(T, V)), P) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
def test_V_is_monotone_and_continuous_in_P(bm3_a, T):
    """
    V(P, T) must decrease smoothly with pressure. A jump would mean the
    bracketed root search picked a different branch, silently corrupting
    VdPint.
    """
    Ps = np.logspace(5.0, 11.0, 40)
    Vs = np.array([float(bm3_a.V(p, T)) for p in Ps])
    assert np.all(np.isfinite(Vs))
    assert np.all(np.diff(Vs) < 0.0), "V(P, T) is not monotonically decreasing in P"


@pytest.mark.parametrize("T", T_GRID)
def test_reference_state_recovers_V0_and_K0(bm3_a, T):
    """
    P(V0) must vanish, and the bulk modulus K0 = -V dP/dV evaluated at V0 must
    equal the parameter it was constructed with -- this is the literature
    definition of K0.
    """
    assert abs(float(bm3_a.P(T, bm3_a.V0))) < 1.0e-6
    dPdV = d1(lambda v: float(bm3_a.P(T, v)), bm3_a.V0, step=bm3_a.V0 * 1.0e-6)
    K0_recovered = -bm3_a.V0 * dPdV
    assert rel_err(K0_recovered, bm3_a.K0) < 1.0e-6


@pytest.mark.parametrize("V", (1.05e-5, 1.0e-5, 9.0e-6, 7.0e-6))
def test_P_does_not_depend_on_T(bm3_a, V):
    """This EOS is isothermal: P(T, V) must be identical across T at fixed V."""
    values = [float(bm3_a.P(T, V)) for T in T_GRID]
    assert max(values) == min(values)


# ---------------------------------------------------------------------------
# The work integrals as antiderivatives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
def test_PdVint_matches_quadrature(bm3_a, T):
    """The analytic integral of P dV must agree with numerical quadrature of P."""
    Va, Vb = bm3_a.V0, 0.8 * bm3_a.V0
    numeric, _ = quad(lambda v: float(bm3_a.P(T, v)), Va, Vb, limit=200)
    assert rel_err(float(bm3_a.PdVint(T, Va, Vb)), numeric) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
def test_VdPint_matches_quadrature(bm3_a, T):
    """The integral of V dP must agree with numerical quadrature of V(P, T)."""
    Pa, Pb = 1.0e5, 5.0e10
    numeric, _ = quad(lambda p: float(bm3_a.V(p, T)), Pa, Pb, limit=200)
    assert rel_err(float(bm3_a.VdPint(T, Pa, Pb)), numeric) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("Vf", (1.05e-5, 1.0e-5, 9.0e-6))
def test_PdVint_differentiates_back_to_P(bm3_a, T, Vf):
    """d/dVf of the integral of P dV must return P(T, Vf) (fundamental theorem)."""
    Va = bm3_a.V0
    numeric = d1(lambda v: float(bm3_a.PdVint(T, Va, v)), Vf, step=Vf * 1.0e-4)
    assert rel_err(numeric, float(bm3_a.P(T, Vf))) < 1.0e-7


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("Pf", (1.0e5, 1.0e9, 1.0e10))
def test_VdPint_differentiates_back_to_V(bm3_a, T, Pf):
    """
    d/dPf of the integral of V dP must return V(Pf, T). VdPint is implemented
    by integration by parts against PdVint rather than as an independent
    closed form, so this pins that construction to the volume the EOS
    actually reports.
    """
    Pa = 1.0e5
    numeric = d1(lambda p: float(bm3_a.VdPint(T, Pa, p)), Pf, step=max(Pf * 1.0e-4, 1.0))
    assert rel_err(numeric, float(bm3_a.V(Pf, T))) < 1.0e-6


@pytest.mark.parametrize("T", T_GRID)
def test_integration_by_parts_identity(bm3_a, T):
    """
    The two work integrals must satisfy the Legendre identity

        integral(V dP) + integral(P dV) = [P V]

    taken between the same pair of states.
    """
    Pa, Pb = 1.0e5, 3.0e10
    Va, Vb = float(bm3_a.V(Pa, T)), float(bm3_a.V(Pb, T))
    lhs = float(bm3_a.VdPint(T, Pa, Pb)) + float(bm3_a.PdVint(T, Va, Vb))
    rhs = Pb * Vb - Pa * Va
    assert rel_err(lhs, rhs) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
def test_work_integrals_are_path_additive(bm3_a, T):
    """
    Both integrals must vanish on a null path, reverse sign under exchange of
    limits, and be additive across a split path.
    """
    Va, Vm, Vf = bm3_a.V0, 0.95 * bm3_a.V0, 0.8 * bm3_a.V0
    assert abs(float(bm3_a.PdVint(T, Va, Va))) < 1.0e-6
    assert rel_err(float(bm3_a.PdVint(T, Va, Vf)),
                   -float(bm3_a.PdVint(T, Vf, Va))) < 1.0e-12
    split = float(bm3_a.PdVint(T, Va, Vm)) + float(bm3_a.PdVint(T, Vm, Vf))
    assert rel_err(split, float(bm3_a.PdVint(T, Va, Vf))) < 1.0e-9

    Pa, Pm, Pb = 1.0e5, 1.0e9, 1.0e10
    assert abs(float(bm3_a.VdPint(T, Pa, Pa))) < 1.0e-6
    assert rel_err(float(bm3_a.VdPint(T, Pa, Pb)),
                   -float(bm3_a.VdPint(T, Pb, Pa))) < 1.0e-9
    split = float(bm3_a.VdPint(T, Pa, Pm)) + float(bm3_a.VdPint(T, Pm, Pb))
    assert rel_err(split, float(bm3_a.VdPint(T, Pa, Pb))) < 1.0e-9


# ---------------------------------------------------------------------------
# Domain validation and finiteness
# ---------------------------------------------------------------------------


def test_eos_rejects_invalid_parameters():
    """The constructor must reject V0 <= 0 and K0 <= 0."""
    from model.thermo.eos.birch_murnaghan import BirchMurnaghan3rd

    with pytest.raises(ValueError):
        BirchMurnaghan3rd(0.0, 160.0e9, 4.0)
    with pytest.raises(ValueError):
        BirchMurnaghan3rd(-1.0e-5, 160.0e9, 4.0)
    with pytest.raises(ValueError):
        BirchMurnaghan3rd(1.0e-5, 0.0, 4.0)
    with pytest.raises(ValueError):
        BirchMurnaghan3rd(1.0e-5, -160.0e9, 4.0)


def test_eos_rejects_non_positive_volume(bm3_a):
    """P(T, V) and PdVint must raise for V <= 0 rather than returning a NaN or complex value."""
    with pytest.raises(ValueError):
        bm3_a.P(300.0, 0.0)
    with pytest.raises(ValueError):
        bm3_a.P(300.0, -1.0e-6)
    with pytest.raises(ValueError):
        bm3_a.PdVint(300.0, 0.0, bm3_a.V0)
    with pytest.raises(ValueError):
        bm3_a.PdVint(300.0, bm3_a.V0, -1.0e-6)


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 1.0e8, 1.0e9, 1.0e10, 1.0e11))
def test_eos_stays_finite_over_a_wide_PT_grid(bm3_a, P, T):
    """No NaN or infinity may appear anywhere in the modeled P-T domain."""
    V = float(bm3_a.V(P, T))
    assert np.isfinite(V) and V > 0.0
    assert np.isfinite(float(bm3_a.Z(T, V)))
    assert np.isfinite(float(bm3_a.VdPint(T, 1.0e5, P)))


@pytest.mark.parametrize("T", T_GRID)
def test_evaluations_are_deterministic(bm3_a, T):
    """Repeated evaluation must be bit-identical."""
    P = 1.0e9
    assert float(bm3_a.V(P, T)) == float(bm3_a.V(P, T))
    assert float(bm3_a.P(T, bm3_a.V0)) == float(bm3_a.P(T, bm3_a.V0))


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("Pf", (1.0e9, 3.0e10))
def test_dVdPint_dT_is_exactly_zero_and_agrees_with_the_numerical_default(bm3_a, T, Pf):
    """
    The model is isothermal, so the override returns exactly zero. The base
    class's numerical derivative must agree with it to its absolute tolerance,
    which is what shows the override has not hidden a real T dependence.
    """
    from model.thermo.eos.eos import eos
    assert bm3_a.dVdPint_dT(T, 1.0e5, Pf) == 0.0
    assert abs(eos.dVdPint_dT(bm3_a, T, 1.0e5, Pf)) < 1.0e-6
