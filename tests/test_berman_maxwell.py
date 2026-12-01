"""
Thermodynamic consistency of the Berman (1988) polynomial volume model.

This equation of state is a truncated Taylor expansion of V about a reference
state rather than a finite-strain law, so the properties worth pinning are
different from those of :class:`BirchMurnaghan3rd`. There is no bulk modulus to
recover and no cubic to invert; instead the model is exactly integrable, which
is the whole reason the Berman-style mineral databases use it. The tests below
therefore concentrate on three things:

* the work integrals really are the antiderivatives they claim to be, since
  ``VdPint`` is what the standard-state chemical potential is built from;
* ``V`` and ``P`` invert each other on the branch through the reference
  pressure, and ``P`` refuses to answer off it, since with ``v2`` non-zero the
  volume polynomial turns over and the inverse is otherwise two-valued;
* the temperature dependence is the one the volume expansion states, since it
  is what supplies the entropy's pressure term.

Pressures are quoted over the applet's own window, 1 bar to 20 kbar, plus a
decade beyond it.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from model.thermo.eos.berman import BermanVolume
from tests.conftest import T_GRID, d1, rel_err

# 1 bar to 200 kbar in Pa. The upper end is an order of magnitude past anything
# the applet plots and still well below the turning point of ``berman_a``.
P_BERMAN = (1.0e5, 1.0e7, 1.0e8, 5.0e8, 2.0e9, 2.0e10)


# ---------------------------------------------------------------------------
# The reference state and the parameter conversion
# ---------------------------------------------------------------------------


def test_reference_state_recovers_V0(berman_a):
    """At the reference (P, T) the bracket is exactly 1 and V must equal V0."""
    assert float(berman_a.V(berman_a.P0, berman_a.T0)) == berman_a.V0


def test_from_berman_units_converts_by_the_definition_of_the_bar(berman_a):
    """
    A volume of 1 J/bar is 1e-5 m^3, a compressibility of 1/bar is 1e-5 /Pa,
    and a quadratic coefficient in 1/bar^2 is 1e-10 /Pa^2. Nothing else about
    the model changes, so the converted instance must reproduce the volume the
    published coefficients describe, in SI.
    """
    native = BermanVolume.from_berman_units(1.35533, -7.91e-07, 1.351e-12,
                                            2.9464e-05, 8.8633e-09)
    assert rel_err(native.V0, 1.35533e-5) < 1.0e-15
    assert rel_err(native.v1, -7.91e-12) < 1.0e-15
    assert rel_err(native.v2, 1.351e-22) < 1.0e-15
    assert native.v3 == 2.9464e-05
    assert native.v4 == 8.8633e-09
    assert native.P0 == 1.0e5
    # 20 kbar, 2000 K, evaluated straight from the published polynomial in bar.
    dP, dT = 20000.0 - 1.0, 2000.0 - 298.15
    expected = 1.35533e-5 * (1.0 - 7.91e-07 * dP + 1.351e-12 * dP**2
                             + 2.9464e-05 * dT + 8.8633e-09 * dT**2)
    assert rel_err(float(berman_a.V(2.0e9, 2000.0)), expected) < 1.0e-12


# ---------------------------------------------------------------------------
# Consistency of P(T, V) and V(P, T)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_BERMAN)
def test_P_and_V_are_mutual_inverses(berman_a, T, P):
    """V(P(T, V), T) must recover V; the inversion is closed form, so exactly."""
    V = float(berman_a.V(P, T))
    assert rel_err(float(berman_a.P(T, V)), P) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_BERMAN)
def test_P_and_V_invert_on_the_linear_branch(berman_b, T, P):
    """
    With v2 = 0 the inversion takes its other branch -- a division rather than
    a quadratic -- and must be exact.
    """
    V = float(berman_b.V(P, T))
    assert rel_err(float(berman_b.P(T, V)), P) < 1.0e-12


@pytest.mark.parametrize("T", T_GRID)
def test_V_decreases_with_pressure_below_the_turning_point(berman_a, T):
    """
    A compressible solid has v1 < 0, so V must fall with P everywhere on the
    reference branch. A rise would mean the model had been pushed past the
    turning point, where its inverse stops being single-valued.
    """
    turning_point = berman_a.P0 - berman_a.v1 / (2.0 * berman_a.v2)
    Ps = np.linspace(berman_a.P0, 0.9 * turning_point, 50)
    Vs = np.array([float(berman_a.V(p, T)) for p in Ps])
    assert np.all(np.diff(Vs) < 0.0)


def test_P_refuses_a_volume_past_the_turning_point(berman_a):
    """
    Past the turning point the same volume is reached at two pressures, one on
    each branch. The reference branch is the physical one, so a volume that
    only exists beyond the turn has to be rejected rather than silently
    answered from the wrong branch.
    """
    turning_point = berman_a.P0 - berman_a.v1 / (2.0 * berman_a.v2)
    V_turn = float(berman_a.V(turning_point, berman_a.T0))
    with pytest.raises(ValueError):
        berman_a.P(berman_a.T0, 0.5 * V_turn)


def test_P_stays_on_the_reference_branch(berman_a):
    """
    A volume attainable on both branches must come back as the pressure on the
    reference one. The mirror pressure is a valid root of the same quadratic,
    so this is the check that the root selection, not the algebra, is right.
    """
    turning_point = berman_a.P0 - berman_a.v1 / (2.0 * berman_a.v2)
    P_beyond = turning_point + 0.5 * (turning_point - berman_a.P0)
    V = float(berman_a.V(P_beyond, berman_a.T0))
    P_recovered = float(berman_a.P(berman_a.T0, V))
    assert P_recovered < turning_point
    assert rel_err(float(berman_a.V(P_recovered, berman_a.T0)), V) < 1.0e-9


def test_P_is_undefined_without_pressure_dependence(berman_incompressible):
    """
    With v1 = v2 = 0 the volume carries no pressure information at all, so the
    inversion has to raise rather than return an arbitrary pressure.
    """
    V = float(berman_incompressible.V(1.0e9, 1000.0))
    with pytest.raises(ValueError, match="independent of pressure"):
        berman_incompressible.P(1000.0, V)


@pytest.mark.parametrize("T", T_GRID)
def test_V_is_independent_of_P_when_incompressible(berman_incompressible, T):
    """The nine incompressible components of the applet must keep working."""
    values = [float(berman_incompressible.V(P, T)) for P in P_BERMAN]
    assert max(values) == min(values)


def test_P_rejects_a_non_positive_volume(berman_a):
    """A molar volume of zero or less is not a state, and is refused."""
    with pytest.raises(ValueError, match="positive"):
        berman_a.P(1000.0, -1.0e-5)


def test_constructor_rejects_a_non_positive_reference_volume():
    """V0 <= 0 makes every volume the model reports meaningless."""
    with pytest.raises(ValueError):
        BermanVolume(0.0, -1.0e-11, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# The work integrals as antiderivatives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("Pf", P_BERMAN[1:])
def test_VdPint_matches_quadrature(berman_a, T, Pf):
    """
    The closed-form cubic must reproduce a numerical integral of V dP. This is
    the term that carries the pressure dependence of the chemical potential,
    so an error here would move every phase boundary.
    """
    P0 = 1.0e5
    numeric, _ = quad(lambda p: float(berman_a.V(p, T)), P0, Pf,
                      epsabs=1.0e-12, epsrel=1.0e-12, limit=200)
    assert rel_err(float(berman_a.VdPint(T, P0, Pf)), numeric) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_BERMAN)
def test_dVdPint_dP_is_V(berman_a, T, P):
    """d/dP of the integral must return the integrand it was built from."""
    derivative = d1(lambda p: float(berman_a.VdPint(T, 1.0e5, p)), P, step=P * 1.0e-4)
    assert rel_err(derivative, float(berman_a.V(P, T))) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
def test_VdPint_vanishes_and_reverses(berman_a, T):
    """
    An integral over a degenerate interval is zero, and reversing the limits
    negates it. Both follow from the antiderivative form and are what let the
    component layer compose the integral over sub-intervals.
    """
    assert berman_a.VdPint(T, 5.0e8, 5.0e8) == 0.0
    forward = float(berman_a.VdPint(T, 1.0e5, 2.0e9))
    assert rel_err(float(berman_a.VdPint(T, 2.0e9, 1.0e5)), -forward) < 1.0e-14
    split = (float(berman_a.VdPint(T, 1.0e5, 5.0e8))
             + float(berman_a.VdPint(T, 5.0e8, 2.0e9)))
    assert rel_err(split, forward) < 1.0e-12


@pytest.mark.parametrize("T", T_GRID)
def test_VdPint_is_exact_for_the_incompressible_case(berman_incompressible, T):
    """With V constant in P the integral collapses to V * dP, exactly."""
    P0, Pf = 1.0e5, 2.0e9
    V = float(berman_incompressible.V(P0, T))
    assert rel_err(float(berman_incompressible.VdPint(T, P0, Pf)),
                   V * (Pf - P0)) < 1.0e-14


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("Pf", P_BERMAN[1:])
def test_PdVint_matches_quadrature(berman_a, T, Pf):
    """
    The by-parts result for the P dV work must agree with integrating P over
    the same span of volume.
    """
    V0 = float(berman_a.V(1.0e5, T))
    Vf = float(berman_a.V(Pf, T))
    numeric, _ = quad(lambda v: float(berman_a.P(T, v)), V0, Vf,
                      epsabs=1.0e-12, epsrel=1.0e-12, limit=200)
    assert rel_err(float(berman_a.PdVint(T, V0, Vf)), numeric) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("Pf", P_BERMAN[1:])
def test_the_two_work_integrals_are_conjugate(berman_a, T, Pf):
    """
    Integration by parts: the P dV and V dP work over the same path must sum
    to the change in the PV product. This is the identity ``PdVint`` is
    defined by, checked against volumes obtained independently through ``V``.
    """
    P0 = 1.0e5
    V0, Vf = float(berman_a.V(P0, T)), float(berman_a.V(Pf, T))
    total = float(berman_a.PdVint(T, V0, Vf)) + float(berman_a.VdPint(T, P0, Pf))
    assert rel_err(total, Pf * Vf - P0 * V0) < 1.0e-9


# ---------------------------------------------------------------------------
# Temperature dependence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_BERMAN)
def test_dV_dT_is_the_stated_polynomial(berman_a, T, P):
    """
    (dV/dT)_P must equal V0 * (v3 + 2*v4*(T - T0)), independent of pressure.
    The volume expansion is separable in P and T by construction, and the
    entropy's pressure term is this derivative integrated over P.
    """
    numeric = d1(lambda t: float(berman_a.V(P, t)), T, step=T * 1.0e-4)
    analytic = berman_a.V0 * (berman_a.v3 + 2.0 * berman_a.v4 * (T - berman_a.T0))
    assert rel_err(numeric, analytic) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("Pf", P_BERMAN[1:])
def test_dVdPint_dT_is_the_integral_of_dV_dT(berman_a, T, Pf):
    """
    d/dT of the pressure integral must equal the integral of (dV/dT)_P, which
    for this model is V0*(v3 + 2*v4*dT)*(P - P0). This is exactly the term the
    Java applet writes into its entropy as ``-v0*(v3 + 2*v4*(T-Tr))*(P-Pr)``,
    and the sign of the entropy's pressure dependence rests on it.
    """
    P0 = 1.0e5
    numeric = d1(lambda t: float(berman_a.VdPint(t, P0, Pf)), T, step=T * 1.0e-4)
    analytic = (berman_a.V0 * (berman_a.v3 + 2.0 * berman_a.v4 * (T - berman_a.T0))
                * (Pf - P0))
    assert rel_err(numeric, analytic) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
def test_Z_is_the_compressibility_factor(berman_a, T):
    """
    Z is reported only for interface completeness, but it must still be
    PV/(RT) built from this model's own P.
    """
    from scipy.constants import R
    V = float(berman_a.V(1.0e9, T))
    P = float(berman_a.P(T, V))
    assert rel_err(float(berman_a.Z(T, V)), P * V / (R * T)) < 1.0e-12


def test_P_is_undefined_where_the_branches_meet(berman_a):
    """
    Exactly at the turning point the two branches coincide, so neither is the
    reference branch and the inversion has nothing to choose. This is the
    boundary of the domain the branch selection above is defined on.
    """
    turning_point = berman_a.P0 - berman_a.v1 / (2.0 * berman_a.v2)
    V_turn = float(berman_a.V(turning_point, berman_a.T0))
    with pytest.raises(ValueError, match="turning point"):
        berman_a.P(berman_a.T0, V_turn)


def test_P_is_undefined_when_the_reference_state_is_the_turning_point():
    """
    With v1 = 0 but v2 non-zero the volume is stationary in pressure at the
    reference state itself, so it rises on both sides and every volume it takes
    belongs to two pressures. No branch is distinguished, and the inversion has
    to say so rather than pick one.
    """
    model = BermanVolume(1.0e-5, 0.0, 1.0e-22, 1.0e-5, 0.0)
    with pytest.raises(ValueError, match="stationary in pressure"):
        model.P(300.0, float(model.V(1.0e9, 300.0)))


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("Pf", P_BERMAN)
def test_closed_form_dVdPint_dT_matches_the_numerical_default(berman_a, T, Pf):
    """
    The closed-form override must agree with the base class's numerical
    derivative of VdPint, since the override is only a faster route to the same
    number and entropy must not depend on which route was taken. At Pf = P0 both
    must be exactly zero.
    """
    from model.thermo.eos.eos import eos
    P0 = berman_a.P0
    analytic = berman_a.dVdPint_dT(T, P0, Pf)
    numeric = eos.dVdPint_dT(berman_a, T, P0, Pf)
    if Pf == P0:
        assert analytic == 0.0 and numeric == 0.0
    else:
        assert rel_err(analytic, numeric) < 1.0e-8


def test_dVdPint_dT_rejects_non_positive_temperature(berman_a):
    """Entropy at T <= 0 is not a state, so the derivative must refuse it."""
    with pytest.raises(ValueError, match="Temperature must be positive"):
        berman_a.dVdPint_dT(0.0, 1.0e5, 1.0e9)
