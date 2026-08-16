"""
Maxwell relations and derivative validity at the phase layer.

``binary_phase.G(X, P, T)`` is the molar Gibbs energy of a binary regular
solution, so its differential is

    dG = -S dT + V dP + (mu_1 - mu_2) dX

with X the mole fraction of component 1 as used in ``G`` itself. The tests fall
into three groups:

* composition derivatives -- dG and d2G must be the first and second derivatives
  of G with respect to X;
* partial molar quantities -- mu1 and mu2 must be the tangent intercepts of G,
  which is what makes the common-tangent construction meaningful, and they must
  satisfy the Euler and Gibbs-Duhem relations;
* the (P, T) Maxwell relations, which must continue to hold at fixed composition.

The mixing model is composition-dependent but pressure- and
temperature-independent in its interaction parameter, so several tests below
assert that the excess entropy vanishes and that the excess volume is zero.
Those are deliberate statements of the model's current scope (see CLAUDE.md);
they are the tests that would have to change first if excess volume or a
temperature-dependent interaction parameter were introduced.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import R

from tests.conftest import (NESTED_RTOL, P0, P_GRID, T0, T_GRID, W_REGULAR,
                            X_GRID, d1, d2, mixed, rel_err)


# ---------------------------------------------------------------------------
# Composition derivatives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 2.0e6))
def test_dG_is_the_composition_derivative_of_G(phase_regular, X, P, T):
    """
    dG(X, P, T) must equal (dG/dX)_{P,T} obtained by differentiating G.

    Every downstream construction -- common tangents, spinodals, the parabolic
    approximation -- assumes this. If the analytic derivative disagrees with the
    function it differentiates, the phase object is not internally consistent,
    whatever convention is intended for X.
    """
    numeric = d1(lambda x: float(phase_regular.G(x, P, T)), X, step=1.0e-4)
    assert rel_err(numeric, float(phase_regular.dG(X, P, T))) < 1.0e-6


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 2.0e6))
def test_d2G_is_the_second_composition_derivative_of_G(phase_regular, X, P, T):
    """
    d2G(X, P, T) must equal (d2G/dX2)_{P,T}.

    The residual is scaled by the ideal term RT / [X(1 - X)] rather than by d2G
    itself. d2G is the difference of that term and 2W, and the two cancel
    wherever the state is near the spinodal -- at X = 0.5, T = 700, just below
    Tc = 722 K, they are 23280 and 24000, leaving -720. Scaling by the cancelled
    result -- or asking the nested derivative to converge relative to it -- would
    demand that a nested numerical second derivative resolve a thirtyfold
    cancellation, and d2G changes sign at the spinodal so the target passes
    through zero outright. Both the convergence target and the residual
    therefore use the ideal term; worst case on that scale is 2e-6.
    """
    scale = R * T / (X * (1.0 - X))
    numeric = d2(lambda x: float(phase_regular.G(x, P, T)), X,
                 step=1.0e-3, atol=1.0e-6 * scale)
    assert abs(numeric - float(phase_regular.d2G(X, P, T))) / scale < 1.0e-3


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_d2G_matches_closed_form(phase_regular, X, T):
    """
    For a regular solution d2G/dX2 = RT / [X(1 - X)] - 2W, independent of P.
    Checking the closed form separately isolates d2G from the accuracy of the
    nested numerical differentiation used above.
    """
    expected = R * T / (X * (1.0 - X)) - 2.0 * W_REGULAR
    assert rel_err(float(phase_regular.d2G(X, 1.0e5, T)), expected) < 1.0e-12
    assert rel_err(float(phase_regular.d2G(X, 5.0e6, T)),
                   float(phase_regular.d2G(X, 1.0e5, T))) < 1.0e-12


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_dG_mixed_is_the_derivative_of_the_mixing_only_G(phase_regular, X, T):
    """
    dG_mixed must be the composition derivative of the mixing-only Gibbs energy

        G_mix(X, T) = RT [X ln X + (1 - X) ln(1 - X)] + W X (1 - X)

    i.e. G with both standard-state chemical potentials dropped.

    Both the convergence target and the residual are scaled by RT + W, the
    energy scale of the two terms making up G_mix, rather than by dG_mixed
    itself. Both terms of dG_mixed vanish at X = 0.5 by symmetry, so dG_mixed is
    exactly zero there: a relative comparison against it reports a full unit of
    error for any nonzero estimate however small, and a relative convergence
    target is outright unsatisfiable. Worst case on the energy scale is 1e-11.
    """
    scale = R * T + W_REGULAR

    def G_mix(x: float) -> float:
        return (R * T * (x * np.log(x) + (1.0 - x) * np.log(1.0 - x))
                + W_REGULAR * x * (1.0 - x))

    numeric = d1(G_mix, X, step=1.0e-4, atol=1.0e-9 * scale)
    residual = abs(numeric - float(phase_regular.dG_mixed(X, 1.0e5, T)))
    assert residual / scale < 1.0e-6


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_dG_and_dG_mixed_differ_only_by_the_standard_state_term(phase_regular, X, T):
    """
    dG and dG_mixed are documented to differ only by the standard-state
    chemical potential difference, which is independent of X. The difference
    must therefore be constant across composition.
    """
    P = 1.0e5
    offsets = [float(phase_regular.dG(x, P, T)) - float(phase_regular.dG_mixed(x, P, T))
               for x in X_GRID]
    assert np.allclose(offsets, offsets[0], rtol=1.0e-12, atol=1.0e-9)


@pytest.mark.parametrize("T", T_GRID)
def test_G_is_symmetric_for_identical_endmembers(phase_symmetric, T):
    """
    When both endmembers are the same component, G(X) = G(1 - X) exactly.
    This isolates composition bookkeeping from the standard-state values.
    """
    P = 1.0e5
    for X in X_GRID:
        assert rel_err(float(phase_symmetric.G(X, P, T)),
                       float(phase_symmetric.G(1.0 - X, P, T))) < 1.0e-12


@pytest.mark.parametrize("T", T_GRID)
def test_dG_is_antisymmetric_for_identical_endmembers(phase_symmetric, T):
    """
    G(X) = G(1 - X) implies dG(X) = -dG(1 - X), and in particular dG(0.5) = 0.
    """
    P = 1.0e5
    for X in X_GRID:
        assert rel_err(float(phase_symmetric.dG(X, P, T)),
                       -float(phase_symmetric.dG(1.0 - X, P, T))) < 1.0e-10
    assert abs(float(phase_symmetric.dG(0.5, P, T))) < 1.0e-9


# ---------------------------------------------------------------------------
# Partial molar quantities: Euler, Gibbs-Duhem, tangent intercepts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 2.0e6))
def test_partial_molar_potentials_are_tangent_intercepts(phase_regular, X, P, T):
    """
    The partial molar Gibbs energies must be the intercepts of the tangent to
    G(X) at X:

        mu_1 = G + (1 - X) (dG/dX)      (intercept at X = 1)
        mu_2 = G - X (dG/dX)            (intercept at X = 0)

    The common-tangent construction is exactly the statement that two phases
    share these intercepts, so this property is what makes mu1 and mu2 usable
    by the equilibrium solver at all.
    """
    G = float(phase_regular.G(X, P, T))
    slope = d1(lambda x: float(phase_regular.G(x, P, T)), X, step=1.0e-4)
    assert rel_err(float(phase_regular.mu1(X, P, T)), G + (1.0 - X) * slope) < 1.0e-6
    assert rel_err(float(phase_regular.mu2(X, P, T)), G - X * slope) < 1.0e-6


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 2.0e6))
def test_euler_relation(phase_regular, X, P, T):
    """
    Euler's theorem for the first-order homogeneous Gibbs energy:

        G = X mu_1 + (1 - X) mu_2

    with X the mole fraction of component 1, matching the convention in ``G``.
    """
    combination = (X * float(phase_regular.mu1(X, P, T))
                   + (1.0 - X) * float(phase_regular.mu2(X, P, T)))
    assert rel_err(float(phase_regular.G(X, P, T)), combination) < 1.0e-10


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 2.0e6))
def test_gibbs_duhem(phase_regular, X, P, T):
    """
    Gibbs-Duhem at constant P and T:

        X (dmu_1/dX) + (1 - X) (dmu_2/dX) = 0

    The two partial molar potentials cannot vary independently; this is the
    constraint that guarantees the tangent construction is well posed.
    """
    dmu1 = d1(lambda x: float(phase_regular.mu1(x, P, T)), X, step=1.0e-4)
    dmu2 = d1(lambda x: float(phase_regular.mu2(x, P, T)), X, step=1.0e-4)
    residual = X * dmu1 + (1.0 - X) * dmu2
    scale = max(abs(X * dmu1), abs((1.0 - X) * dmu2), 1.0)
    assert abs(residual) / scale < 1.0e-6


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 2.0e6))
def test_chemical_potential_difference_equals_dG(phase_regular, X, P, T):
    """
    mu_1 - mu_2 = (dG/dX)_{P,T}: the driving force for exchanging one component
    for the other is the slope of the Gibbs energy curve.
    """
    difference = float(phase_regular.mu1(X, P, T)) - float(phase_regular.mu2(X, P, T))
    assert rel_err(difference, float(phase_regular.dG(X, P, T))) < 1.0e-8


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 2.0e6))
def test_partial_molar_potentials_reduce_to_endmembers(phase_ideal, comp_a, comp_b, P, T):
    """
    As X -> 1 the solution becomes pure component 1, so mu_1 -> mu_1_standard;
    as X -> 0 it becomes pure component 2, so mu_2 -> mu_2_standard. For an
    ideal solution the approach is logarithmic, hence the loose tolerance.
    """
    assert rel_err(float(phase_ideal.mu1(1.0 - 1.0e-9, P, T)),
                   float(comp_a.mu(P, T))) < 1.0e-6
    assert rel_err(float(phase_ideal.mu2(1.0e-9, P, T)),
                   float(comp_b.mu(P, T))) < 1.0e-6


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_partial_molar_volumes_from_dmu_dP(phase_regular, vdw_a, vdw_b, X, T):
    """
    (dmu_i/dP)_{T,X} = V_i, the partial molar volume.

    The current model mixes volume ideally and gives the interaction parameter
    no pressure dependence, so the partial molar volumes must be exactly the
    pure endmember volumes.
    """
    P = 1.0e6
    dmu1_dP = d1(lambda p: float(phase_regular.mu1(X, p, T)), P, step=P * 1.0e-4)
    dmu2_dP = d1(lambda p: float(phase_regular.mu2(X, p, T)), P, step=P * 1.0e-4)
    assert rel_err(dmu1_dP, float(vdw_a.V(P, T))) < 1.0e-6
    assert rel_err(dmu2_dP, float(vdw_b.V(P, T))) < 1.0e-6


# ---------------------------------------------------------------------------
# (P, T) Maxwell relations at fixed composition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 2.0e6))
def test_dG_dP_equals_phase_volume(phase_regular, X, P, T):
    """
    (dG/dP)_{T,X} = V.

    Because the mixing terms carry no pressure dependence this must reproduce
    ``binary_phase.V``, which mixes the endmember volumes linearly. A future
    excess-volume model would have to change both sides together.
    """
    numeric = d1(lambda p: float(phase_regular.G(X, p, T)), P, step=P * 1.0e-4)
    assert rel_err(numeric, float(phase_regular.V(X, P, T))) < 1.0e-6


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_Cp_from_second_temperature_derivative_of_G(phase_regular, X, T):
    """
    -T (d2G/dT2)_{P,X} = Cp.

    Evaluated at the reference pressure this must reproduce
    ``binary_phase.Cp``. The ideal entropy of mixing is linear in T and the
    interaction parameter is T-independent, so neither contributes to Cp -- this
    test is what enforces that the Gibbs energy and the heat capacity of the
    phase describe the same material.
    """
    numeric = -T * d2(lambda t: float(phase_regular.G(X, P0, t)), T, step=1.0)
    assert rel_err(numeric, float(phase_regular.Cp(X, T))) < 1.0e-4


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 2.0e6))
def test_maxwell_dS_dP_equals_minus_dV_dT_for_the_phase(phase_regular, X, P, T):
    """
    (dS/dP)_{T,X} = -(dV/dT)_{P,X} for the solution as a whole.

    S is taken from the phase Gibbs energy; V is taken from ``binary_phase.V``.
    """
    def S(p: float) -> float:
        return -d1(lambda t: float(phase_regular.G(X, p, t)), T, step=1.0)

    # S is itself a numerical derivative, so the outer extrapolation gets the
    # relaxed target -- see NESTED_RTOL.
    dS_dP = d1(S, P, step=P * 1.0e-3, rtol=NESTED_RTOL)
    dV_dT = d1(lambda t: float(phase_regular.V(X, P, t)), T, step=1.0)
    assert rel_err(dS_dP, -dV_dT) < 1.0e-3


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_maxwell_dmu_dT_equals_minus_partial_molar_entropy(phase_regular, X, T):
    """
    Mixed-partial symmetry across composition and temperature:

        d/dT (dG/dX)_{P,T} = d/dX (dG/dT)_{P,X} = -(dS/dX)_{P,T}

    This is the Maxwell relation that couples the composition and thermal
    derivatives, and it is the one a temperature-dependent interaction
    parameter would break first.
    """
    P = 1.0e5

    def G(x: float, t: float) -> float:
        return float(phase_regular.G(x, P, t))

    dXdT = mixed(G, X, T, step_x=1.0e-3, step_y=1.0)
    dTdX = mixed(lambda t, x: G(x, t), T, X, step_x=1.0, step_y=1.0e-3)
    assert rel_err(dXdT, dTdX) < 1.0e-3


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_ideal_entropy_of_mixing(phase_regular, comp_a, comp_b, cp_a, cp_b, X, T):
    """
    At the reference pressure the entropy of the phase must be

        S = X S_1 + (1 - X) S_2 - R [X ln X + (1 - X) ln(1 - X)]

    i.e. the interaction parameter contributes no excess entropy. This is the
    regular-solution assumption stated as a testable proposition.
    """
    S = -d1(lambda t: float(phase_regular.G(X, P0, t)), T, step=1.0)
    S1 = float(comp_a.S0 + cp_a.ent_int(T0, T))
    S2 = float(comp_b.S0 + cp_b.ent_int(T0, T))
    S_mix = -R * (X * np.log(X) + (1.0 - X) * np.log(1.0 - X))
    assert rel_err(S, X * S1 + (1.0 - X) * S2 + S_mix) < 1.0e-6


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_excess_enthalpy_equals_interaction_term(phase_regular, phase_ideal, X, T):
    """
    The excess Gibbs energy of a regular solution is purely enthalpic:

        H_excess = G_excess = W X (1 - X),   S_excess = 0

    H is reconstructed from G and its temperature derivative for both the
    regular and the ideal phase, and the difference must be temperature
    independent.
    """
    def H(phase) -> float:
        G = float(phase.G(X, P0, T))
        S = -d1(lambda t: float(phase.G(X, P0, t)), T, step=1.0)
        return G + T * S

    H_excess = H(phase_regular) - H(phase_ideal)
    assert rel_err(H_excess, W_REGULAR * X * (1.0 - X)) < 1.0e-5

    G_excess = float(phase_regular.G(X, P0, T)) - float(phase_ideal.G(X, P0, T))
    assert rel_err(G_excess, W_REGULAR * X * (1.0 - X)) < 1.0e-12


# ---------------------------------------------------------------------------
# Stability geometry: spinodal, critical point, parabolic approximation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", (300.0, 500.0, 700.0))
def test_spinodal_points_are_the_zeros_of_d2G(phase_regular, T):
    """
    The inflection points bound the spinodal, so d2G must vanish at both.
    """
    P = 1.0e5
    x1 = phase_regular.inflection_point_1(P, T)
    x2 = phase_regular.inflection_point_2(P, T)
    assert x1 is not None and x2 is not None, f"expected a miscibility gap at T={T}"
    assert abs(float(phase_regular.d2G(x1, P, T))) < 1.0e-6 * R * T
    assert abs(float(phase_regular.d2G(x2, P, T))) < 1.0e-6 * R * T
    assert 0.0 < x1 < 0.5 < x2 < 1.0


def test_critical_temperature_of_the_miscibility_gap(phase_regular):
    """
    The two spinodal points merge at X = 0.5 when T = W / (2R). Just above that
    temperature the gap must be reported as closed.
    """
    P = 1.0e5
    Tc = W_REGULAR / (2.0 * R)
    assert phase_regular.inflection_point_1(P, Tc) == pytest.approx(0.5, abs=1.0e-9)
    assert phase_regular.inflection_point_2(P, Tc) == pytest.approx(0.5, abs=1.0e-9)
    assert phase_regular.inflection_point_1(P, Tc * 1.001) is None
    assert not phase_regular.is_one_canyon(P, Tc * 0.999)
    assert phase_regular.is_one_canyon(P, Tc * 1.001)


def test_the_canyon_count_agrees_with_the_spinodals(phase_regular):
    """
    ``is_one_canyon`` and the spinodal accessors answer the same question.

    Wherever there is a single canyon there is no unstable interval and no
    spinodal to report, and wherever there are two both spinodals resolve. The
    two used to disagree in every regime, which is what made
    ``solver._self_tangent`` skip exactly the phases it was written to handle.

    Checked either side of Tc rather than at it: at T = Tc the two spinodals
    coincide at X = 0.5, which is a single degenerate minimum, and
    ``is_one_canyon`` reports one canyon there while the spinodals still resolve.
    """
    P = 1.0e5
    Tc = W_REGULAR / (2.0 * R)
    for T in (0.5 * Tc, 0.9 * Tc, 1.1 * Tc, 2.0 * Tc):
        has_gap = phase_regular.inflection_point_1(P, T) is not None
        assert phase_regular.is_one_canyon(P, T) is not has_gap


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_ideal_solution_is_everywhere_stable(phase_ideal, X, T):
    """
    With W = 0 the Gibbs energy is convex everywhere, so d2G > 0 and no
    spinodal exists.
    """
    P = 1.0e5
    assert float(phase_ideal.d2G(X, P, T)) > 0.0
    assert phase_ideal.inflection_point_1(P, T) is None
    assert phase_ideal.inflection_point_2(P, T) is None


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_parabolic_approximation_reproduces_G_and_its_derivatives(phase_regular, X, T):
    """
    The local parabolic approximation must osculate G to second order: it must
    match the value, slope and curvature at the expansion point.
    """
    P = 1.0e5
    poly = phase_regular.parabolic_approxn_at(X, P, T)
    assert rel_err(float(poly(X)), float(phase_regular.G(X, P, T))) < 1.0e-9
    assert rel_err(float(poly.deriv(1)(X)), float(phase_regular.dG(X, P, T))) < 1.0e-9
    assert rel_err(float(poly.deriv(2)(X)), float(phase_regular.d2G(X, P, T))) < 1.0e-9


@pytest.mark.parametrize("T", (300.0, 500.0, 700.0))
def test_mixing_minima_are_stationary_and_symmetric(phase_regular, T):
    """
    The two mixing-only minima must be genuine stationary points of the
    mixing-only Gibbs energy, must lie outside the spinodal, and must be
    symmetric about X = 0.5 because the ideal and interaction terms are both
    symmetric.
    """
    P = 1.0e5
    x1 = phase_regular.minimum1_mixed(P, T)
    x2 = phase_regular.minimum2_mixed(P, T)
    assert abs(float(phase_regular.dG_mixed(x1, P, T))) < 1.0e-6
    assert abs(float(phase_regular.dG_mixed(x2, P, T))) < 1.0e-6
    assert x1 + x2 == pytest.approx(1.0, abs=1.0e-8)
    assert x1 < phase_regular.inflection_point_1(P, T)
    assert x2 > phase_regular.inflection_point_2(P, T)


def test_mixing_minima_raise_above_the_critical_temperature(phase_regular):
    """
    Above T = W / (2R) there is a single minimum, and the two-minimum accessors
    must say so explicitly rather than returning a silently wrong value.
    """
    P = 1.0e5
    T_above = W_REGULAR / (2.0 * R) * 1.05
    with pytest.raises(ValueError, match="No miscibility gap"):
        phase_regular.minimum1_mixed(P, T_above)
    with pytest.raises(ValueError, match="No miscibility gap"):
        phase_regular.minimum2_mixed(P, T_above)
