"""
Maxwell relations and derivative validity at the phase layer.

``binary_phase.G(X, P, T)`` is the molar Gibbs energy of a binary regular
solution, so its differential is

    dG = -S dT + V dP + (mu_1 - mu_2) dX

with X the mole fraction of component 1 as used in ``G`` itself. The tests fall
into four groups:

* composition derivatives -- dG and d2G must be the first and second derivatives
  of G with respect to X;
* partial molar quantities -- mu1 and mu2 must be the tangent intercepts of G,
  which is what makes the common-tangent construction meaningful, and they must
  satisfy the Euler and Gibbs-Duhem relations;
* the (P, T) Maxwell relations, which must continue to hold at fixed composition;
* the Legendre transforms -- F(T, V, X), H(S, P, X) and U(S, V, X) must be the
  transforms of G they claim to be, expressed in their own natural variables.

The last group deserves a word on what it is really testing. Writing
``H = G + TS`` is easy and proves nothing: the content of a Legendre transform
is not the algebra but the change of variable, that H is a function of S rather
than of a T that happens to sit alongside it. The tests that establish this are
the ones that differentiate each potential with respect to its own natural
variables and demand the conjugate back -- ``(dH/dS)_P = T``, ``(dF/dV)_T = -P``
-- because those hold only when the state was found by inverting the conjugate
relation, and fail for a transform evaluated at the wrong state or with a sign
slip. The algebraic identities are checked too, but they are the weaker claim.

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

# Coarser grids for the Legendre transform tests. Each evaluation of F, H or U
# inverts the equation of state, the entropy, or both, and each of those costs a
# bracketed search over repeated EOS solves; a numerical derivative of one costs
# a dozen such evaluations. These grids keep states that differ in composition
# and temperature while holding the runtime of the group to a few seconds.
X_TRANSFORM = (0.2, 0.63)
T_TRANSFORM = (400.0, 700.0)

# Away from P0, where the pressure integral of the equation of state -- and
# hence the one numerically evaluated term in the entropy -- vanishes
# identically. Tests that run at P0 alone would never exercise it.
P_TRANSFORM = 2.0e6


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
    ``solver.build_tangents`` skip exactly the phases it was written to handle.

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
    x1, x2 = phase_regular.minima_mixed(P, T)
    assert abs(float(phase_regular.dG_mixed(x1, P, T))) < 1.0e-6
    assert abs(float(phase_regular.dG_mixed(x2, P, T))) < 1.0e-6
    assert x1 + x2 == pytest.approx(1.0, abs=1.0e-8)
    assert x1 < phase_regular.inflection_point_1(P, T)
    assert x2 > phase_regular.inflection_point_2(P, T)


def test_mixing_minima_number_one_above_the_critical_temperature(phase_regular):
    """
    Above T = W / (2R) there is a single minimum, and the array must report one
    entry rather than inventing a second one either side of a gap that is gone.

    The mixing curve is symmetric, so that entry is the midpoint exactly.
    """
    P = 1.0e5
    T_above = W_REGULAR / (2.0 * R) * 1.05
    X_mixed = phase_regular.minima_mixed(P, T_above)
    assert len(X_mixed) == 1
    assert float(X_mixed[0]) == pytest.approx(0.5, abs=1.0e-9)


# ---------------------------------------------------------------------------
# Entropy: the variable conjugate to temperature
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (P0, 2.0e6))
def test_S_is_minus_the_temperature_derivative_of_G(phase_regular, X, P, T):
    """
    S(X, P, T) must equal -(dG/dT)_{P,X}.

    The phase computes its entropy in closed form -- endmember standard-state
    entropies from the heat capacity model and the equation of state, plus the
    ideal configurational term -- rather than by differentiating G. That is the
    right way round for accuracy, but it means the entropy is a second,
    independent expression that could disagree with the Gibbs energy it is
    supposed to belong to. Every transform below treats S and T as a conjugate
    pair on the assumption that it does not.

    Checked at P0, where the pressure integral drops out and the entropy is
    exact, and at a pressure where it does not.
    """
    numeric = -d1(lambda t: float(phase_regular.G(X, P, t)), T, step=1.0)
    assert rel_err(float(phase_regular.S(X, P, T)), numeric) < 1.0e-9


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_S_is_closed_form_at_the_reference_pressure(phase_regular, comp_a, comp_b,
                                                    cp_a, cp_b, X, T):
    """
    At P0 the entropy is exact, not merely accurate:

        S = X S_1 + (1 - X) S_2 - R [X ln X + (1 - X) ln(1 - X)]

    with S_i = S0_i + int Cp_i/T dT. The equation of state contributes nothing
    at its own reference pressure, so the only numerically evaluated term in the
    entropy is absent and the remaining arithmetic is closed form. The tolerance
    is accordingly at the level of floating point, not of a converged
    extrapolation -- this is the same statement as
    ``test_ideal_entropy_of_mixing`` makes about G, asserted directly of S.
    """
    S1 = float(comp_a.S0 + cp_a.ent_int(T0, T))
    S2 = float(comp_b.S0 + cp_b.ent_int(T0, T))
    S_mix = -R * (X * np.log(X) + (1.0 - X) * np.log(1.0 - X))
    assert rel_err(float(phase_regular.S(X, P0, T)),
                   X * S1 + (1.0 - X) * S2 + S_mix) < 1.0e-12


@pytest.mark.parametrize("X", X_TRANSFORM)
@pytest.mark.parametrize("T", T_TRANSFORM)
def test_the_interaction_parameter_contributes_no_entropy(phase_regular, phase_ideal, X, T):
    """
    S_excess = 0: the regular and ideal solutions have the same entropy.

    The interaction parameter is temperature independent, so W X (1 - X) is
    pure excess enthalpy. This is the regular-solution assumption again, but
    read off S directly rather than reconstructed from G, and it is the test
    that would fail first if W were ever given a temperature dependence.
    """
    assert rel_err(float(phase_regular.S(X, P_TRANSFORM, T)),
                   float(phase_ideal.S(X, P_TRANSFORM, T))) < 1.0e-12


# ---------------------------------------------------------------------------
# Legendre transforms: the change of variable
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("X", X_TRANSFORM)
@pytest.mark.parametrize("T", T_TRANSFORM)
@pytest.mark.parametrize("P", (P0, P_TRANSFORM))
def test_the_inversions_recover_the_state_they_were_built_from(phase_regular, X, P, T):
    """
    The three inversions must return the state their inputs came from.

    Given the volume and entropy the phase has at (X, P, T), ``P_at_V`` must
    return P, and both ``T_at_S`` and ``T_at_S_V`` must return T. This is the
    change of variable the transforms rest on, tested on its own: if the
    inversion lands on a neighbouring state, every potential below is evaluated
    at the wrong place while still satisfying its algebraic identity, because
    that identity is imposed at whatever state the inversion returned.

    ``T_at_S_V`` is the nested one -- it eliminates pressure at each trial
    temperature -- so it is the one that would drift first.
    """
    V = float(phase_regular.V(X, P, T))
    S = float(phase_regular.S(X, P, T))
    assert rel_err(float(phase_regular.P_at_V(X, V, T)), P) < 1.0e-9
    assert rel_err(float(phase_regular.T_at_S(X, S, P)), T) < 1.0e-9
    assert rel_err(float(phase_regular.T_at_S_V(X, S, V)), T) < 1.0e-9


@pytest.mark.parametrize("X", X_TRANSFORM)
@pytest.mark.parametrize("T", T_TRANSFORM)
@pytest.mark.parametrize("P", (P0, P_TRANSFORM))
def test_the_potentials_are_the_transforms_they_claim_to_be(phase_regular, X, P, T):
    """
    Evaluated at the volume and entropy the phase has at (X, P, T):

        F(T, V, X) = G - P V
        H(S, P, X) = G + T S
        U(S, V, X) = G + T S - P V

    The weaker half of the claim -- that the algebra is right and the signs are
    the conventional ones -- but it is what pins the transforms to G rather than
    to some other potential with the same derivatives.
    """
    G = float(phase_regular.G(X, P, T))
    V = float(phase_regular.V(X, P, T))
    S = float(phase_regular.S(X, P, T))
    assert rel_err(float(phase_regular.F(T, V, X)), G - P * V) < 1.0e-10
    assert rel_err(float(phase_regular.H(S, P, X)), G + T * S) < 1.0e-10
    assert rel_err(float(phase_regular.U(S, V, X)), G + T * S - P * V) < 1.0e-10


@pytest.mark.parametrize("X", X_TRANSFORM)
@pytest.mark.parametrize("T", T_TRANSFORM)
def test_the_four_potentials_agree_with_each_other(phase_regular, X, T):
    """
    The four potentials differ by PV and TS in every combination:

        U = F + T S = H - P V,   G = F + P V = H - T S

    Each is computed from its own natural variables through its own inversion,
    so agreement is not arithmetic bookkeeping: the same physical state has to
    be recovered by three different searches -- pressure from volume,
    temperature from entropy, and the nested pair -- for these to close.
    """
    P = P_TRANSFORM
    G = float(phase_regular.G(X, P, T))
    V = float(phase_regular.V(X, P, T))
    S = float(phase_regular.S(X, P, T))
    F = float(phase_regular.F(T, V, X))
    H = float(phase_regular.H(S, P, X))
    U = float(phase_regular.U(S, V, X))

    assert rel_err(U, F + T * S) < 1.0e-10
    assert rel_err(U, H - P * V) < 1.0e-10
    assert rel_err(G, F + P * V) < 1.0e-10
    assert rel_err(G, H - T * S) < 1.0e-10


# ---------------------------------------------------------------------------
# Legendre transforms: the conjugate variables come back out
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("X", X_TRANSFORM)
@pytest.mark.parametrize("T", T_TRANSFORM)
def test_dF_recovers_the_pressure_and_the_entropy(phase_regular, X, T):
    """
    dF = -S dT - P dV at fixed composition, so

        -(dF/dV)_{T,X} = P     and     -(dF/dT)_{V,X} = S.

    This is the real content of the transform F = G - PV. The subtraction of PV
    is what makes F stationary in V rather than in P, and the only way to see
    that is to differentiate along V and get the pressure back. A transform that
    forgot to re-solve for P at the new volume -- holding it at the value it had
    when V was computed -- would still satisfy F = G - PV at the reference
    state and fail here.

    F is evaluated by a bracketed inversion, so the derivative of it is a
    derivative of a numerical quantity and gets the relaxed convergence target;
    see NESTED_RTOL.
    """
    P = P_TRANSFORM
    V = float(phase_regular.V(X, P, T))
    S = float(phase_regular.S(X, P, T))

    dF_dV = d1(lambda v: float(phase_regular.F(T, v, X)), V,
               step=V * 1.0e-4, rtol=NESTED_RTOL)
    dF_dT = d1(lambda t: float(phase_regular.F(t, V, X)), T,
               step=1.0, rtol=NESTED_RTOL)
    assert rel_err(-dF_dV, P) < 1.0e-6
    assert rel_err(-dF_dT, S) < 1.0e-6


@pytest.mark.parametrize("X", X_TRANSFORM)
@pytest.mark.parametrize("T", T_TRANSFORM)
def test_dH_recovers_the_temperature_and_the_volume(phase_regular, X, T):
    """
    dH = T dS + V dP at fixed composition, so

        (dH/dS)_{P,X} = T     and     (dH/dP)_{S,X} = V.

    The first is the statement that H is genuinely a function of entropy: the
    temperature is not an argument of H but is recovered by differentiating it.
    The second is taken along an isentrope -- holding S while P varies moves T
    -- so it also exercises the entropy inversion away from the state the
    volume was taken at.
    """
    P = P_TRANSFORM
    V = float(phase_regular.V(X, P, T))
    S = float(phase_regular.S(X, P, T))

    dH_dS = d1(lambda s: float(phase_regular.H(s, P, X)), S,
               step=abs(S) * 1.0e-4, rtol=NESTED_RTOL)
    dH_dP = d1(lambda p: float(phase_regular.H(S, p, X)), P,
               step=P * 1.0e-4, rtol=NESTED_RTOL)
    assert rel_err(dH_dS, T) < 1.0e-6
    assert rel_err(dH_dP, V) < 1.0e-6


@pytest.mark.parametrize("X", X_TRANSFORM)
@pytest.mark.parametrize("T", T_TRANSFORM)
def test_dU_recovers_the_temperature_and_the_pressure(phase_regular, X, T):
    """
    dU = T dS - P dV at fixed composition, so

        (dU/dS)_{V,X} = T     and     -(dU/dV)_{S,X} = P.

    U is the double transform, and its two derivatives are the strongest check
    on the nested inversion in ``T_at_S_V``: each perturbation of S or V has to
    be answered by re-solving for both P and T together, and an inversion that
    converged on the wrong branch or held one variable fixed would show up here
    as a conjugate that is close but wrong.
    """
    P = P_TRANSFORM
    V = float(phase_regular.V(X, P, T))
    S = float(phase_regular.S(X, P, T))

    dU_dS = d1(lambda s: float(phase_regular.U(s, V, X)), S,
               step=abs(S) * 1.0e-4, rtol=NESTED_RTOL)
    dU_dV = d1(lambda v: float(phase_regular.U(S, v, X)), V,
               step=V * 1.0e-4, rtol=NESTED_RTOL)
    assert rel_err(dU_dS, T) < 1.0e-6
    assert rel_err(-dU_dV, P) < 1.0e-6


# ---------------------------------------------------------------------------
# Legendre transforms: the Maxwell relations they generate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("X", X_TRANSFORM)
@pytest.mark.parametrize("T", T_TRANSFORM)
def test_maxwell_dS_dV_equals_dP_dT_from_F(phase_regular, X, T):
    """
    The Maxwell relation belonging to F:

        (dS/dV)_{T,X} = (dP/dT)_{V,X}

    Each side is a first derivative of a quantity the phase computes directly --
    the entropy at the pressure that produces a given volume, and the pressure
    that produces a fixed volume at a given temperature -- rather than a second
    derivative of F. Writing it that way is not a shortcut: F is evaluated
    through a bracketed inversion carrying ~1e-12 relative noise, and a nested
    pair of Richardson extrapolations over it does not converge at all (see the
    NESTED_RTOL note in conftest). One derivative of an exact quantity is worth
    more than two of a numerical one.
    """
    P = P_TRANSFORM
    V = float(phase_regular.V(X, P, T))

    dS_dV = d1(lambda v: float(phase_regular.S(X, phase_regular.P_at_V(X, v, T), T)),
               V, step=V * 1.0e-4, rtol=NESTED_RTOL)
    dP_dT = d1(lambda t: float(phase_regular.P_at_V(X, V, t)),
               T, step=1.0, rtol=NESTED_RTOL)
    assert rel_err(dS_dV, dP_dT) < 1.0e-4


@pytest.mark.parametrize("X", X_TRANSFORM)
@pytest.mark.parametrize("T", T_TRANSFORM)
def test_maxwell_dT_dV_equals_minus_dP_dS_from_U(phase_regular, X, T):
    """
    The Maxwell relation belonging to U:

        (dT/dV)_{S,X} = -(dP/dS)_{V,X}

    Both sides are taken along the constant-entropy and constant-volume paths
    that ``T_at_S_V`` and ``P_at_V`` define, so this is the symmetry of the
    second derivatives of U without ever differentiating U twice -- the same
    reasoning as in the F relation above. It is also the relation that couples
    the two inversions to each other, and it holds only if they agree on which
    state a given (S, V) names.
    """
    P = P_TRANSFORM
    V = float(phase_regular.V(X, P, T))
    S = float(phase_regular.S(X, P, T))

    dT_dV = d1(lambda v: float(phase_regular.T_at_S_V(X, S, v)), V,
               step=V * 1.0e-4, rtol=NESTED_RTOL)
    dP_dS = d1(lambda s: float(phase_regular.P_at_V(X, V, phase_regular.T_at_S_V(X, s, V))),
               S, step=abs(S) * 1.0e-4, rtol=NESTED_RTOL)
    assert rel_err(dT_dV, -dP_dS) < 1.0e-4


# ---------------------------------------------------------------------------
# Legendre transforms: states under tension
# ---------------------------------------------------------------------------

# Tensions well inside what the solid fixture can take -- its endmembers reach
# their tensile spinodals near -28 and -15 GPa.
P_TENSION = (-1.0e9, -5.0e9)

T_TENSION = 500.0


def _tensile_wall(ph, X: float, T: float,
                  reachable: float = 1.0e9,
                  unreachable: float = 1.0e12,
                  steps: int = 50) -> float:
    """
    Returns the deepest tension, as a positive magnitude in Pa, at which the
    phase still has a molar volume.

    Found by geometric bisection between a tension known to be reachable and one
    known not to be, using nothing but the phase's own ``V``. The tests that
    need the spinodal locate it this way rather than hard-coding a number,
    because it is a property of whichever equations of state the fixture
    happens to carry and would go quietly stale if either were retuned.
    """
    for _ in range(steps):
        trial = float(np.sqrt(reachable * unreachable))
        try:
            ph.V(X, -trial, T)
            reachable = trial
        except ValueError:
            unreachable = trial
    return reachable


@pytest.mark.parametrize("X", X_TRANSFORM)
@pytest.mark.parametrize("P", P_TENSION)
def test_a_solid_under_tension_is_reachable(phase_solid, X, P):
    """
    A phase stretched past its zero-pressure volume sits at a negative pressure,
    and the transforms must reach it.

    The Helmholtz energy is a function of volume, so nothing stops a caller
    asking for a volume larger than the phase takes at any positive pressure --
    for a solid that is barely a stretch at all, since its volume hardly moves
    with pressure. The pressure inversion has to follow it through zero and come
    back with the tension, and F, H and U have to be the same transforms there
    as anywhere else.

    A fluid cannot do this; see ``test_a_fluid_cannot_be_stretched``.
    """
    T = T_TENSION
    G = float(phase_solid.G(X, P, T))
    V = float(phase_solid.V(X, P, T))
    S = float(phase_solid.S(X, P, T))

    assert float(phase_solid.P_at_V(X, V, T)) < 0.0
    assert rel_err(float(phase_solid.P_at_V(X, V, T)), P) < 1.0e-9
    assert rel_err(float(phase_solid.F(T, V, X)), G - P * V) < 1.0e-10
    assert rel_err(float(phase_solid.H(S, P, X)), G + T * S) < 1.0e-10
    assert rel_err(float(phase_solid.U(S, V, X)), G + T * S - P * V) < 1.0e-10


@pytest.mark.parametrize("X", X_TRANSFORM)
def test_the_conjugates_come_back_negative_under_tension(phase_solid, X):
    """
    -(dF/dV)_{T,X} = P and -(dU/dV)_{S,X} = P with P < 0.

    The sign is the point. A search that clamped at zero, or that returned the
    magnitude of the tension rather than the tension, would still satisfy every
    algebraic identity above -- they are written in terms of whatever P the
    inversion returned -- and would put the pressure back with the wrong sign
    here. This is also the one place the derivative steps in V straddle states
    on both sides of a pressure of zero.
    """
    T, P = T_TENSION, -5.0e9
    V = float(phase_solid.V(X, P, T))
    S = float(phase_solid.S(X, P, T))

    dF_dV = d1(lambda v: float(phase_solid.F(T, v, X)), V,
               step=V * 1.0e-4, rtol=NESTED_RTOL)
    dU_dV = d1(lambda v: float(phase_solid.U(S, v, X)), V,
               step=V * 1.0e-4, rtol=NESTED_RTOL)
    dF_dT = d1(lambda t: float(phase_solid.F(t, V, X)), T,
               step=1.0, rtol=NESTED_RTOL)
    assert rel_err(-dF_dV, P) < 1.0e-6
    assert rel_err(-dU_dV, P) < 1.0e-6
    assert rel_err(-dF_dT, S) < 1.0e-6


def test_the_search_reaches_the_last_decade_before_the_tensile_spinodal(phase_solid):
    """
    A state just short of the spinodal is reachable, not merely one a round
    power of ten away from it.

    The tension search steps by factors of ten, so the spinodal always falls
    part way through a step: the last rung that works is up to a full decade
    above the wall. Stopping there would report every state in that decade --
    which is exactly where a solid on the verge of failing sits -- as
    unattainable. The bisection into the failed step is what makes this pass,
    and this test is the regression that pins it.
    """
    X, T = 0.4, T_TENSION
    P = -0.999 * _tensile_wall(phase_solid, X, T)
    V = float(phase_solid.V(X, P, T))
    assert rel_err(float(phase_solid.P_at_V(X, V, T)), P) < 1.0e-6


# ---------------------------------------------------------------------------
# Legendre transforms: states that do not exist
# ---------------------------------------------------------------------------


def test_a_volume_below_the_excluded_volume_is_rejected(phase_regular):
    """
    A volume no pressure can produce must raise rather than return a number.

    The van der Waals endmembers have excluded volumes of ~4e-5 m3/mol, so a
    molar volume of 1e-5 is unreachable at any pressure: the bracket search
    walks to its limit without the residual changing sign. The failure has to
    surface as an informative exception, because the alternative -- returning
    the endpoint of a failed search -- would put F and U at a state the phase
    cannot occupy while they still looked like ordinary energies.

    Tension cannot help here and the search must not go looking for it:
    stretching only makes the volume larger, and the volume asked for is already
    too small.
    """
    with pytest.raises(ValueError, match="still positive"):
        phase_regular.F(400.0, 1.0e-5, 0.4)


def test_a_fluid_cannot_be_stretched(phase_regular):
    """
    A van der Waals fluid has no state at non-positive pressure, so a volume
    larger than it takes at the lowest pressure searched is unreachable.

    The distinction from the solid is the whole reason the tension branch has to
    be attempted rather than assumed: both phases satisfy the same interface,
    and which of them can be stretched is a fact about the equation of state
    underneath. The error says which failure it was.
    """
    with pytest.raises(ValueError, match="no state under tension at all"):
        phase_regular.F(400.0, 1.0e9, 0.4)


def test_a_solid_stretched_past_its_spinodal_is_rejected(phase_solid):
    """
    Past the tensile spinodal the equation of state has no volume at all, and
    the transforms must say so rather than returning the deepest tension that
    happened to work.

    This is the far side of the bisection tested above: the search closes in on
    the wall, finds no sign change on the way, and reports the interval it
    failed in.
    """
    X, T = 0.4, T_TENSION
    V_past_the_wall = 1.2 * float(
        phase_solid.V(X, -0.999 * _tensile_wall(phase_solid, X, T), T))
    with pytest.raises(ValueError, match="fails somewhere between"):
        phase_solid.F(T, V_past_the_wall, X)
