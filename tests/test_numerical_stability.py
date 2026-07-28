"""
Numerical stability and conditioning of the model and its derivatives.

Where ``test_*_maxwell.py`` asks whether the derivatives are *correct*, this
module asks whether they are *computable*: whether a derivative estimate is
stable across step sizes, whether finite differences converge at the expected
order, whether the model stays finite across the physically valid domain, and
whether it refuses invalid states loudly rather than returning NaN or a silently
clipped value.

The last point is a direct requirement of the project guidelines: invalid
logarithms, negative volumes, division by zero and silent clipping must all
raise informative exceptions instead of propagating.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import R

from tests.conftest import P0, P_GRID, T0, T_GRID, X_GRID, d1, rel_err


# ---------------------------------------------------------------------------
# Conditioning of finite differences
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 1.0e6))
def test_dG_dP_is_stable_across_step_sizes(comp_a, vdw_a, P, T):
    """
    (dG/dP)_T must be recoverable to good accuracy over several decades of step
    size, not just at one lucky step.

    A quantity whose derivative estimate only agrees with the analytic value in
    a narrow band of h is ill-conditioned and will behave unpredictably inside
    a solver that picks its own step.

    The bound has to follow the step, because a central difference carries an
    irreducible O(h^2) truncation error: demanding a fixed 1e-6 of every step
    would be asserting something about the difference formula rather than about
    the model. The measured coefficient is 0.34 (h/P)^2 -- clean second-order
    scaling across four decades -- so 1 (h/P)^2 leaves a factor of three, and
    the 1e-8 floor covers the roundoff-dominated end where subtractive
    cancellation in mu takes over at about 1e-9.
    """
    V = float(vdw_a.V(P, T))
    for rel_step in (1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6):
        h = P * rel_step
        estimate = (float(comp_a.mu(P + h, T)) - float(comp_a.mu(P - h, T))) / (2.0 * h)
        bound = max(rel_step**2, 1.0e-8)
        assert rel_err(estimate, V) < bound, f"unstable at relative step {rel_step}"


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("X", (0.2, 0.5, 0.8))
def test_dG_dX_is_stable_across_step_sizes(phase_regular, X, T):
    """
    The composition derivative of G must likewise be stable across step sizes.
    The estimates from different h must agree with each other to within the
    truncation error of the coarsest step.
    """
    P = 1.0e5
    estimates = []
    for h in (1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6):
        estimates.append((float(phase_regular.G(X + h, P, T))
                          - float(phase_regular.G(X - h, P, T))) / (2.0 * h))
    spread = max(estimates) - min(estimates)
    scale = max(abs(e) for e in estimates)
    assert spread / scale < 1.0e-6


@pytest.mark.parametrize("T", T_GRID)
def test_central_difference_converges_at_second_order(phase_regular, T):
    """
    A central difference has O(h^2) truncation error, so halving h must reduce
    the error against the closed-form derivative by roughly a factor of four
    while roundoff is still negligible.

    This validates the differentiation used throughout the suite as much as it
    validates the model, and it detects any hidden non-smoothness in G.
    """
    P, X = 1.0e5, 0.35
    exact = R * T * (np.log(X) - np.log(1.0 - X)) + 12000.0 * (1.0 - 2.0 * X)

    def mixing_G(x: float) -> float:
        return (R * T * (x * np.log(x) + (1.0 - x) * np.log(1.0 - x))
                + 12000.0 * x * (1.0 - x))

    errors = []
    for h in (1.0e-2, 5.0e-3, 2.5e-3):
        estimate = (mixing_G(X + h) - mixing_G(X - h)) / (2.0 * h)
        errors.append(abs(estimate - exact))

    assert errors[1] / errors[0] == pytest.approx(0.25, rel=0.2)
    assert errors[2] / errors[1] == pytest.approx(0.25, rel=0.2)


@pytest.mark.parametrize("T", T_GRID)
def test_work_integral_survives_near_coincident_limits(vdw_a, T):
    """
    Integrating over a vanishingly short interval must not lose all precision to
    cancellation: the result must still approach the midpoint rule,
    integral(P dV) ~ P(V + dV/2) * dV.

    The midpoint is what makes this a statement about cancellation. Evaluating P
    at the left endpoint instead leaves a first-order O(dV) quadrature error --
    4.9e-4 at dV = 1e-6, well outside the tolerance -- which says nothing about
    whether PdVint held its precision. Against the midpoint the agreement is
    1e-7 or better across the whole range.
    """
    V = 1.0e-3
    for dV in (1.0e-6, 1.0e-9, 1.0e-12):
        integral = float(vdw_a.PdVint(T, V, V + dV))
        assert rel_err(integral, float(vdw_a.P(T, V + dV / 2.0)) * dV) < 1.0e-4


# ---------------------------------------------------------------------------
# Finiteness across the valid domain
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", (250.0, 400.0, 700.0, 1200.0, 2000.0))
@pytest.mark.parametrize("P", (1.0e3, 1.0e4, 1.0e5, 1.0e6, 1.0e7, 1.0e8))
def test_component_and_eos_stay_finite_over_a_wide_PT_grid(comp_a, vdw_a, P, T):
    """No NaN or infinity may appear anywhere in the supercritical P-T domain."""
    V = float(vdw_a.V(P, T))
    assert np.isfinite(V) and V > vdw_a.b
    assert np.isfinite(float(vdw_a.Z(T, V)))
    assert np.isfinite(float(vdw_a.VdPint(T, P0, P)))
    assert np.isfinite(float(comp_a.mu(P, T)))


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_phase_quantities_stay_finite(phase_regular, X, T):
    """G, dG, d2G, V and Cp must all be finite in the interior of the composition range."""
    P = 1.0e6
    assert np.isfinite(float(phase_regular.G(X, P, T)))
    assert np.isfinite(float(phase_regular.dG(X, P, T)))
    assert np.isfinite(float(phase_regular.d2G(X, P, T)))
    assert np.isfinite(float(phase_regular.V(X, P, T)))
    assert np.isfinite(float(phase_regular.Cp(X, T)))


@pytest.mark.parametrize("P", (1.0e5, 1.0e6))
@pytest.mark.parametrize("T", T_GRID)
def test_G_is_finite_at_the_pure_endpoints(phase_regular, comp_a, comp_b, P, T):
    """
    G must reduce to the pure standard-state chemical potential at X = 0 and
    X = 1.

    The ideal entropy of mixing contains X ln X, whose limit at X = 0 is zero,
    but whose naive evaluation is 0 * (-inf) = NaN. A NaN here propagates
    straight into the common-tangent solver, which evaluates the endpoints when
    it brackets a composition interval.
    """
    G_at_0 = float(phase_regular.G(0.0, P, T))
    G_at_1 = float(phase_regular.G(1.0, P, T))
    assert np.isfinite(G_at_0), "G(X=0) is not finite"
    assert np.isfinite(G_at_1), "G(X=1) is not finite"
    assert rel_err(G_at_0, float(comp_b.mu(P, T))) < 1.0e-12
    assert rel_err(G_at_1, float(comp_a.mu(P, T))) < 1.0e-12


@pytest.mark.parametrize("T", T_GRID)
def test_G_approaches_the_endpoints_continuously(phase_regular, comp_a, comp_b, T):
    """
    Independently of how the endpoints themselves are evaluated, G must
    converge to the pure chemical potentials as X approaches them, with no
    blow-up from the logarithms.
    """
    P = 1.0e5
    for eps in (1.0e-6, 1.0e-9, 1.0e-12):
        near_zero = float(phase_regular.G(eps, P, T))
        near_one = float(phase_regular.G(1.0 - eps, P, T))
        assert np.isfinite(near_zero) and np.isfinite(near_one)
        assert rel_err(near_zero, float(comp_b.mu(P, T))) < 1.0e-4
        assert rel_err(near_one, float(comp_a.mu(P, T))) < 1.0e-4


@pytest.mark.parametrize("T", T_GRID)
def test_d2G_diverges_to_positive_infinity_at_the_endpoints(phase_regular, T):
    """
    d2G = RT / [X(1 - X)] - 2W diverges at the endpoints. The model must report
    +inf there rather than NaN or a division-by-zero error, and the divergence
    must be positive so that stability analysis near the endpoints is correct.
    """
    P = 1.0e5
    assert float(phase_regular.d2G(0.0, P, T)) == np.inf
    assert float(phase_regular.d2G(1.0, P, T)) == np.inf
    for eps in (1.0e-6, 1.0e-9, 1.0e-12):
        assert float(phase_regular.d2G(eps, P, T)) > 0.0
        assert float(phase_regular.d2G(1.0 - eps, P, T)) > 0.0


# ---------------------------------------------------------------------------
# Determinism and scale behaviour
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_evaluations_are_deterministic(vdw_a, comp_a, P, T):
    """
    Repeated evaluation must be bit-identical. ``VanDerWaals.V`` selects a root
    from ``np.roots``, so any instability in root ordering would surface here.
    """
    assert float(vdw_a.V(P, T)) == float(vdw_a.V(P, T))
    assert float(comp_a.mu(P, T)) == float(comp_a.mu(P, T))


@pytest.mark.parametrize("T", T_GRID)
def test_root_selection_is_stable_under_small_pressure_perturbations(vdw_a, T):
    """
    A 1e-9 relative change in P must produce a 1e-9-scale change in V. A jump
    would mean the cubic root selection had switched branches, which is the
    failure mode most likely to corrupt VdPint without any exception being
    raised.
    """
    for P in P_GRID:
        V = float(vdw_a.V(P, T))
        V_perturbed = float(vdw_a.V(P * (1.0 + 1.0e-9), T))
        assert rel_err(V, V_perturbed) < 1.0e-6


@pytest.mark.parametrize("T", T_GRID)
def test_VdPint_is_consistent_with_a_split_path_at_extreme_ratios(vdw_a, T):
    """
    Splitting an integration over four decades of pressure into sub-intervals
    must reproduce the single-interval result. Disagreement would indicate
    accumulation of cancellation error in the integration-by-parts formulation.
    """
    Pa, Pb = 1.0e4, 1.0e8
    nodes = np.logspace(np.log10(Pa), np.log10(Pb), 9)
    piecewise = sum(float(vdw_a.VdPint(T, nodes[i], nodes[i + 1]))
                    for i in range(len(nodes) - 1))
    assert rel_err(piecewise, float(vdw_a.VdPint(T, Pa, Pb))) < 1.0e-10


# ---------------------------------------------------------------------------
# Domain validation: loud failure, never silent clipping
# ---------------------------------------------------------------------------


def test_eos_rejects_invalid_parameters():
    """The van der Waals constructor must reject a < 0 and b <= 0."""
    from model.thermo.eos.van_der_waals import VanDerWaals

    with pytest.raises(ValueError):
        VanDerWaals(-1.0, 1.0e-5)
    with pytest.raises(ValueError):
        VanDerWaals(0.1, 0.0)
    with pytest.raises(ValueError):
        VanDerWaals(0.1, -1.0e-5)


def test_eos_rejects_volumes_inside_the_excluded_volume(vdw_a):
    """
    P(T, V) must raise for V <= b rather than returning a negative or infinite
    pressure. V = b exactly is a pole and must not be silently clipped.
    """
    with pytest.raises(ValueError):
        vdw_a.P(300.0, vdw_a.b)
    with pytest.raises(ValueError):
        vdw_a.P(300.0, vdw_a.b * 0.5)
    with pytest.raises(ValueError):
        vdw_a.PdVint(300.0, vdw_a.b, 1.0e-3)
    with pytest.raises(ValueError):
        vdw_a.PdVint(300.0, 1.0e-3, vdw_a.b * 0.5)

    # Just outside the excluded volume must still be evaluable.
    assert np.isfinite(float(vdw_a.P(300.0, vdw_a.b * 1.0001)))


def test_eos_rejects_non_positive_pressure(vdw_a):
    """V(P, T) must raise for P <= 0 rather than returning a spurious root."""
    with pytest.raises(ValueError):
        vdw_a.V(0.0, 300.0)
    with pytest.raises(ValueError):
        vdw_a.V(-1.0e5, 300.0)


def test_heat_capacity_rejects_non_positive_temperature(cp_a):
    """
    The Haas-Fischer series contains T^-0.5, T^-2 and T^-3 terms and a
    logarithm in its entropy integral, all singular at T = 0. Each entry point
    must reject T <= 0 rather than returning inf or NaN.
    """
    with pytest.raises(ValueError):
        cp_a.cp(0.0)
    with pytest.raises(ValueError):
        cp_a.cp(-100.0)
    with pytest.raises(ValueError):
        cp_a.cp_int(0.0, 500.0)
    with pytest.raises(ValueError):
        cp_a.cp_int(300.0, -1.0)
    with pytest.raises(ValueError):
        cp_a.ent_int(0.0, 500.0)
    with pytest.raises(ValueError):
        cp_a.ent_int(300.0, 0.0)


@pytest.mark.parametrize("X", (-1.0e-12, -0.5, 1.0 + 1.0e-12, 2.0))
def test_phase_rejects_compositions_outside_the_unit_interval(phase_regular, X):
    """
    Every composition-dependent method must reject X outside [0, 1] rather than
    extrapolating into a region where the logarithms are complex.
    """
    P, T = 1.0e5, 500.0
    for method in (phase_regular.G, phase_regular.dG, phase_regular.d2G,
                   phase_regular.dG_mixed, phase_regular.mu1, phase_regular.mu2):
        with pytest.raises(ValueError, match="X out of range"):
            method(X, P, T)
    with pytest.raises(ValueError, match="X out of range"):
        phase_regular.V(X, P, T)


def test_heat_capacity_integrals_vanish_on_a_null_interval(cp_a):
    """
    Both Cp integrals must return exactly zero when the limits coincide, with no
    residue from the antiderivative bookkeeping.
    """
    for T in T_GRID:
        assert float(cp_a.cp_int(T, T)) == 0.0
        assert float(cp_a.ent_int(T, T)) == 0.0


@pytest.mark.parametrize("T", T_GRID)
def test_heat_capacity_integrals_match_quadrature(cp_a, T):
    """
    The analytic antiderivatives must agree with direct quadrature of Cp and
    Cp/T, which is the check that the two closed forms were differentiated from
    the same series.
    """
    from scipy.integrate import quad

    numeric, _ = quad(lambda t: float(cp_a.cp(t)), T0, T, limit=200)
    assert rel_err(float(cp_a.cp_int(T0, T)), numeric) < 1.0e-9

    numeric, _ = quad(lambda t: float(cp_a.cp(t)) / t, T0, T, limit=200)
    assert rel_err(float(cp_a.ent_int(T0, T)), numeric) < 1.0e-9


@pytest.mark.parametrize("T", T_GRID)
def test_heat_capacity_is_the_derivative_of_its_own_integral(cp_a, T):
    """
    d/dT integral(Cp dT) = Cp and d/dT integral(Cp/T dT) = Cp/T, the
    fundamental theorem applied to the heat-capacity model itself.
    """
    assert rel_err(d1(lambda t: float(cp_a.cp_int(T0, t)), T, step=1.0),
                   float(cp_a.cp(T))) < 1.0e-9
    assert rel_err(d1(lambda t: float(cp_a.ent_int(T0, t)), T, step=1.0),
                   float(cp_a.cp(T)) / T) < 1.0e-9
