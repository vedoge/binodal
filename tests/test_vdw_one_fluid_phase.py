"""
Consistency and literature checks for :class:`vdw_one_fluid_phase`.

Mirrors the style of ``test_phase_maxwell.py``: every analytic derivative the
class exposes is checked against a numerically differentiated version of the
quantity it claims to differentiate. Three things are specific to this model
and not covered by the generic Maxwell-relation pattern:

* it must collapse onto the *pure* :class:`VanDerWaals` fluid at each edge of
  composition space (the ``a(X) -> a_i, b(X) -> b_i`` mixing-rule limit);
* ``U`` and ``Cv`` have exact closed forms (``U = 3RT/2 - a(X)/V``,
  ``Cv = 3R/2``) that a numerical derivative only approximates, so they are
  checked directly;
* the composition spinodal ``d2G/dX2 = 0`` is the same surface as the
  notebook's ``tSpinMix(v, x)`` (``vdw_exploration.vsnb``, Section 6), so a
  point on one must be a root of the other.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.constants import R

from model.thermo.eos.van_der_waals import VanDerWaals
from model.thermo.phase.vdw_one_fluid_phase import vdw_one_fluid_phase

from .conftest import P0, P_GRID, T_GRID, X_GRID, d1, d2, rel_err

type num = np.number[Any]

RTOL = 1.0e-6
RTOL_LOOSE = 1.0e-4  # for quantities built from a nested numerical derivative

X_GRID_ODD = tuple(X for X in X_GRID if X != 0.5)
"""``X_GRID`` with the midpoint dropped, for odd-order composition derivatives.

For this fixture, ``d3G`` and ``d3S_dX3`` happen to pass through a value near
zero at ``X=0.5`` (``d3G(0.5) ~ 1e-3`` against neighbouring grid points of
``~1e3``) while their *even*-order neighbours (``d2G``, ``d4G``, ``d2S_dX2``)
do not. Unlike the ``dG``/``dS_dX`` zero crossing at the same composition
(handled with an ``atol`` on ``d1``, see :func:`test_dG_matches_numerical_
derivative_of_G`), passing ``atol`` here does not help: the true value being
compared is itself already down at the noise floor of differentiating an
already-once-differentiated, cubic-root-backed quantity, so a relative
comparison at that single point is measuring noise against noise rather than
correctness. Concretely, ``test_d3G_matches_numerical_derivative_of_d2G`` was
passing at ``X=0.5`` with only ~12% headroom under ``RTOL_LOOSE`` -- accurate
everywhere else on the grid to ~1e-11, but one platform/library difference in
the cubic solve away from a flaky failure unrelated to correctness. Excluded
here rather than loosened, since loosening ``RTOL_LOOSE`` would weaken the
check at every other (well-conditioned) grid point too.
"""


@pytest.fixture
def vdw_phase(comp_a, comp_b) -> vdw_one_fluid_phase:
    """One-fluid mixture of the project's two literature VdW fixtures (N2/CH4)."""
    return vdw_one_fluid_phase(comp_a, comp_b, k12=0.05)


# ---------------------------------------------------------------------------
# Reduction to the pure endmembers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_reduces_to_pure_vdw_at_each_endmember(vdw_phase, comp_a, comp_b, P, T):
    """
    At X=1 the mixture is pure component 1's VanDerWaals fluid, and at X=0
    pure component 2's -- the a(X)->a_i, b(X)->b_i limit of the one-fluid
    mixing rule, checked on ``V`` directly rather than through the mixture
    cubic solver.
    """
    vdw_a: VanDerWaals = comp_a.equation_of_state
    vdw_b: VanDerWaals = comp_b.equation_of_state
    assert rel_err(float(vdw_phase.V(1.0, P, T)), float(vdw_a.V(P, T))) < RTOL
    assert rel_err(float(vdw_phase.V(0.0, P, T)), float(vdw_b.V(P, T))) < RTOL


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", P_GRID)
def test_F_at_endmembers_matches_pure_helmholtz_energy(vdw_phase, comp_a, comp_b, P, T):
    """``F(T, V, X)`` at X=0,1 is the pure fluid's own Helmholtz energy."""
    vdw_a: VanDerWaals = comp_a.equation_of_state
    vdw_b: VanDerWaals = comp_b.equation_of_state
    V1 = float(vdw_a.V(P, T))
    V2 = float(vdw_b.V(P, T))
    beta1, beta2 = V1 - vdw_a.b, V2 - vdw_b.b
    f1 = -R * T * (np.log(T**1.5 * beta1) + 1.0) - vdw_a.a / V1
    f2 = -R * T * (np.log(T**1.5 * beta2) + 1.0) - vdw_b.a / V2
    assert rel_err(float(vdw_phase.F(T, V1, 1.0)), f1) < RTOL
    assert rel_err(float(vdw_phase.F(T, V2, 0.0)), f2) < RTOL


# ---------------------------------------------------------------------------
# Exact closed forms: U and Cv
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 2.0e6))
def test_internal_energy_matches_closed_form(vdw_phase, X, P, T):
    """
    U(T, V, X) = F + T S = (3/2)RT - a(X)/V exactly: the mixing-entropy and
    excluded-volume terms of F cancel against their T-derivative in S, and
    only the translational (3R/2) and attraction (a/V) terms of a vdW fluid
    survive -- the same identity Section 1 of the notebook proves for the
    pure fluid, extended here to the mixture's a(X).
    """
    a1 = vdw_phase.component1.equation_of_state.a
    a2 = vdw_phase.component2.equation_of_state.a
    k12 = vdw_phase.k12
    a12 = (1.0 - k12) * np.sqrt(a1 * a2)
    a_of_X = X**2 * a1 + 2.0 * X * (1.0 - X) * a12 + (1.0 - X)**2 * a2

    V = float(vdw_phase.V(X, P, T))
    U = float(vdw_phase.F(T, V, X)) + T * float(vdw_phase.S(X, P, T))
    expected = 1.5 * R * T - a_of_X / V
    assert rel_err(U, expected) < RTOL


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_Cv_is_exactly_three_halves_R(vdw_phase, X, T):
    """
    Cv = (dU/dT)_{V,X} = 3R/2 exactly, independent of X, V and T: the
    translational term of F is the only one with any curvature in T, and it
    contributes exactly the monatomic-ideal-gas value.

    Built from :meth:`vdw_one_fluid_phase.F` and :meth:`vdw_one_fluid_phase.S`
    directly -- not from the closed form ``U = 3RT/2 - a(X)/V`` that
    :func:`test_internal_energy_matches_closed_form` proves -- so this is an
    independent numerical check, not a restatement of it. Holding V fixed
    while T varies means each trial temperature needs its own pressure, found
    from the mixture's own pressure equation.
    """
    P_anchor = 1.0e5
    V = float(vdw_phase.V(X, P_anchor, T))
    eos_X = VanDerWaals(float(vdw_phase._a(X)), float(vdw_phase._b(X)))

    def U_at_fixed_V(t: float) -> float:
        p = float(eos_X.P(t, V))
        return float(vdw_phase.F(t, V, X)) + t * float(vdw_phase.S(X, p, t))

    numeric_Cv = d1(U_at_fixed_V, T, step=T * 1.0e-3)
    assert rel_err(numeric_Cv, 1.5 * R) < 1.0e-4


# ---------------------------------------------------------------------------
# Composition derivatives of G against numerical differentiation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 2.0e6))
def test_dG_matches_numerical_derivative_of_G(vdw_phase, X, P, T):
    # atol: dG crosses zero near the middle of a nearly-symmetric composition
    # axis, where a purely relative convergence target is unsatisfiable; see
    # conftest.d1's atol note.
    numeric = d1(lambda x: float(vdw_phase.G(x, P, T)), X, step=X * 1.0e-4, atol=1.0e-3)
    assert rel_err(numeric, float(vdw_phase.dG(X, P, T))) < RTOL_LOOSE


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_d2G_matches_numerical_derivative_of_dG(vdw_phase, X, T):
    P = 1.0e5
    numeric = d1(lambda x: float(vdw_phase.dG(x, P, T)), X, step=X * 1.0e-4)
    assert rel_err(numeric, float(vdw_phase.d2G(X, P, T))) < RTOL


@pytest.mark.parametrize("X", X_GRID_ODD)
def test_d3G_matches_numerical_derivative_of_d2G(vdw_phase, X):
    P, T = 1.0e5, 400.0
    numeric = d1(lambda x: float(vdw_phase.d2G(x, P, T)), X, step=X * 1.0e-3)
    assert rel_err(numeric, float(vdw_phase.d3G(X, P, T))) < RTOL_LOOSE


@pytest.mark.parametrize("X", X_GRID)
def test_d4G_matches_numerical_derivative_of_d3G(vdw_phase, X):
    P, T = 1.0e5, 400.0
    numeric = d1(lambda x: float(vdw_phase.d3G(x, P, T)), X, step=X * 1.0e-3)
    assert rel_err(numeric, float(vdw_phase.d4G(X, P, T))) < RTOL_LOOSE


# ---------------------------------------------------------------------------
# Composition derivatives of V and S
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 2.0e6))
def test_dV_dX_matches_numerical_derivative_of_V(vdw_phase, X, P, T):
    # V comes from a cubic root solve rather than closed-form algebra, which
    # leaves noise on the order of 1e-11 m^3/mol on a value of O(1e-5)
    # m^3/mol -- too coarse for SciPy's adaptive Richardson extrapolation to
    # certify convergence at any single rtol/atol pair across this whole
    # grid, even though the plain central difference below agrees with the
    # analytic derivative to within RTOL_LOOSE everywhere it is checked.
    step = X * 1.0e-4
    numeric = (float(vdw_phase.V(X + step, P, T)) - float(vdw_phase.V(X - step, P, T))) / (2.0 * step)
    assert rel_err(numeric, float(vdw_phase.dV_dX(X, P, T))) < RTOL_LOOSE


@pytest.mark.parametrize("X", X_GRID)
def test_d2V_dX2_matches_numerical_derivative_of_dV_dX(vdw_phase, X):
    P, T = 1.0e5, 400.0
    numeric = d1(lambda x: float(vdw_phase.dV_dX(x, P, T)), X, step=X * 1.0e-3)
    assert rel_err(numeric, float(vdw_phase.d2V_dX2(X, P, T))) < RTOL_LOOSE


@pytest.mark.parametrize("X", X_GRID)
def test_d3V_dX3_matches_numerical_derivative_of_d2V_dX2(vdw_phase, X):
    P, T = 1.0e5, 400.0
    numeric = d1(lambda x: float(vdw_phase.d2V_dX2(x, P, T)), X, step=X * 1.0e-3)
    assert rel_err(numeric, float(vdw_phase.d3V_dX3(X, P, T))) < RTOL_LOOSE


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 2.0e6))
def test_dS_dX_matches_numerical_derivative_of_S(vdw_phase, X, P, T):
    # atol: dS_dX crosses zero near the middle of a nearly-symmetric
    # composition axis; see conftest.d1's atol note.
    numeric = d1(lambda x: float(vdw_phase.S(x, P, T)), X, step=X * 1.0e-4, atol=1.0e-6)
    assert rel_err(numeric, float(vdw_phase.dS_dX(X, P, T))) < RTOL_LOOSE


@pytest.mark.parametrize("X", X_GRID)
def test_d2S_dX2_matches_numerical_derivative_of_dS_dX(vdw_phase, X):
    P, T = 1.0e5, 400.0
    numeric = d1(lambda x: float(vdw_phase.dS_dX(x, P, T)), X, step=X * 1.0e-3)
    assert rel_err(numeric, float(vdw_phase.d2S_dX2(X, P, T))) < RTOL_LOOSE


@pytest.mark.parametrize("X", X_GRID_ODD)
def test_d3S_dX3_matches_numerical_derivative_of_d2S_dX2(vdw_phase, X):
    P, T = 1.0e5, 400.0
    numeric = d1(lambda x: float(vdw_phase.d2S_dX2(x, P, T)), X, step=X * 1.0e-3)
    assert rel_err(numeric, float(vdw_phase.d3S_dX3(X, P, T))) < RTOL_LOOSE


# ---------------------------------------------------------------------------
# Maxwell relations (P, T) at fixed composition, and the Cp identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 2.0e6))
def test_dG_dP_equals_V(vdw_phase, X, P, T):
    numeric = d1(lambda p: float(vdw_phase.G(X, p, T)), P, step=P * 1.0e-4)
    assert rel_err(numeric, float(vdw_phase.V(X, P, T))) < RTOL


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("P", (1.0e5, 2.0e6))
def test_dG_dT_equals_minus_S(vdw_phase, X, P, T):
    numeric = d1(lambda t: float(vdw_phase.G(X, P, t)), T, step=T * 1.0e-4)
    assert rel_err(numeric, -float(vdw_phase.S(X, P, T))) < RTOL


@pytest.mark.parametrize("X", X_GRID)
@pytest.mark.parametrize("T", T_GRID)
def test_Cp_from_second_temperature_derivative_of_G_at_reference_pressure(vdw_phase, X, T):
    """-T (d2G/dT2)_{P=P0,X} = Cp, mirroring test_phase_maxwell's convention."""
    numeric = -T * d2(lambda t: float(vdw_phase.G(X, P0, t)), T, step=1.0)
    assert rel_err(numeric, float(vdw_phase.Cp(X, T))) < RTOL_LOOSE


# ---------------------------------------------------------------------------
# The composition spinodal against the notebook's tSpinMix(v, x)
# ---------------------------------------------------------------------------


def _notebook_t_spin_mix(vdw_phase: vdw_one_fluid_phase, V: float, X: float) -> float:
    """
    Re-derive ``vdw_exploration.vsnb``'s Section 6 ``tSpinMix(v, x)`` from the
    same ``F_VV``, ``F_VX``, ``F_XX`` this module's own :meth:`d2G` is built
    from, independently of :meth:`vdw_one_fluid_phase._v_family` /
    :meth:`vdw_one_fluid_phase._x_family`: every one of ``F_VV``, ``F_VX``,
    ``F_XX`` is exactly linear in T, so ``det(Hessian) = F_VV F_XX - F_VX^2``
    is exactly quadratic in T and solves in closed form. The notebook takes
    the "-" branch of *its* quadratic as the physical one, but that is a
    statement about the sign of *its* leading coefficient after ``Together``
    clears denominators -- not preserved here, since ``A``, ``B``, ``C`` below
    are a fresh derivation with their own overall sign. Empirically (checked
    against the pure single-fluid spinodal, ``test_t_spin_mix_reduces_to_the_
    pure_fluid_spinodal`` below) the "+" branch of *this* quadratic is the
    physical one.
    """
    a1 = vdw_phase.component1.equation_of_state.a
    a2 = vdw_phase.component2.equation_of_state.a
    b1 = vdw_phase.component1.equation_of_state.b
    b2 = vdw_phase.component2.equation_of_state.b
    k12 = vdw_phase.k12
    a12 = (1.0 - k12) * np.sqrt(a1 * a2)

    a = X**2 * a1 + 2.0 * X * (1.0 - X) * a12 + (1.0 - X)**2 * a2
    ap = 2.0 * X * a1 + 2.0 * (1.0 - 2.0 * X) * a12 - 2.0 * (1.0 - X) * a2
    a2d = 2.0 * (a1 + a2 - 2.0 * a12)
    b = X * b1 + (1.0 - X) * b2
    bd = b1 - b2
    beta = V - b

    p1, q1 = R / beta**2, -2.0 * a / V**3                       # F_VV = p1 T + q1
    p2 = R * bd**2 / beta**2 + R / (X * (1.0 - X))
    q2 = -a2d / V                                                # F_XX = p2 T + q2
    p3, q3 = -R * bd / beta**2, ap / V**2                        # F_VX = p3 T + q3

    A = p1 * p2 - p3**2
    B = p1 * q2 + q1 * p2 - 2.0 * p3 * q3
    C = q1 * q2 - q3**2
    return (-B + np.sqrt(B**2 - 4.0 * A * C)) / (2.0 * A)


@pytest.mark.parametrize("X", (1.0e-6, 1.0 - 1.0e-6))
def test_t_spin_mix_reduces_to_the_pure_fluid_spinodal(vdw_phase, comp_a, comp_b, X):
    """
    tSpinMix(v, x) -> 2 a_i (v - b_i)^2 / (R v^3) as x -> the pure-component
    edge it reduces to (component 1 at X=1, component 2 at X=0) -- the check
    the notebook itself performs symbolically, reproduced here numerically at
    a composition close enough to the edge to resolve the limit.
    """
    eos = comp_a.equation_of_state if X > 0.5 else comp_b.equation_of_state
    V = 5.0 * eos.b
    T_spin = _notebook_t_spin_mix(vdw_phase, V, X)
    T_pure = 2.0 * eos.a * (V - eos.b)**2 / (R * V**3)
    assert rel_err(T_spin, T_pure) < 1.0e-4


@pytest.mark.parametrize("X", (0.2, 0.35, 0.5, 0.65, 0.8))
def test_d2G_vanishes_on_the_notebooks_spinodal_surface(vdw_phase, X):
    """
    A point (V, X, T_spin) on the notebook's ``tSpinMix`` surface is a root
    of :meth:`vdw_one_fluid_phase.d2G` at the pressure the mixture actually
    has there -- ``G_XX = det(Hessian) / F_VV`` (see :meth:`d2G`'s
    docstring), so the two zero sets coincide exactly.
    """
    b1 = vdw_phase.component1.equation_of_state.b
    b2 = vdw_phase.component2.equation_of_state.b
    V = 4.0 * (X * b1 + (1.0 - X) * b2)

    T_spin = _notebook_t_spin_mix(vdw_phase, V, X)
    P_spin = float(VanDerWaals(vdw_phase._a(X), vdw_phase._b(X)).P(T_spin, V))

    assert abs(float(vdw_phase.d2G(X, P_spin, T_spin))) < 1.0e-3 * R * T_spin


# ---------------------------------------------------------------------------
# The vapour branch's own mechanical spinodal (fVV = 0)
# ---------------------------------------------------------------------------
#
# Diagnosed while fixing model.solvers.critical's inability to trace this
# phase's critical line: a composition scan at fixed (P, T) can sweep the
# "vapour" branch straight through its own dP/dV = 0, where Vp = -fVX/fVV
# (and d2G's F_VX^2/F_VV Schur complement) divide by fVV. Measured directly
# (walking the adjacent representable T values at a real state of this
# phase): the float64 residual of fVV's subtraction at the true crossing is
# about one ULP relative to the terms subtracted, and whether that residual
# happens to land on exactly 0.0 or merely near it is a coincidence of the
# particular a, b in play -- for this phase's own N2/CH4 parameters at
# X=0.5 it straddles zero without ever landing on it exactly (checked; see
# config.FVV_CANCELLATION_ULPS). Reaching either state through the real
# (X, P, T) -> V cubic solve is a rare floating-point coincidence -- searched
# for directly and not found across a realistic (P, T) sweep -- so it is
# reproduced here by construction instead: fVV = R T / beta^2 - 2 a / V^3 is
# solved for a T that puts it within the cancellation band for a freely
# chosen (X, V), and V is injected via monkeypatch rather than found by
# searching P, T for the cubic to land on it.


def test_v_family_raises_at_the_mechanical_spinodal(monkeypatch, vdw_phase):
    """fVV within the cancellation band must raise a catchable ValueError.

    Left unguarded, dividing by an fVV this close to zero produces a finite
    but numerically meaningless Vp/Vpp/Vppp and d2G with no warning at all
    (the dangerous case), or -- if the residual happens to land on exactly
    0.0 -- silently +-inf outside a warnings-as-errors run, or an uncaught
    ``RuntimeWarning`` under this project's own ``error::RuntimeWarning``
    test policy (``pyproject.toml``), which ``_spinodal_roots``'s
    ``except (ArithmeticError, ValueError)`` (and
    :meth:`model.solvers.critical.critical._nearest_critical`'s own grid scan)
    would not catch, since ``RuntimeWarning`` is a ``Warning``, not an
    ``ArithmeticError``/``ValueError``.
    """
    X = 0.5
    b = vdw_phase._b(X)
    a = vdw_phase._a(X)
    V = 5.0 * b
    beta = V - b
    T = 2.0 * a * beta**2 / (R * V**3)  # puts fVV(X, ., T) within ~1 ULP of 0
    P = R * T / beta - a / V**2  # the exact vdW pressure at (T, V, X)

    monkeypatch.setattr(vdw_phase, "V", lambda *args, **kwargs: V)
    with pytest.raises(ValueError, match="mechanical spinodal"):
        vdw_phase._v_family(X, P, T)


def test_v_family_does_not_raise_away_from_the_mechanical_spinodal(vdw_phase):
    """An ordinary state, nowhere near fVV = 0, must not trip the guard.

    Companion to the previous test: the cancellation guard must not be so
    wide that it starts rejecting states that carry perfectly good curvature
    information.
    """
    v = vdw_phase._v_family(0.5, 1.0e5, 300.0)
    assert np.isfinite(v.fVV)
    assert v.fVV > 0.0


@pytest.mark.parametrize("P,T", ((4.0e6, 150.0), (3.0e6, 140.0), (4.5e6, 165.0)))
def test_d2G_scan_never_lets_a_runtime_warning_escape(vdw_phase, P, T):
    """A fine composition scan must not raise an uncaught ``RuntimeWarning``.

    This is the realistic regression case: :meth:`~model.thermo.phase.
    vdw_one_fluid_phase.vdw_one_fluid_phase._spinodal_roots` (400 points) and
    :meth:`model.solvers.critical.critical._nearest_critical`'s pre-scan both
    sweep a composition grid at fixed (P, T) calling ``d2G`` exactly like
    this. Every raised ``ValueError`` is caught and skipped -- the point is
    simply unevaluable, not a test failure -- but an uncaught
    ``RuntimeWarning`` (see the previous test's docstring) is not caught by
    that clause and must not occur.
    """
    for X in np.linspace(1.0e-6, 1.0 - 1.0e-6, 2000):
        try:
            vdw_phase.d2G(float(X), P, T)
        except ValueError:
            pass


# ---------------------------------------------------------------------------
# Kinks of the stable-root Gibbs curve
# ---------------------------------------------------------------------------

# A state 2 bar below the critical line where the three-root interval is only
# about 1.5e-3 wide: narrower than the 2.5e-3 spacing of the composition grid
# the kink search used to bracket sign changes on, which therefore found no
# kink here at all.
_NARROW_P, _NARROW_T = 4.4369e6, 185.0


@pytest.mark.parametrize("P,T", [(2.0e6, 120.0), (3.0e6, 150.0), (4.0e6, 170.0),
                                 (_NARROW_P, _NARROW_T), (8.0e6, 200.0)])
def test_three_root_intervals_are_where_the_volume_cubic_has_three_roots(
        vdw_phase, P, T):
    """The discriminant's intervals agree with a direct count of the cubic's roots.

    Inside each interval, even close to its edges, the cubic has three roots;
    just outside it, and anywhere on a fine grid away from every interval, it
    has one. The last state is supercritical for every composition, so it has
    no interval at all.
    """
    intervals = vdw_phase._three_root_intervals(P, T)
    if T >= 200.0:
        assert intervals == []

    def n_roots(X: float) -> int:
        return vdw_phase._eos_at(X).volume_roots(P, T).size

    for lo, hi in intervals:
        width = hi - lo
        for X in (lo + 1e-2 * width, 0.5 * (lo + hi), hi - 1e-2 * width):
            assert n_roots(X) == 3
        for X in (lo - 0.05 * width, hi + 0.05 * width):
            if 0.0 < X < 1.0:
                assert n_roots(X) == 1
    for X in np.linspace(1e-4, 1.0 - 1e-4, 2001):
        if all(X < lo - 1e-6 or X > hi + 1e-6 for lo, hi in intervals):
            assert n_roots(float(X)) == 1


def test_kink_is_found_in_a_three_root_interval_narrower_than_a_grid(vdw_phase):
    """The stable root changes sheet once, and the kink search finds where.

    At the kink the liquid and vapour roots have equal Gibbs energy, and the
    stable volume is on the liquid sheet just below it and on the vapour sheet
    just above it.
    """
    P, T = _NARROW_P, _NARROW_T
    ph = vdw_one_fluid_phase(vdw_phase.component1, vdw_phase.component2,
                             k12=vdw_phase.k12, root="stable")
    ((lo, hi),) = ph._three_root_intervals(P, T)
    assert hi - lo < 2.0e-3
    (kink,) = ph.corners(P, T)
    assert lo < kink < hi

    def G(X: float, branch: str) -> float:
        V = ph.V(X, P, T, branch=branch)
        return float(ph.F(T, V, X, branch=branch) + P * V)

    assert G(kink, "liquid") == pytest.approx(G(kink, "vapour"), abs=1e-6)
    step = 1e-2 * (hi - lo)
    below, above = kink - step, kink + step
    assert ph.V(below, P, T) == ph.V(below, P, T, branch="liquid")
    assert ph.V(above, P, T) == ph.V(above, P, T, branch="vapour")


# ---------------------------------------------------------------------------
# Vectorised spinodal scan
# ---------------------------------------------------------------------------

_SCAN_STATES = [(P, T) for P in (1.0e5, 6.9e5, 1.8e6, 4.0e6, 8.0e6)
                for T in (80.0, 120.0, 150.0, 185.0, 220.0)]
"""States over the one-fluid window: with ``k12 = 0.3`` many of them carry a
spinodal on both roots, and the ``stable`` root also a kink."""


def _scalar_d2G_grid(ph: vdw_one_fluid_phase, X: np.ndarray, P: float, T: float,
                     branch: str) -> np.ndarray:
    """Reference for ``_d2G_grid``: the scalar Schur complement, ``nan`` where it raises."""
    out = np.full(X.shape, np.nan)
    for i, Xi in enumerate(X):
        try:
            v = ph._v_family(float(Xi), P, T, branch=branch)
        except (ArithmeticError, ValueError):
            continue
        x = ph._x_family(float(Xi), T, v.V, v.beta)
        out[i] = x.fXX - v.fVX**2 / v.fVV
    return out


@pytest.mark.parametrize("branch", ["vapour", "liquid", "stable"])
@pytest.mark.parametrize("k12", [0.05, 0.3])
def test_d2G_grid_matches_scalar_d2G(comp_a, comp_b, k12, branch):
    """The vectorised scan is the scalar ``d2G`` evaluated many times at once.

    Same values to rounding, and ``nan`` exactly where the scalar path raises
    -- which here includes every composition without a liquid root.
    """
    ph = vdw_one_fluid_phase(comp_a, comp_b, k12=k12, root="stable")
    X = np.linspace(1.0e-9, 1.0 - 1.0e-9, 400)
    for P, T in _SCAN_STATES:
        got = ph._d2G_grid(X, P, T, branch)
        want = _scalar_d2G_grid(ph, X, P, T, branch)
        assert np.array_equal(np.isnan(got), np.isnan(want)), (P, T)
        ok = ~np.isnan(want)
        assert got[ok] == pytest.approx(want[ok], rel=1e-12), (P, T)


def test_d2G_grid_is_nan_at_the_mechanical_spinodal(monkeypatch, vdw_phase):
    """The ``fVV`` cancellation guard of ``_v_family`` holds on the grid too.

    Same construction as :func:`test_v_family_raises_at_the_mechanical_spinodal`,
    with the volume cubic itself replaced so that it returns the chosen ``V``.
    """
    import sys

    module = sys.modules[vdw_one_fluid_phase.__module__]
    X = 0.5
    b, a = vdw_phase._b(X), vdw_phase._a(X)
    V = 5.0 * b
    beta = V - b
    T = 2.0 * a * beta**2 / (R * V**3)
    P = R * T / beta - a / V**2
    monkeypatch.setattr(module, "real_cubic_roots_vec",
                        lambda c2, c1, c0, tol: (np.array([1]), *([np.array([V])] * 3)))
    assert np.isnan(vdw_phase._d2G_grid(np.array([X]), P, T)).all()


@pytest.mark.parametrize("root", ["vapour", "stable"])
@pytest.mark.parametrize("k12", [0.05, 0.3])
def test_canyons_unchanged_by_the_vectorised_scan(monkeypatch, comp_a, comp_b, k12, root):
    """Regression: ``canyons`` is what the scalar 400-point scan gave.

    The reference replaces ``_d2G_grid`` with a loop over the scalar ``d2G``
    -- the scan as it was before it was vectorised -- so both find the same
    sign changes on the same grid and refine the same brackets.
    """
    fast = vdw_one_fluid_phase(comp_a, comp_b, k12=k12, root=root)
    slow = vdw_one_fluid_phase(comp_a, comp_b, k12=k12, root=root)
    monkeypatch.setattr(slow, "_d2G_grid",
                        lambda X, P, T, branch=None: _scalar_d2G_grid(slow, X, P, T, root))
    with_gap = 0
    for P, T in _SCAN_STATES:
        got, want = fast.canyons(P, T), slow.canyons(P, T)
        assert len(got) == len(want), (P, T)
        for (lo, hi), (lo_ref, hi_ref) in zip(got, want):
            assert lo == pytest.approx(lo_ref, abs=1e-10)
            assert hi == pytest.approx(hi_ref, abs=1e-10)
        with_gap += bool(fast._spinodal_roots(P, T))
    if k12 == 0.3:
        assert with_gap > 0, "fixture states must include a spinodal"


def _scalar_kinks(ph: vdw_one_fluid_phase, P: float, T: float) -> list[float]:
    """Reference for ``_kinks``: the Maxwell gap sampled one composition at a time."""
    from scipy.optimize import brentq

    def gap(X: float) -> float:
        eos = ph._eos_at(X)
        roots = eos.volume_roots(P, T)
        if roots.size < 3:
            raise ValueError
        return float(-eos.PdVint(T, roots[0], roots[-1]) + P * (roots[-1] - roots[0]))

    def maybe(X: float) -> float | None:
        try:
            return gap(X)
        except ValueError:
            return None

    from model.thermo.phase.vdw_one_fluid_phase import _KINK_SAMPLE_FRACTIONS
    kinks = []
    for lo, hi in ph._three_root_intervals(P, T):
        grid = lo + (hi - lo) * _KINK_SAMPLE_FRACTIONS
        values = [maybe(float(X)) for X in grid]
        for a, b, fa, fb in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
            if fa is None or fb is None or fa * fb > 0.0:
                continue
            kinks.append(brentq(gap, float(a), float(b)))
    return sorted(kinks)


@pytest.mark.parametrize("k12", [0.05, 0.3])
def test_kinks_unchanged_by_the_vectorised_sampling(comp_a, comp_b, k12):
    """Regression: ``_kinks`` finds what the scalar sampling of the gap found."""
    ph = vdw_one_fluid_phase(comp_a, comp_b, k12=k12, root="stable")
    found = 0
    for P, T in _SCAN_STATES + [(_NARROW_P, _NARROW_T), (2.0e6, 120.0)]:
        got, want = ph._kinks(P, T), _scalar_kinks(ph, P, T)
        assert got == pytest.approx(want, abs=1e-10), (P, T)
        found += len(got)
    assert found > 0, "fixture states must include a kink"
