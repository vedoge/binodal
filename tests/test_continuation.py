"""
Predictor-corrector continuation of the P-T curves.

The continuation tracer follows a curve by solving its equations directly, so
it is only as good as three things, each tested here on its own:

* the state derivatives of the chemical potentials that fill its Jacobian --
  the partial molar volumes and entropies, checked against numerical
  derivatives of the chemical potentials for every equation of state;
* the higher composition derivatives of G, V and S that the critical-curve
  Jacobian needs, checked against numerical derivatives of the lower ones;
* the Jacobians of the four sets of curve equations, checked against central
  differences of their residuals, pinned feet included;
* the curves it traces, checked against an independently computed univariant
  curve, against the generalised Clapeyron slope of the three-phase reaction,
  against the regular solution's critical temperature ``W / 2R``, and against
  the marching tracer it replaces.

Two regressions pin down behaviour the marching tracer got wrong or slowly: the
admissibility test that flickered on rounding along example 5's
Olivine-Liquid-Olivine curve, and example 8's line-compound curve, which the
continuation follows with its compound foot pinned at the end of the axis.

Last, the two pieces that make seeding cheap: the grid-then-refine edge scan,
and the tangent cache that lets a system's triples share its pair solves.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import R

from config import CONTINUATION_RESIDUAL_TOL
from model.curves.continuation import continuation_tracer
from model.curves.curve_tracer import CurveTracer
from model.curves.track import Track
from model.examples import example
from model.solvers.coincidence import (TANGENCY_TOL, coincidence,
                                       coincidence_equations,
                                       degenerate_coincidence,
                                       degenerate_equations)
from model.solvers.critical import (critical, critical_equations, trace_critical,
                                    trace_critical_phase)
from model.solvers.univariant import (COINCIDENCE_TOL, _admissible_tangents,
                                      _phase_triples, tangent_cache,
                                      trace_univariant_triple, trace_univariants,
                                      univariant, univariant_equations)
from model.thermo.component import endmember
from model.thermo.phase import binary_phase
from model.thermo.system import binary_system
from tests.conftest import P0, T0, W_REGULAR, constant_excess, rel_err
from tests.test_univariant import (EDGE_DIVISIONS, RESOLUTION, SMALL_EDGE_DIVISIONS,
                                   SMALL_RESOLUTION, SMALL_WINDOW, WINDOW,
                                   _T_univariant, phase_alpha, phase_beta)

# The applet's default P-T window at its default marching resolution.
APP_WINDOW = (1.0e5, 298.15, 2.0e9, 4000.0)
APP_RESOLUTION = ((APP_WINDOW[2] - APP_WINDOW[0]) / 400.0,
                  (APP_WINDOW[3] - APP_WINDOW[1]) / 400.0)

EOS_PAIRS = (("vdw_a", "vdw_b"), ("bm3_a", "bm3_b"), ("rk_a", "rk_b"),
             ("virial_a", "virial_b"), ("berman_a", "berman_b"))
STATES = [(X, P, T) for X in (0.2, 0.8) for P in (1.0e5, 2.0e6) for T in (400.0, 1200.0)]


def _central(f, x: float, relative_steps: tuple[float, ...]) -> list[float]:
    """Central-difference estimates of f'(x), one per relative step.

    Taken at several steps rather than extrapolated to machine precision: the
    best step differs by equation of state -- a gas's volume varies like 1/P, so
    its truncation error wants a small step, while a solid's pressure integral
    carries quadrature noise near 1e-10 J/mol, which wants a large one.
    """
    scale = max(abs(x), 1.0)
    return [(f(x + r * scale) - f(x - r * scale)) / (2 * r * scale)
            for r in relative_steps]


def _matches_a_central_difference(value: float, f, x: float,
                                  relative_steps=(1e-2, 1e-3, 1e-4, 1e-5)) -> bool:
    """Whether ``value`` agrees with a central difference of f at x to 1e-6."""
    return min(rel_err(value, estimate)
               for estimate in _central(f, x, relative_steps)) < 1e-6


def _pixels(track: Track, window, resolution) -> np.ndarray:
    """A track's vertices in pixel units of the marching resolution."""
    return np.array([[(p.P - window[0]) / resolution[0],
                      (p.T - window[1]) / resolution[1]] for p in track.points])


def _distances(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Distance from each point to the nearest segment of a polyline."""
    a, b = polyline[:-1], polyline[1:]
    ab = b - a
    length2 = np.maximum((ab ** 2).sum(axis=1), 1e-300)
    out = []
    for p in points:
        s = np.clip(((p - a) * ab).sum(axis=1) / length2, 0.0, 1.0)
        out.append(np.sqrt(((p - (a + s[:, None] * ab)) ** 2).sum(axis=1)).min())
    return np.array(out)


def _hausdorff(one: Track, other: Track, window, resolution) -> float:
    """Symmetric Hausdorff distance between two tracks, in pixels."""
    p, q = _pixels(one, window, resolution), _pixels(other, window, resolution)
    return float(max(_distances(p, q).max(), _distances(q, p).max()))


# ---------------------------------------------------------------------------
# Partial molar quantities: the pressure and temperature Jacobian columns
# ---------------------------------------------------------------------------


@pytest.fixture(params=EOS_PAIRS, ids=[a.split("_")[0] for a, _ in EOS_PAIRS])
def mixed_phase(request, cp_a, cp_b) -> binary_phase:
    """A regular solution of two distinct endmembers on one equation of state."""
    eos_1, eos_2 = (request.getfixturevalue(name) for name in request.param)
    c1 = endmember(eos_1, cp_a, np.array([P0, T0, -1.0e5, 150.0]))
    c2 = endmember(eos_2, cp_b, np.array([P0, T0, -1.5e5, 220.0]))
    return binary_phase(c1, c2, constant_excess(W_REGULAR))


@pytest.mark.parametrize("X, P, T", STATES)
def test_dmu_dP_is_the_pressure_derivative_of_both_potentials(mixed_phase, X, P, T):
    """
    ``dmu_dP`` returns the partial molar volumes, which must be the pressure
    derivatives of ``mu1`` and ``mu2`` themselves. The chemical potentials
    integrate the equation of state over pressure, so this also checks that the
    volume branch read here is the one that integral follows.
    """
    dmu1, dmu2 = mixed_phase.dmu_dP(X, P, T)
    assert _matches_a_central_difference(
        dmu1, lambda p: float(mixed_phase.mu1(X, p, T)), P)
    assert _matches_a_central_difference(
        dmu2, lambda p: float(mixed_phase.mu2(X, p, T)), P)


@pytest.mark.parametrize("X, P, T", STATES)
def test_dmu_dT_is_the_temperature_derivative_of_both_potentials(mixed_phase, X, P, T):
    """``dmu_dT`` returns minus the partial molar entropies, the T derivatives of mu."""
    dmu1, dmu2 = mixed_phase.dmu_dT(X, P, T)
    assert _matches_a_central_difference(
        dmu1, lambda t: float(mixed_phase.mu1(X, P, t)), T)
    assert _matches_a_central_difference(
        dmu2, lambda t: float(mixed_phase.mu2(X, P, t)), T)


@pytest.mark.parametrize("X, P, T", STATES)
def test_composition_derivatives_of_V_and_S(mixed_phase, X, P, T):
    """``dV_dX`` and ``dS_dX`` differentiate the phase's own V and S."""
    assert _matches_a_central_difference(
        float(mixed_phase.dV_dX(X, P, T)), lambda x: float(mixed_phase.V(x, P, T)), X)
    assert _matches_a_central_difference(
        float(mixed_phase.dS_dX(X, P, T)), lambda x: float(mixed_phase.S(x, P, T)), X)


@pytest.mark.parametrize("X, P, T", STATES)
def test_partial_molar_quantities_recombine_into_the_molar_ones(mixed_phase, X, P, T):
    """Gibbs-Duhem: X V1 + (1 - X) V2 = V and likewise for S, identically."""
    V1, V2 = mixed_phase.dmu_dP(X, P, T)
    mS1, mS2 = mixed_phase.dmu_dT(X, P, T)
    assert rel_err(X * V1 + (1 - X) * V2, float(mixed_phase.V(X, P, T))) < 1e-12
    assert rel_err(-(X * mS1 + (1 - X) * mS2), float(mixed_phase.S(X, P, T))) < 1e-12


@pytest.mark.parametrize("X, P, T", STATES)
def test_higher_composition_derivatives_of_G(mixed_phase, X, P, T):
    """``d3G`` and ``d4G`` differentiate ``d2G`` and ``d3G`` in turn."""
    assert _matches_a_central_difference(
        float(mixed_phase.d3G(X, P, T)), lambda x: float(mixed_phase.d2G(x, P, T)), X)
    assert _matches_a_central_difference(
        float(mixed_phase.d4G(X, P, T)), lambda x: float(mixed_phase.d3G(x, P, T)), X)


@pytest.mark.parametrize("X, P, T", STATES)
def test_higher_composition_derivatives_of_V_and_S(mixed_phase, X, P, T):
    """
    The second and third X-derivatives of V and S differentiate the lower ones.
    Volume mixes ideally, so the volume ones vanish, and the first derivative
    they differentiate must be flat in X to match.
    """
    for d_lower, d_upper in ((mixed_phase.dV_dX, mixed_phase.d2V_dX2),
                             (mixed_phase.d2V_dX2, mixed_phase.d3V_dX3)):
        assert d_upper(X, P, T) == 0.0
        assert d_lower(X, P, T) == d_lower(1 - X, P, T)
    assert _matches_a_central_difference(
        float(mixed_phase.d2S_dX2(X, P, T)), lambda x: float(mixed_phase.dS_dX(x, P, T)), X)
    assert _matches_a_central_difference(
        float(mixed_phase.d3S_dX3(X, P, T)), lambda x: float(mixed_phase.d2S_dX2(x, P, T)), X)


@pytest.mark.parametrize("X, P, T", STATES)
def test_curvature_state_derivatives_are_those_of_V_and_S(mixed_phase, X, P, T):
    """
    Maxwell: ``∂(G_XX)/∂T = -S_XX`` and ``∂(G_XXX)/∂T = -S_XXX``, checked against
    numerical T derivatives of ``d2G`` and ``d3G``, so the critical Jacobian's
    temperature column is tied to the phase's own curvature.
    """
    assert _matches_a_central_difference(
        -float(mixed_phase.d2S_dX2(X, P, T)), lambda t: float(mixed_phase.d2G(X, P, t)), T)
    assert _matches_a_central_difference(
        -float(mixed_phase.d3S_dX3(X, P, T)), lambda t: float(mixed_phase.d3G(X, P, t)), T)


# ---------------------------------------------------------------------------
# The curve equations: analytic Jacobians against central differences
# ---------------------------------------------------------------------------


def _check_jacobian(equations, P: float, T: float, u: np.ndarray) -> None:
    """Assert an equation set's analytic Jacobian matches central differences."""
    dF_dP, dF_dT, dF_du = equations.jacobian(P, T, u)
    hP, hT, hu = 1e-4 * P, 1e-5 * T, 1e-6
    fd_P = (equations.F(P + hP, T, u) - equations.F(P - hP, T, u)) / (2 * hP)
    fd_T = (equations.F(P, T + hT, u) - equations.F(P, T - hT, u)) / (2 * hT)
    scale = max(np.abs(dF_dP).max(), 1e-30)
    assert np.abs(dF_dP - fd_P).max() < 1e-6 * scale
    scale = max(np.abs(dF_dT).max(), 1e-30)
    assert np.abs(dF_dT - fd_T).max() < 1e-6 * scale
    for k in range(len(u)):
        step = np.zeros(len(u))
        step[k] = hu
        fd_u = (equations.F(P, T, u + step) - equations.F(P, T, u - step)) / (2 * hu)
        assert np.abs(dF_du[:, k] - fd_u).max() < 1e-6 * max(np.abs(dF_du).max(), 1.0)


def test_univariant_jacobian(phase_alpha, phase_beta):
    """The three-phase equations' Jacobian, at a point on the analytic curve."""
    P = 2.2e9
    T = _T_univariant(phase_alpha, phase_beta, P)
    equations = univariant_equations(univariant(phase_alpha, phase_alpha, phase_beta))
    u = equations.seed(P, T)
    assert u is not None
    _check_jacobian(equations, P, T, u)


def test_univariant_jacobian_with_a_pinned_foot(phase_alpha, phase_beta):
    """
    Pinning a foot swaps its two chemical-potential rows for one plus the
    trivial ``u - u_pin`` row; the Jacobian must follow the swap.
    """
    P = 2.2e9
    T = _T_univariant(phase_alpha, phase_beta, P)
    equations = univariant_equations(univariant(phase_alpha, phase_alpha, phase_beta))
    u = equations.seed(P, T)
    equations.pins[2] = "hi"
    equations._layout()
    u[2] = 36.0
    _check_jacobian(equations, P, T, u)


def test_pin_rows_are_not_scaled_as_energies(phase_alpha, phase_beta):
    """
    A pin row, ``u - u_pin``, is in logit units, not energy over ``RT``: the
    corrector's acceptance test must judge it against the step tolerance, not
    multiply it by ``RT`` and compare it with an energy in J/mol.
    """
    P = 2.2e9
    T = _T_univariant(phase_alpha, phase_beta, P)
    equations = univariant_equations(univariant(phase_alpha, phase_alpha, phase_beta))
    equations.seed(P, T)
    equations.pins[2] = "hi"
    equations._layout()
    energy = equations.energy_rows()
    assert [kind != "pin" for kind, _ in equations._rows] == list(energy)
    assert energy.sum() == 3 and (~energy).sum() == 1

    tracer = object.__new__(continuation_tracer)
    tracer.equations = equations
    F = np.zeros(len(energy))
    # A pin row off by 1e-8 logit units times RT is below 1e-3 J/mol, but the
    # pin is not yet satisfied to the step tolerance.
    F[~energy] = 1.0e-8
    assert not tracer._within_tol(F)
    # An energy mismatch just below the tolerance, with the pin satisfied.
    F[~energy] = 0.0
    F[energy] = 0.9 * CONTINUATION_RESIDUAL_TOL / equations.energy_scale
    assert tracer._within_tol(F)


def test_coincidence_jacobian():
    """The double-root equations' Jacobian, at an arbitrary state."""
    system = example(5)
    equations = coincidence_equations(coincidence(system[0], system[1]))
    equations.energy_scale = R * 1500.0
    _check_jacobian(equations, 1.0e9, 1500.0, np.array([-0.7]))


@pytest.mark.parametrize("X0", [0.0, 1.0])
def test_degenerate_jacobian(X0):
    """The endmember equation's Jacobian: the volume and entropy differences."""
    system = example(5)
    equations = degenerate_equations(degenerate_coincidence(system[0], system[1], X0))
    equations.energy_scale = R * 1500.0
    _check_jacobian(equations, 1.0e9, 1500.0, np.empty(0))


def test_critical_jacobian():
    """The critical-point equations' Jacobian, at an arbitrary state."""
    system = example(5)
    equations = critical_equations(critical(system[0]))
    equations.energy_scale = R * 1500.0
    _check_jacobian(equations, 1.0e9, 1500.0, np.array([-0.85]))


# ---------------------------------------------------------------------------
# Traced curves
# ---------------------------------------------------------------------------


def test_tangent_has_the_clapeyron_slope(phase_alpha, phase_beta):
    """
    The null vector of the three-phase Jacobian has the slope of the
    generalised Clapeyron equation, ``dP/dT = ΔS_r / ΔV_r``, for the reaction
    in which the middle foot's phase breaks down into the two outer ones in the
    proportions that balance composition. The reaction's entropy and volume
    come from the phases' own S and V, so this checks the tangent against
    thermodynamics rather than against the solver.
    """
    P = 2.2e9
    T = _T_univariant(phase_alpha, phase_beta, P)
    equations = univariant_equations(univariant(phase_alpha, phase_alpha, phase_beta))
    u = equations.seed(P, T)
    dF_dP, dF_dT, dF_du = equations.jacobian(P, T, u)
    tangent = np.linalg.svd(np.column_stack([dF_dP, dF_dT, dF_du]))[2][-1]
    slope = tangent[0] / tangent[1]

    X = [equations._composition(k, u) for k in range(3)]
    order = np.argsort(X)
    (a, b, c) = order
    lam = (X[c] - X[b]) / (X[c] - X[a])
    V = [float(equations.phases[k].V(X[k], P, T)) for k in range(3)]
    S = [float(equations.phases[k].S(X[k], P, T)) for k in range(3)]
    dV = lam * V[a] + (1 - lam) * V[c] - V[b]
    dS = lam * S[a] + (1 - lam) * S[c] - S[b]
    assert rel_err(slope, dS / dV) < 1e-6


def test_continuation_follows_the_independently_computed_curve(phase_alpha, phase_beta):
    """
    The same end-to-end check the marching tracer passes, held to a tighter
    bound: the continuation converges onto the curve itself rather than into a
    tolerance band around it.
    """
    field = univariant(phase_alpha, phase_alpha, phase_beta)
    tracer = continuation_tracer(field, univariant_equations(field), WINDOW,
                                 RESOLUTION, tol=COINCIDENCE_TOL,
                                 edge_divisions=EDGE_DIVISIONS)
    tracks = tracer.trace()
    assert tracks, "no univariant curve was traced"
    assert tracer.stats["fallbacks"] == 0

    track = max(tracks, key=len)
    for P, T in track:
        assert abs(T - _T_univariant(phase_alpha, phase_beta, P)) < 0.05
    pressures = [P for P, _ in track]
    assert max(pressures) - min(pressures) > 0.5 * (WINDOW[2] - WINDOW[0])


def test_both_methods_find_the_same_univariant_curves(phase_alpha, phase_beta):
    """
    ``trace_univariants`` traces the same curves, with the same tags, whichever
    method it is asked to use -- to within half a pixel.
    """
    system = binary_system(phase_alpha, phase_beta)
    kwargs = dict(edge_divisions=SMALL_EDGE_DIVISIONS)
    marched = trace_univariants(system, SMALL_WINDOW, SMALL_RESOLUTION,
                                method="march", **kwargs)
    followed = trace_univariants(system, SMALL_WINDOW, SMALL_RESOLUTION, **kwargs)
    assert len(followed) == len(marched) > 0
    for old, new in zip(marched, followed):
        assert new.phases == old.phases
        assert _hausdorff(old, new, SMALL_WINDOW, SMALL_RESOLUTION) < 0.5
        assert all(new.stable) == all(old.stable)


def test_unknown_method_is_rejected(phase_alpha, phase_beta):
    """A misspelt method is an error, not a silent fallback to either tracer."""
    system = binary_system(phase_alpha, phase_beta)
    with pytest.raises(ValueError, match="method"):
        trace_univariants(system, SMALL_WINDOW, SMALL_RESOLUTION, method="marching")
    with pytest.raises(ValueError, match="method"):
        trace_critical(system, SMALL_WINDOW, SMALL_RESOLUTION, method="marching")


def test_critical_line_is_the_regular_solution_critical_temperature(phase_alpha,
                                                                    phase_beta):
    """
    A symmetric regular solution's critical point is ``X = 1/2`` at
    ``Tc = W / 2R`` at every pressure; the continuation, which solves the
    critical equations rather than thresholding an error field, lands on it to
    rounding across the whole window.
    """
    window = (1.0e5, 1500.0, 2.0e9, 2100.0)
    resolution = ((window[2] - window[0]) / 40.0, (window[3] - window[1]) / 40.0)
    system = binary_system(phase_alpha, phase_beta)
    field = critical(phase_alpha)
    tracer = continuation_tracer(field, critical_equations(field), window,
                                 resolution, tol=1.0)
    ((track, compositions),) = tracer.trace_records()
    Tc = phase_alpha.excess.W(P0) / (2 * R)
    assert tracer.stats["fallbacks"] == tracer.stats["handoffs"] == 0
    assert np.abs(np.array([p.T for p in track.points]) - Tc).max() < 1e-6 * Tc
    assert np.abs(np.array(compositions) - 0.5).max() < 1e-9
    assert {track.points[0].P, track.points[-1].P} == {window[0], window[2]}
    (traced,) = trace_critical_phase(system, phase_alpha, window, resolution)
    assert len(traced) == len(track)


@pytest.mark.parametrize("number", [1, 5])
def test_critical_lines_match_the_march(number):
    """
    Examples 1 and 5, the two with a critical line in the applet window: the
    same line both ways, within half a pixel, with the same ends and the same
    number of stable points.
    """
    system = example(number)
    marched = trace_critical(system, APP_WINDOW, APP_RESOLUTION, method="march")
    followed = trace_critical(system, APP_WINDOW, APP_RESOLUTION)
    assert len(marched) == len(followed) == 1
    (old,), (new,) = marched, followed
    assert old.phases == new.phases
    assert _hausdorff(old, new, APP_WINDOW, APP_RESOLUTION) < 0.5
    ends_old = _pixels(old, APP_WINDOW, APP_RESOLUTION)[[0, -1]]
    ends_new = _pixels(new, APP_WINDOW, APP_RESOLUTION)[[0, -1]]
    assert np.abs(np.sort(ends_new, axis=0) - np.sort(ends_old, axis=0)).max() < 0.01
    assert sum(old.stable) == sum(new.stable)


def test_degenerate_coincidence_matches_the_march():
    """Example 2's endmember coincidence curves, both ways, within half a pixel."""
    system = example(2)
    for X0 in (0.0, 1.0):
        field = degenerate_coincidence(system[0], system[1], X0)
        marched = CurveTracer(field, APP_WINDOW, APP_RESOLUTION, tol=TANGENCY_TOL).trace()
        tracer = continuation_tracer(field, degenerate_equations(field), APP_WINDOW,
                                     APP_RESOLUTION, tol=TANGENCY_TOL)
        followed = tracer.trace()
        assert len(followed) == len(marched) == 1
        assert tracer.stats["fallbacks"] == tracer.stats["handoffs"] == 0
        assert _hausdorff(marched[0], followed[0], APP_WINDOW, APP_RESOLUTION) < 0.5
        # The ends agree to the marching tracer's own Brent tolerance, a
        # fraction of a pixel; the continuation lands on the edge exactly.
        ends_old = _pixels(marched[0], APP_WINDOW, APP_RESOLUTION)[[0, -1]]
        ends_new = _pixels(followed[0], APP_WINDOW, APP_RESOLUTION)[[0, -1]]
        assert np.abs(ends_new - ends_old).max() < 0.01


def test_interior_coincidence_stays_on_the_curve():
    """Every vertex of example 5's interior coincidence is a double root."""
    system = example(5)
    field = coincidence(system[0], system[1])
    tracer = continuation_tracer(field, coincidence_equations(field), APP_WINDOW,
                                 APP_RESOLUTION, tol=TANGENCY_TOL)
    (track,) = tracer.trace()
    assert tracer.stats["fallbacks"] == tracer.stats["handoffs"] == 0
    assert len(track) > 400
    for i in range(0, len(track), 40):
        assert field(*track.point(i)) < 1e-3


# ---------------------------------------------------------------------------
# Regressions
# ---------------------------------------------------------------------------


def test_example_5_curve_runs_to_the_olivine_critical_endpoint():
    """
    Example 5's Liquid-Liquid-Olivine triple traces its three-phase curve
    (Olivine + Liquid + Olivine) to the critical endpoint where Olivine's gap
    closes, near 10 900 bar and 1804 K -- where the Olivine-Olivine-Liquid
    triple's march also ends.

    Two error fields check it independently. Its own triple's field must read
    every vertex of the first 200 as on the curve: along that stretch the
    Liquid foot lies inside Olivine's spinodals, where the admissibility test
    used to compare the slope with the endmember chord exactly and flip on the
    sign of rounding, punching holes in the field at points on the curve. That
    field cannot see the last stretch at all -- past the point where the Liquid
    foot crosses the Olivine one the line needs Olivine's self-tangent, which a
    Liquid-Liquid-Olivine triple does not contain -- so the whole track is
    checked against the Olivine-Olivine-Liquid field, which does.
    """
    system = example(5)
    liquid, olivine = system[0], system[1]
    field = univariant(liquid, liquid, olivine)
    tracer = continuation_tracer(field, univariant_equations(field), APP_WINDOW,
                                 APP_RESOLUTION, tol=COINCIDENCE_TOL)
    (track,) = tracer.trace()
    assert tracer.stats["fallbacks"] == 0
    P_end, T_end = track.point(-1)
    assert P_end == pytest.approx(1.0894e9, rel=5e-3)
    assert T_end == pytest.approx(1804.1, abs=2.0)
    for i in range(0, 200, 5):
        assert field(*track.point(i)) < COINCIDENCE_TOL
    with_gap = univariant(olivine, olivine, liquid)
    for i in range(0, len(track), 10):
        assert with_gap(*track.point(i)) < COINCIDENCE_TOL
    assert with_gap(*track.point(-1)) < COINCIDENCE_TOL


def test_a_handoff_at_a_critical_endpoint_does_not_retrace_the_curve():
    """
    At a critical endpoint the corrector gives out and hands the curve to the
    marching tracer, which must stop there rather than turn round: its own
    guard against reversing only covers the last half pixel, and example 5's
    Olivine-Olivine-Liquid curve was once walked all the way back to the edge,
    doubling the track and costing a hundred seconds of marching.
    """
    system = example(5)
    liquid, olivine = system[0], system[1]
    field = univariant(olivine, olivine, liquid)
    tracer = continuation_tracer(field, univariant_equations(field), APP_WINDOW,
                                 APP_RESOLUTION, tol=COINCIDENCE_TOL)
    ((track, records),) = tracer.trace_records()
    traced = len(track)

    # Hand the finished curve to the march at its endpoint, as the corrector
    # does when it gives out there.
    tracer._hand_off(track, records)
    pixels = _pixels(track, APP_WINDOW, APP_RESOLUTION)
    for i in range(traced, len(track)):
        assert _distances(pixels[i:i + 1], pixels[:i - 3]).min() >= 1.0
    assert len(track) - traced < 10


def test_example_8_line_compound_curve_is_followed_with_its_foot_pinned():
    """
    Example 8's A-C-Liquid curve rests on compound C, whose tangency lies beyond
    float64's reach near X = 1: the continuation follows it with that foot
    pinned at the end of the axis, the whole way across the window, with no
    help from the marching tracer. Every sampled vertex is on the curve by the
    error field, which solves its tangents independently.
    """
    system = example(8)
    names = [ph.name for ph in system]
    A, C, liquid = (system[names.index(n)] for n in ("A", "C", "Liquid"))
    field = univariant(A, C, liquid)
    equations = univariant_equations(field)
    tracer = continuation_tracer(field, equations, APP_WINDOW, APP_RESOLUTION,
                                 tol=COINCIDENCE_TOL, edge_divisions=2)
    (T_seed,) = tracer.marcher._scan_line(lambda T: field(APP_WINDOW[2], T),
                                          1880.0, 1910.0)
    result = tracer._follow((APP_WINDOW[2], T_seed))
    assert result is not None
    assert "hi" in equations.pins
    assert tracer.stats["handoffs"] == 0
    assert len(result.track) > 400
    for i in range(0, len(result.track), 50):
        assert field(*result.track.point(i)) < COINCIDENCE_TOL


# ---------------------------------------------------------------------------
# Seeding: the edge scan and the shared tangent cache
# ---------------------------------------------------------------------------


def _line_scanner(tol: float = 1.0, edge_divisions: int = 2) -> CurveTracer:
    """A tracer used only for its 1-D scan: 2 divisions of 5 samples on [0, 10]."""
    return CurveTracer(lambda P, T: 0.0, (0.0, 0.0, 10.0, 10.0), (1.0, 1.0),
                       tol=tol, edge_divisions=edge_divisions)


def _counted(f):
    """Wrap a 1-D function, counting its calls in ``.calls``."""
    def wrapped(x):
        wrapped.calls += 1
        return f(x)
    wrapped.calls = 0
    return wrapped


def test_scan_finds_every_crossing_more_than_a_grid_step_apart():
    """
    Two V-shaped zeros in one sub-interval, 2.3 grid steps apart: minimising the
    sub-interval outright finds one of them, the grid finds both.
    """
    scanner = _line_scanner(tol=1e-3)
    hits = scanner._scan_line(lambda x: 50.0 * min(abs(x - 1.3), abs(x - 3.6)), 0.0, 10.0)
    assert np.allclose(sorted(hits), [1.3, 3.6], atol=1e-3)


def test_scan_finds_a_touching_zero_and_one_beside_an_undefined_stretch():
    """
    A quadratic zero -- a curve tangent to the edge -- and a zero right beside a
    stretch where the field is undefined both leave a candidate sample.
    """
    scanner = _line_scanner(tol=1e-3)
    (touching,) = scanner._scan_line(lambda x: 10.0 * (x - 6.2) ** 2, 0.0, 10.0)
    assert touching == pytest.approx(6.2, abs=1e-2)
    (beside,) = scanner._scan_line(
        lambda x: np.inf if x > 7.02 else 40.0 * abs(x - 6.97), 0.0, 10.0)
    assert beside == pytest.approx(6.97, abs=1e-3)


def test_scan_does_not_refine_a_plateau():
    """
    A field that does not vary along the edge, but for rounding, has local
    minima everywhere and no zero. None of them is refined: the scan costs the
    grid samples alone.
    """
    rng = np.random.default_rng(0)
    scanner = _line_scanner()
    f = _counted(lambda x: 500.0 * (1.0 + 1e-15 * rng.standard_normal()))
    assert scanner._scan_line(f, 0.0, 10.0) == []
    assert f.calls == 2 * 5 + 1


def test_tangent_cache_returns_what_a_fresh_solve_does():
    """
    A hit returns the very list the miss solved, and that list is what a fresh
    :func:`_admissible_tangents` call returns. The swapped pair is a separate
    entry: the solve depends on the order of its phases.
    """
    system = example(5)
    liquid, olivine = system[0], system[1]
    P, T = 1.0e9, 1600.0
    cache = tangent_cache()
    first = cache.tangents(liquid, olivine, P, T)
    assert cache.tangents(liquid, olivine, P, T) is first
    fresh = _admissible_tangents(liquid, olivine, P, T)
    assert [(t.x1, t.x2) for t in first] == [(t.x1, t.x2) for t in fresh]
    cache.tangents(olivine, liquid, P, T)
    assert len(cache) == 2


def test_tangent_cache_is_bounded():
    """Beyond its size the least recently used entry is dropped."""
    system = example(5)
    cache = tangent_cache(size=2)
    for T in (1500.0, 1600.0, 1700.0):
        cache.tangents(system[0], system[0], 1.0e9, T)
    assert len(cache) == 2


def test_shared_cache_changes_no_univariant_track(phase_alpha, phase_beta):
    """Tracing with the triples sharing a cache gives exactly the tracks without."""
    system = binary_system(phase_alpha, phase_beta)
    shared = trace_univariants(system, SMALL_WINDOW, SMALL_RESOLUTION,
                               edge_divisions=SMALL_EDGE_DIVISIONS)
    alone = []
    for triple in _phase_triples(system):
        alone += trace_univariant_triple(system, triple, SMALL_WINDOW, SMALL_RESOLUTION,
                                         edge_divisions=SMALL_EDGE_DIVISIONS)
    assert len(shared) == len(alone) > 0
    for one, other in zip(shared, alone):
        assert one.points == other.points and list(one.stable) == list(other.stable)
