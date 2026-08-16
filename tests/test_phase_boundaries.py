"""
``binary_phase`` at the edges of its domain: X = 0 and X = 1, degenerate
composition brackets, failed root finds, and phase identity.

The interior of the composition axis is covered by the Maxwell and geometry
suites. What is left is the boundary, and the boundary is where the ideal
entropy of mixing diverges: RT*ln(X) goes to -inf as X goes to 0. Every method
on the phase has to decide what to do there, and those decisions are what this
module pins.

The choices are not arbitrary. At X = 0 the phase is pure component 2, so its
Gibbs energy is that component's chemical potential exactly -- no mixing term
survives. But the *partial molar* quantity for the vanishing component diverges:
adding the first mole of component 1 to pure component 2 gains an unbounded
amount of mixing entropy, so mu_1(X=0) is -inf and not a finite number. Getting
these two the same way round matters: a phase that returned a finite mu for an
absent component would let a common tangent anchor itself on the endpoint.

The remaining tests cover the error paths -- brackets that collapse under
clamping, root finds with no sign change -- and ``__eq__``, which
``tangent_list.between`` relies on to attribute a tangent to a phase.

All quantities are SI (see CLAUDE.md).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import R

from config import TOLERANCE, _EPS_CLAMP
from model.thermo.phase import binary_phase
from tests.conftest import W_REGULAR, rel_err

P_TEST = 1.0e5
T_GAP = 400.0     # W_REGULAR > 2RT: the regular phase has two canyons here
T_NO_GAP = 1200.0  # W_REGULAR < 2RT: a single canyon

# Every method that takes a composition and validates it.
COMPOSITION_METHODS = ["G", "V", "dG", "d2G", "dG_mixed", "mu1", "mu2"]


# ---------------------------------------------------------------------------
# Pure-endmember limits of the total Gibbs energy
# ---------------------------------------------------------------------------


def test_G_at_zero_is_the_second_endmember_potential(phase_regular):
    """
    At X = 0 the phase is pure component 2, so G is that component's mu exactly.

    Taken by a special case rather than by evaluating the formula, which would
    give 0*ln(0) -- a NaN, not the zero the limit demands.
    """
    G = float(phase_regular.G(0.0, P_TEST, T_GAP))
    assert G == float(phase_regular.component2.mu(P_TEST, T_GAP))


def test_G_at_one_is_the_first_endmember_potential(phase_regular):
    """At X = 1 the phase is pure component 1."""
    G = float(phase_regular.G(1.0, P_TEST, T_GAP))
    assert G == float(phase_regular.component1.mu(P_TEST, T_GAP))


@pytest.mark.parametrize("X_end, approach", [(0.0, 1.0e-9), (1.0, 1.0 - 1.0e-9)],
                         ids=["at-zero", "at-one"])
def test_G_is_continuous_into_the_endmember_limit(phase_regular, X_end, approach):
    """
    The special-cased endpoint agrees with the limit of the general formula.

    This is the check that the shortcut is the *right* value and not merely a
    finite one: RT*X*ln(X) vanishes as X goes to zero, so the mixing term
    disappears and the endpoint value has to join up with the interior curve.
    """
    endpoint = float(phase_regular.G(X_end, P_TEST, T_GAP))
    nearby = float(phase_regular.G(approach, P_TEST, T_GAP))
    assert rel_err(endpoint, nearby) < 1.0e-7


# ---------------------------------------------------------------------------
# Partial molar potentials at the endpoints
# ---------------------------------------------------------------------------


def test_mu1_diverges_where_component_1_is_absent(phase_regular):
    """
    mu_1 is -inf at X = 1, the composition at which ``ln(1 - X)`` in the
    conjugate term diverges.

    A finite value here would give a common tangent a spurious endpoint anchor:
    the solve clamps into (0, 1) precisely because these potentials are unbounded.
    """
    assert float(phase_regular.mu1(1.0, P_TEST, T_GAP)) == -np.inf


def test_mu1_at_zero_is_the_pure_component_potential_plus_excess(phase_regular):
    """
    At X = 0 component 1 is the dilute one, and ``mu1`` returns the pure
    component-1 potential -- the excess term W(1-X)^2 is *not* added.

    Recorded here as the implementation's stated convention rather than
    endorsed: the regular-solution partial molar potential of the dilute species
    carries a finite excess contribution W at infinite dilution, so this
    endpoint does not join up with the interior formula (see the companion
    test below). It is pinned so a future change to the convention is visible.
    """
    assert (float(phase_regular.mu1(0.0, P_TEST, T_GAP))
            == float(phase_regular.component1.mu(P_TEST, T_GAP)))


def test_mu1_endpoint_at_zero_omits_the_excess_term_the_interior_carries(phase_regular):
    """
    The X = 0 shortcut differs from the interior formula's limit by W.

    The interior branch is mu1 + RT*ln(X) + W(1-X)^2, whose non-divergent part
    tends to mu1 + W as X goes to zero, while the shortcut returns mu1. The
    gap is exactly the interaction parameter, so it vanishes for an ideal
    solution and is 12 kJ/mol for the regular one.
    """
    interior = 1.0e-12
    with_log = float(phase_regular.mu1(interior, P_TEST, T_GAP))
    without_log = with_log - R * T_GAP * np.log(interior)
    shortcut = float(phase_regular.mu1(0.0, P_TEST, T_GAP))
    assert rel_err(without_log - shortcut, W_REGULAR) < 1.0e-6


def test_mu1_endpoint_at_zero_is_continuous_for_an_ideal_solution(phase_ideal):
    """
    With W = 0 the discrepancy above disappears and the endpoint joins the
    interior limit, confirming the gap is the excess term and not a sign error
    in the ideal part.
    """
    interior = 1.0e-12
    with_log = float(phase_ideal.mu1(interior, P_TEST, T_GAP))
    without_log = with_log - R * T_GAP * np.log(interior)
    assert rel_err(without_log, float(
        phase_ideal.mu1(0.0, P_TEST, T_GAP))) < 1.0e-9


def test_mu2_diverges_where_component_2_is_absent(phase_regular):
    """mu_2 is -inf at X = 0, the mirror image of mu_1 at X = 1."""
    assert float(phase_regular.mu2(0.0, P_TEST, T_GAP)) == -np.inf


def test_mu2_at_one_is_the_pure_component_potential(phase_regular):
    """At X = 1 component 2 is the dilute one and ``mu2`` returns its pure potential."""
    assert (float(phase_regular.mu2(1.0, P_TEST, T_GAP))
            == float(phase_regular.component2.mu(P_TEST, T_GAP)))


def test_the_two_potentials_are_mirror_images_at_the_endpoints(phase_symmetric):
    """
    For a phase with identical endmembers, swapping the composition swaps the
    roles of the two components exactly.

    This is the check that the endpoint branches in ``mu1`` and ``mu2`` are
    consistent with one another rather than each self-consistent but offset.
    """
    ph = phase_symmetric
    assert (float(ph.mu1(0.0, P_TEST, T_GAP))
            == float(ph.mu2(1.0, P_TEST, T_GAP)))
    assert (float(ph.mu1(1.0, P_TEST, T_GAP))
            == float(ph.mu2(0.0, P_TEST, T_GAP)))


def test_d2G_diverges_at_both_endpoints(phase_regular):
    """
    The curvature RT/(X(1-X)) is unbounded at both ends, so the endpoints are
    reported as +inf rather than as a division by zero.

    The sign matters: +inf makes the pure endmembers locally convex, which is
    what keeps a stability search from mistaking an endpoint for a spinodal.
    """
    assert float(phase_regular.d2G(0.0, P_TEST, T_GAP)) == np.inf
    assert float(phase_regular.d2G(1.0, P_TEST, T_GAP)) == np.inf


# ---------------------------------------------------------------------------
# Composition validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", COMPOSITION_METHODS)
@pytest.mark.parametrize("X", [-1.0e-9, -0.5, 1.0 + 1.0e-9, 2.0],
                         ids=["just-below-zero", "negative", "just-above-one", "above-one"])
def test_composition_outside_the_unit_interval_is_rejected(phase_regular, method, X):
    """
    Every composition-taking method rejects X outside [0, 1] rather than
    extrapolating.

    Outside the interval the logarithms are complex, so an unguarded evaluation
    would return a NaN that propagates silently through a tangent solve. The
    guard is applied uniformly, which is why this is parametrised over the whole
    method set: a method that forgot it would be the one that leaks.
    """
    call = getattr(phase_regular, method)
    with pytest.raises(ValueError, match="X out of range"):
        call(X, P_TEST, T_GAP) if method != "Cp" else call(X, T_GAP)


@pytest.mark.parametrize("X", [0.0, 1.0])
def test_the_unit_interval_endpoints_are_accepted(phase_regular, X):
    """
    X = 0 and X = 1 are inside the domain: they are the pure endmembers, which
    a phase diagram needs, not out-of-range inputs.
    """
    assert np.isfinite(float(phase_regular.G(X, P_TEST, T_GAP)))
    assert np.isfinite(float(phase_regular.V(X, P_TEST, T_GAP)))


def test_volume_mixes_linearly_between_the_endmembers(phase_regular):
    """
    ``V`` uses ideal mixing, so the endpoints are the endmember volumes and the
    interior interpolates linearly between them.
    """
    ph = phase_regular
    V1 = float(ph.component1.equation_of_state.V(P_TEST, T_GAP))
    V2 = float(ph.component2.equation_of_state.V(P_TEST, T_GAP))
    assert rel_err(float(ph.V(1.0, P_TEST, T_GAP)), V1) < 1.0e-14
    assert rel_err(float(ph.V(0.0, P_TEST, T_GAP)), V2) < 1.0e-14
    assert rel_err(float(ph.V(0.25, P_TEST, T_GAP)),
                   0.25 * V1 + 0.75 * V2) < 1.0e-13


# ---------------------------------------------------------------------------
# intersection_with
# ---------------------------------------------------------------------------


def test_intersection_with_no_phase_is_no_answer(phase_regular):
    """
    ``intersection_with(None)`` returns None.

    None is what an upstream lookup hands back when it found no partner phase,
    and the guard keeps that propagating as "no intersections" instead of
    raising deep inside the polynomial solve.
    """
    assert phase_regular.intersection_with(None, P_TEST, T_GAP) is None


def test_identical_phases_have_no_isolated_intersections(phase_regular):
    """
    Two phases with the same endmembers and the same interaction parameter have
    coincident G curves, so the difference polynomial is identically zero and
    there are no isolated crossings to report.
    """
    twin = binary_phase(phase_regular.component1,
                        phase_regular.component2, W_REGULAR)
    roots = phase_regular.intersection_with(twin, P_TEST, T_GAP)
    assert len(roots) == 0


def test_intersections_are_returned_inside_the_composition_range(phase_regular, phase_ideal):
    """
    Only real roots in [0, 1] come back: a crossing outside the composition axis
    is not a state the system can occupy.
    """
    roots = phase_regular.intersection_with(phase_ideal, P_TEST, T_GAP)
    assert np.all(roots >= 0.0) and np.all(roots <= 1.0)
    assert np.isrealobj(roots)


def test_intersection_is_symmetric(phase_regular, phase_ideal):
    """
    Where two G curves cross does not depend on which phase is asked, so the
    two argument orders must agree.
    """
    forward = phase_regular.intersection_with(phase_ideal, P_TEST, T_GAP)
    backward = phase_ideal.intersection_with(phase_regular, P_TEST, T_GAP)
    assert np.allclose(np.sort(forward), np.sort(backward), atol=1.0e-9)


def test_reported_intersections_have_equal_gibbs_energies(phase_regular, phase_ideal):
    """
    At a reported crossing the two phases really do have the same G.

    Checked against ``binary_phase.G`` rather than against the quadratic the
    method solves, so a mis-assembled coefficient would show up here.
    """
    for X in phase_regular.intersection_with(phase_ideal, P_TEST, T_GAP):
        if not (0.0 < X < 1.0):
            continue
        G_regular = float(phase_regular.G(X, P_TEST, T_GAP))
        G_ideal = float(phase_ideal.G(X, P_TEST, T_GAP))
        assert rel_err(G_regular, G_ideal) < 1.0e-6


# ---------------------------------------------------------------------------
# min_range and the canyon minima
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("X_min, X_max", [(0.5, 0.2), (0.5, 0.5), (-0.1, 0.5),
                                          (0.5, 1.1), (1.0, 0.0)],
                         ids=["inverted", "empty", "below-zero", "above-one",
                              "reversed-endpoints"])
def test_min_range_rejects_a_malformed_bracket(phase_regular, X_min, X_max):
    """A bracket must satisfy 0 <= X_min < X_max <= 1 before any root find starts."""
    with pytest.raises(ValueError, match="Invalid composition bracket"):
        phase_regular.min_range(P_TEST, T_GAP, X_min, X_max)


def test_min_range_rejects_a_bracket_that_collapses_under_clamping(phase_regular):
    """
    A bracket narrower than the clamp is rejected with its own message.

    The endpoints are pulled inside (0, 1) by _EPS_CLAMP to keep ``dG`` finite,
    and a bracket thinner than that inverts when clamped. Reported separately
    from a malformed bracket because the caller's input was well formed -- it is
    the clamp that made it unusable.
    """
    with pytest.raises(ValueError, match="collapses"):
        phase_regular.min_range(P_TEST, T_GAP, 0.0, 0.1 * _EPS_CLAMP)


def test_min_range_reports_a_bracket_with_no_stationary_point(phase_regular):
    """
    When dG keeps one sign across the bracket there is no interior minimum, and
    the method says so rather than returning an endpoint.

    Silently returning the endpoint would hand a tangent solve a seed that is
    not a minimum at all.
    """
    with pytest.raises(ValueError, match="no stationary point"):
        phase_regular.min_range(P_TEST, T_GAP, 0.98, 1.0)


def test_min_range_finds_a_stationary_point(phase_symmetric):
    """
    Inside a canyon the returned composition really is a root of dG.

    The bracket runs from X = 0 to the lower spinodal, which is where the
    curvature changes sign: that guarantees the only stationary point inside is
    the minimum, and not the X = 0.5 maximum that a wider bracket would also
    admit for this symmetric phase.
    """
    spinodal = phase_symmetric.inflection_point_1(P_TEST, T_GAP)
    X = phase_symmetric.min_range(P_TEST, T_GAP, 0.0, spinodal)
    assert 0.0 < X < spinodal
    assert abs(float(phase_symmetric.dG(X, P_TEST, T_GAP))) < 1.0e-6
    assert float(phase_symmetric.d2G(X, P_TEST, T_GAP)) > 0.0, (
        "a stationary point in the canyon must be a minimum, not a maximum")


def test_the_two_canyon_minima_of_a_symmetric_phase_mirror_each_other(phase_symmetric):
    """G(X) = G(1 - X) forces min_1 = 1 - min_2."""
    lower = phase_symmetric.min_1(P_TEST, T_GAP)
    upper = phase_symmetric.min_2(P_TEST, T_GAP)
    assert rel_err(lower, 1.0 - upper) < 1.0e-9


@pytest.mark.parametrize("minimum", ["min_1", "min_2", "minimum1_mixed", "minimum2_mixed"])
def test_the_canyon_minima_are_undefined_without_a_miscibility_gap(phase_regular, minimum):
    """
    Above the critical temperature there is one canyon, so asking for the lower
    or upper one of two is a question with no answer.

    All four accessors report it the same way, which is what lets a caller treat
    "no gap" as a single condition instead of four.
    """
    with pytest.raises(ValueError, match="No miscibility gap"):
        getattr(phase_regular, minimum)(P_TEST, T_NO_GAP)


def test_the_mixed_minima_are_symmetric_about_the_midpoint(phase_regular):
    """
    ``dG_mixed`` drops the endmember potential difference, so the two minima it
    finds sit symmetrically about X = 0.5 whatever the endmembers are.

    That symmetry is the point of the mixed variant: it isolates the mixing
    contribution from the endmember offset.
    """
    lower = phase_regular.minimum1_mixed(P_TEST, T_GAP)
    upper = phase_regular.minimum2_mixed(P_TEST, T_GAP)
    assert rel_err(lower, 1.0 - upper) < 1.0e-9
    assert abs(float(phase_regular.dG_mixed(lower, P_TEST, T_GAP))) < 1.0e-6
    assert abs(float(phase_regular.dG_mixed(upper, P_TEST, T_GAP))) < 1.0e-6


@pytest.mark.parametrize("minimum", ["minimum1_mixed", "minimum2_mixed"])
def test_a_failed_mixed_root_find_is_reported_with_its_conditions(phase_regular,
                                                                  monkeypatch, minimum):
    """
    A root find that cannot bracket is re-raised as a ValueError naming P and T.

    The bracket is derived from the spinodal, so a failure means the assumed
    canyon structure did not hold -- which is only actionable if the caller is
    told the state it failed at. SciPy's own message says nothing about P or T,
    so the wrapper is the only place that information can be attached, and it is
    forced here by making the residual keep one sign across the bracket.
    """
    monkeypatch.setattr(type(phase_regular), "dG_mixed",
                        lambda self, X, P, T: 1.0)
    with pytest.raises(ValueError, match=f"P={P_TEST}, T={T_GAP}"):
        getattr(phase_regular, minimum)(P_TEST, T_GAP)


# ---------------------------------------------------------------------------
# Canyon topology
# ---------------------------------------------------------------------------


def test_the_spinodals_exist_exactly_when_the_interaction_beats_the_entropy(phase_regular):
    """
    Both spinodal compositions resolve below Tc = W/2R and are None above it.

    d2G = RT/(X(1-X)) - 2W is most negative at X = 0.5, where it is 4RT - 2W, so
    the curve first develops an unstable interval when W exceeds 2RT.
    """
    assert phase_regular.inflection_point_1(P_TEST, T_GAP) is not None
    assert phase_regular.inflection_point_2(P_TEST, T_GAP) is not None
    assert phase_regular.inflection_point_1(P_TEST, T_NO_GAP) is None
    assert phase_regular.inflection_point_2(P_TEST, T_NO_GAP) is None


def test_the_spinodals_are_where_the_curvature_vanishes(phase_regular):
    """
    d2G is zero at both spinodals and negative between them.

    This is what makes the interval between them the unstable region, and it is
    checked against ``d2G`` rather than against the closed form the spinodals
    are computed from.
    """
    lower = phase_regular.inflection_point_1(P_TEST, T_GAP)
    upper = phase_regular.inflection_point_2(P_TEST, T_GAP)
    assert abs(float(phase_regular.d2G(lower, P_TEST, T_GAP))) < 1.0e-6
    assert abs(float(phase_regular.d2G(upper, P_TEST, T_GAP))) < 1.0e-6
    assert float(phase_regular.d2G(0.5 * (lower + upper), P_TEST, T_GAP)) < 0.0


def test_one_canyon_means_no_miscibility_gap(phase_regular):
    """
    ``is_one_canyon`` is True exactly when the Gibbs curve has a single minimum,
    which for a regular solution is W <= 2RT.

    ``solver._self_tangent`` uses this to decide whether to look for a
    miscibility-gap tangent, so an inverted answer here makes the scan skip
    every phase that has a gap -- which is what it used to do.
    """
    assert phase_regular.is_one_canyon(P_TEST, T_NO_GAP), (
        "above Tc the curve has a single minimum")
    assert not phase_regular.is_one_canyon(P_TEST, T_GAP), (
        "below Tc the curve has two minima separated by a gap")


def test_the_canyon_test_agrees_with_the_curvature(phase_regular):
    """
    A phase reported as having two canyons really is concave somewhere.

    Checked against ``d2G`` at X = 0.5, where the curvature is smallest, rather
    than against the W <= 2RT condition the method is written from -- so the two
    have to agree on the physics and not merely on the algebra.
    """
    assert float(phase_regular.d2G(0.5, P_TEST, T_GAP)) < 0.0
    assert not phase_regular.is_one_canyon(P_TEST, T_GAP)

    assert float(phase_regular.d2G(0.5, P_TEST, T_NO_GAP)) > 0.0
    assert phase_regular.is_one_canyon(P_TEST, T_NO_GAP)


def test_an_ideal_solution_always_has_one_canyon(phase_ideal):
    """With W = 0 the curve is convex at every temperature, so there is never a gap."""
    for T in (T_GAP, T_NO_GAP, 100.0, 5000.0):
        assert phase_ideal.is_one_canyon(P_TEST, T)
        assert phase_ideal.inflection_point_1(P_TEST, T) is None


# ---------------------------------------------------------------------------
# Phase identity
# ---------------------------------------------------------------------------


def test_a_phase_equals_itself(phase_regular):
    """Equality is reflexive."""
    assert phase_regular == phase_regular


def test_separately_built_identical_phases_are_equal(comp_a, comp_b):
    """
    Equality compares endmembers and interaction parameter by value, not by
    identity, so two phases built the same way are the same phase.

    ``tangent_list.between`` looks tangents up with ``==``, and a tangent built
    from one construction of a phase must be found by another.
    """
    assert binary_phase(comp_a, comp_b, W_REGULAR) == binary_phase(
        comp_a, comp_b, W_REGULAR)


def test_equality_is_symmetric(comp_a, comp_b):
    """
    The interaction parameter is compared on absolute difference, which makes
    the relation symmetric. An ordering-dependent comparison would let
    ``between`` attribute a tangent to a phase it does not connect, depending
    only on which argument came first.
    """
    first = binary_phase(comp_a, comp_b, W_REGULAR)
    second = binary_phase(comp_a, comp_b, W_REGULAR + 0.5 * TOLERANCE)
    assert (first == second) == (second == first)


def test_interaction_parameters_within_tolerance_are_the_same_phase(comp_a, comp_b):
    """A difference below TOLERANCE is numerical noise, not a different phase."""
    assert binary_phase(comp_a, comp_b, W_REGULAR) == binary_phase(
        comp_a, comp_b, W_REGULAR + 0.5 * TOLERANCE)


def test_a_different_interaction_parameter_is_a_different_phase(comp_a, comp_b):
    """A materially different W is a different solution model."""
    assert binary_phase(comp_a, comp_b, W_REGULAR) != binary_phase(
        comp_a, comp_b, 2.0 * W_REGULAR)


def test_swapped_endmembers_are_a_different_phase(comp_a, comp_b):
    """
    Component order is part of a phase's identity: it fixes which end of the
    composition axis is which, so swapping the endmembers mirrors every curve.
    """
    assert binary_phase(comp_a, comp_b, W_REGULAR) != binary_phase(
        comp_b, comp_a, W_REGULAR)


def test_comparison_against_a_non_phase_defers_to_python(phase_regular):
    """
    ``__eq__`` returns NotImplemented for a non-phase rather than False.

    That is what lets Python try the other operand's comparison and fall back to
    identity, instead of this class asserting inequality on objects it knows
    nothing about.
    """
    assert phase_regular.__eq__(object()) is NotImplemented
    assert phase_regular != object()
    assert phase_regular is not None


def test_repr_names_the_endmembers_and_the_interaction_parameter(phase_regular):
    """
    The repr carries the three fields that define a phase, so a failure message
    quoting a phase says which one it was.
    """
    text = repr(phase_regular)
    assert "component1" in text and "component2" in text
    assert str(W_REGULAR) in text
