"""
The line geometry of ``common_tangent``, and its degenerate fallbacks.

``tests/test_tangent_list.py`` already exercises tangents as opaque objects
stored in a container. This module is about the line itself: the tangent is the
object every downstream consumer reads chemical potentials off, so ``slope``,
``intercept``, ``mu_2`` and ``value_at`` have to describe the same line the
solve actually found, and they have to say so consistently.

Two facts anchor the tests. First, a common tangent touches both G curves, so
its value at each coexistence composition equals that phase's G there --
independently computable from ``binary_phase`` without reference to the solver.
Second, the intercept *is* mu_2 of the coexisting assemblage, which is the
thermodynamic content of the construction.

The degenerate half of the module covers the other exit: when no tangent exists
the constructor writes ``NO_COMMON_TANGENT`` into both compositions, and every
geometric accessor has to refuse to report a line rather than divide by zero.

All quantities are SI (see CLAUDE.md).
"""

from __future__ import annotations

import numpy as np
import pytest

from model.solvers.common_tangent import NO_COMMON_TANGENT, common_tangent
from model.thermo.phase import binary_phase, phase
from tests.conftest import solved_tangent
from tests.conftest import W_REGULAR, constant_excess, rel_err

P_TEST = 1.0e5
T_TEST = 400.0  # below Tc = W/2R ~ 722 K, so the symmetric phase has a gap


@pytest.fixture
def tangent(phase_symmetric: phase) -> common_tangent:
    """
    The miscibility-gap self-tangent of the symmetric phase at 400 K.

    With identical endmembers G(X) = G(1 - X), so the tangent is horizontal and
    its ends sit at the two canyon minima. That makes every quantity below
    independently predictable: the slope is zero and the intercept is G at
    either end.
    """
    ph = phase_symmetric
    x1, x2 = ph.minima(P_TEST, T_TEST)
    result = solved_tangent(ph, ph, x1, x2, P_TEST, T_TEST)
    assert result.valid, "fixture must produce a valid common tangent"
    return result


@pytest.fixture
def no_tangent(comp_a, comp_b) -> common_tangent:
    """
    A pair of phases with no common tangent at (P_TEST, T_TEST).

    An ideal solution and a regular solution over the same endmembers have G
    curves that meet only at X = 0 and X = 1, so the equal-chemical-potential
    system has no interior solution and the constructor must report failure.
    """
    result = solved_tangent(binary_phase(comp_a, comp_b, constant_excess(0.0)),
                            binary_phase(comp_a, comp_b, constant_excess(W_REGULAR)),
                            0.2, 0.8, P_TEST, T_TEST)
    assert not result.valid, "fixture must fail to find a common tangent"
    return result


# ---------------------------------------------------------------------------
# The line a converged tangent describes
# ---------------------------------------------------------------------------


def test_tangent_touches_the_first_phase_at_its_own_composition(tangent):
    """
    The line's value at x1 is phase 1's Gibbs energy there.

    This is the definition of tangency on the left end, checked against
    ``binary_phase.G`` rather than against the solver's own bookkeeping.
    """
    G1 = float(tangent.ph1.G(tangent.x1, P_TEST, T_TEST))
    assert rel_err(float(tangent.value_at(tangent.x1)), G1) < 1.0e-12


def test_tangent_touches_the_second_phase_at_its_own_composition(tangent):
    """The line's value at x2 is phase 2's Gibbs energy there: tangency on the right end."""
    G2 = float(tangent.ph2.G(tangent.x2, P_TEST, T_TEST))
    assert rel_err(float(tangent.value_at(tangent.x2)), G2) < 1.0e-12


def test_value_at_is_an_affine_function_of_composition(tangent):
    """
    ``value_at`` traces a straight line, not a curve.

    Checked by midpoint linearity, which holds for affine functions and fails
    for anything that has picked up curvature from the phase it was built on.
    """
    left, right = 0.1, 0.9
    midpoint = float(tangent.value_at(0.5 * (left + right)))
    average = 0.5 * (float(tangent.value_at(left)) +
                     float(tangent.value_at(right)))
    assert rel_err(midpoint, average) < 1.0e-12


def test_value_at_zero_is_the_intercept(tangent):
    """The intercept is by definition the line evaluated at X = 0."""
    assert rel_err(float(tangent.value_at(0.0)),
                   float(tangent.intercept())) < 1.0e-14


def test_mu_2_is_the_intercept(tangent):
    """
    mu_2 of the coexisting assemblage is read off the tangent at X = 0.

    The two accessors are documented as the same number under different names;
    this pins that so a future change to one has to change the other.
    """
    assert float(tangent.mu_2()) == float(tangent.intercept())


def test_slope_is_the_shared_composition_derivative(tangent):
    """
    The tangent's slope equals dG/dX of *both* phases at their coexistence
    compositions -- that equality is one of the two common-tangent conditions,
    and it is what makes the chord a tangent rather than a secant.
    """
    slope = float(tangent.slope())
    dG1 = float(tangent.ph1.dG(tangent.x1, P_TEST, T_TEST))
    dG2 = float(tangent.ph2.dG(tangent.x2, P_TEST, T_TEST))
    assert abs(slope - dG1) < 1.0e-6
    assert abs(slope - dG2) < 1.0e-6


def test_symmetric_self_tangent_is_horizontal(tangent):
    """
    With identical endmembers G(X) = G(1 - X), so the two canyon minima sit at
    equal Gibbs energy and the tangent between them is flat.

    A sign error in either mu would tilt this line while leaving the residual
    the solver minimises small, so it is a check the solve itself cannot make.
    """
    assert abs(float(tangent.slope())) < 1.0e-6


def test_symmetric_self_tangent_ends_are_mirror_compositions(tangent):
    """The symmetric phase's coexistence compositions satisfy x1 = 1 - x2."""
    assert abs(float(tangent.x1) + float(tangent.x2) - 1.0) < 1.0e-9


def test_converged_tangent_has_negligible_residual(tangent):
    """
    ``E`` is the root-sum-square of the two common-tangent conditions, so a
    tangent reported stable must carry a residual within TOLERANCE.
    """
    from config import TOLERANCE
    assert float(tangent.E()) <= TOLERANCE


def test_intercept_lies_below_both_endmember_potentials(tangent):
    """
    A two-phase tie line is the lower envelope, so its intercept cannot sit
    above the pure-component-2 chemical potential it is supposed to undercut.
    """
    mu2_pure = float(tangent.ph2.component2.mu(P_TEST, T_TEST))
    assert float(tangent.mu_2()) <= mu2_pure


# ---------------------------------------------------------------------------
# validate(): orientation of the solved tangent
# ---------------------------------------------------------------------------


def test_solved_compositions_come_back_ordered(tangent):
    """x1 is the left end of the tangent and x2 the right one."""
    assert float(tangent.x1) < float(tangent.x2)


def test_reversed_seeds_produce_the_same_ordered_tangent(phase_symmetric, tangent):
    """
    Seeding the solver with the ends the wrong way round gives the same tangent.

    ``validate`` swaps the two ends after the solve, so the seed order must not
    leak into the answer -- a caller scanning a system has no way to know which
    end its seeds correspond to.
    """
    ph = phase_symmetric
    x1, x2 = ph.minima(P_TEST, T_TEST)
    reversed_seeds = solved_tangent(ph, ph, x2, x1, P_TEST, T_TEST)
    assert reversed_seeds.valid
    assert float(reversed_seeds.x1) < float(reversed_seeds.x2)
    assert rel_err(float(reversed_seeds.x1), float(tangent.x1)) < 1.0e-9
    assert rel_err(float(reversed_seeds.x2), float(tangent.x2)) < 1.0e-9


def test_validate_swaps_the_phases_along_with_the_compositions(comp_a, comp_b):
    """
    When ``validate`` swaps x1 and x2 it must swap ph1 and ph2 with them.

    Swapping only the compositions would pair each end with the wrong phase, and
    every geometric accessor -- which evaluates ``ph1.G(x1)`` and ``ph2.G(x2)``
    -- would then describe a line touching neither curve.
    """
    left = binary_phase(comp_a, comp_b, constant_excess(0.0))
    right = binary_phase(comp_a, comp_b, constant_excess(W_REGULAR))
    tangent = solved_tangent(left, right, 0.9, 0.1, P_TEST, T_TEST)
    tangent.x1, tangent.x2 = 0.8, 0.2
    tangent.ph1, tangent.ph2 = left, right

    tangent.validate()

    assert (tangent.x1, tangent.x2) == (0.2, 0.8)
    assert tangent.ph1 is right and tangent.ph2 is left


def test_validate_leaves_an_already_ordered_tangent_alone(comp_a, comp_b):
    """An in-order tangent passes through ``validate`` untouched."""
    left = binary_phase(comp_a, comp_b, constant_excess(0.0))
    right = binary_phase(comp_a, comp_b, constant_excess(W_REGULAR))
    tangent = solved_tangent(left, right, 0.9, 0.1, P_TEST, T_TEST)
    tangent.x1, tangent.x2 = 0.2, 0.8
    tangent.ph1, tangent.ph2 = left, right

    tangent.validate()

    assert (tangent.x1, tangent.x2) == (0.2, 0.8)
    assert tangent.ph1 is left and tangent.ph2 is right


# ---------------------------------------------------------------------------
# The failure exit
# ---------------------------------------------------------------------------


def test_failed_solve_erases_both_compositions(no_tangent):
    """
    A tangent that could not be found reports NO_COMMON_TANGENT for both ends.

    Leaving the unconverged iterates in place would hand a caller two plausible
    compositions with nothing but the ``stable`` flag to say they are meaningless.
    """
    assert no_tangent.x1 == NO_COMMON_TANGENT
    assert no_tangent.x2 == NO_COMMON_TANGENT


@pytest.mark.parametrize("accessor", ["slope", "intercept", "mu_2"])
def test_geometric_accessors_refuse_to_describe_a_failed_tangent(no_tangent, accessor):
    """
    With x1 == x2 the line is not determined, so the accessors return the
    sentinel instead of dividing by zero.
    """
    assert getattr(no_tangent, accessor)() == NO_COMMON_TANGENT


@pytest.mark.parametrize("X", [0.0, 0.25, 0.5, 1.0])
def test_value_at_refuses_to_evaluate_a_failed_tangent(no_tangent, X):
    """``value_at`` returns the sentinel at every composition, not just at the ends."""
    assert no_tangent.value_at(X) == NO_COMMON_TANGENT


def test_degenerate_ends_are_rejected_even_when_they_are_interior(tangent):
    """
    The x1 == x2 guard fires on the compositions themselves, not on the
    NO_COMMON_TANGENT sentinel.

    A converged tangent whose ends are forced together describes a point rather
    than a line, and the accessors must say so; testing this only through the
    sentinel would leave the guard untested for finite inputs.
    """
    tangent.x2 = tangent.x1
    assert tangent.slope() == NO_COMMON_TANGENT
    assert tangent.intercept() == NO_COMMON_TANGENT
    assert tangent.mu_2() == NO_COMMON_TANGENT
    assert tangent.value_at(0.5) == NO_COMMON_TANGENT
    assert not tangent.is_common_tangent()


@pytest.mark.parametrize("x1, x2", [(0.0, 0.5), (0.5, 1.0), (-0.1, 0.5),
                                    (0.5, 1.1), (0.0, 1.0)],
                         ids=["left-at-zero", "right-at-one", "left-negative",
                              "right-above-one", "both-endpoints"])
def test_is_common_tangent_rejects_compositions_outside_the_open_interval(
        tangent, x1, x2):
    """
    Both ends must lie strictly inside (0, 1).

    The endpoints are where mu_1 and mu_2 diverge, so a "tangent" anchored there
    is an artefact of the clamping inside the solve rather than a coexistence.
    """
    tangent.x1, tangent.x2 = x1, x2
    assert not tangent.is_common_tangent()


def test_repr_reports_both_flags_separately(tangent, no_tangent):
    """
    ``__repr__`` carries validity and stability as separate fields, since
    compositions alone do not say whether the tangent means anything, and
    convergence does not say whether it survives the hull.

    A converged tangent is ``valid`` but not yet ``stable``: global stability is
    set by the hull construction, never by the constructor, so a fresh tangent
    reports ``stable=False`` however good it is.
    """
    assert "valid=True" in repr(tangent)
    assert "stable=False" in repr(tangent), (
        "a freshly solved tangent has not been through the hull construction")
    assert "valid=False" in repr(no_tangent)
    assert str(float(tangent.x1)) in repr(tangent)


def test_a_tangent_collapsed_to_a_point_is_not_reported_stable(phase_ideal):
    """
    A convex phase has no miscibility gap, so a self-tangent on it must fail.

    The solve converges on the trivial solution x1 = x2 -- the two conditions
    are satisfied at any single point of one curve, since a point trivially
    shares its own tangent -- and comes back with the ends a couple of ulp
    apart rather than exactly equal. The degeneracy guard is therefore a
    tolerance and not an equality test; with an equality test this "tangent" is
    reported stable, with a zero residual and a zero slope, and a hull
    construction reading the ``stable`` flag would admit a tie line of zero
    width as an equilibrium.
    """
    degenerate = solved_tangent(phase_ideal, phase_ideal,
                                0.2, 0.8, P_TEST, T_TEST)
    assert not degenerate.valid
    assert degenerate.x1 == NO_COMMON_TANGENT
    assert degenerate.x2 == NO_COMMON_TANGENT


def test_ends_closer_than_the_degeneracy_tolerance_are_rejected(tangent):
    """
    The guard is a separation test, not an equality test.

    Two ends a fraction of the tolerance apart describe a point to any useful
    precision, and are refused even though ``==`` would call them distinct.
    """
    from config import _X_TOL

    tangent.x2 = float(tangent.x1) + 0.01 * _X_TOL
    assert tangent.x1 != tangent.x2, "the two ends are not exactly equal"
    assert not tangent.is_common_tangent()
    assert tangent.slope() == NO_COMMON_TANGENT


def test_a_genuinely_separated_tangent_is_not_treated_as_degenerate(tangent):
    """
    The tolerance does not swallow real tie lines: the miscibility-gap tangent
    spans most of the composition axis and is nowhere near degenerate.
    """
    assert abs(float(tangent.x1) - float(tangent.x2)) > 0.5
    assert tangent.is_common_tangent()
    assert tangent.slope() != NO_COMMON_TANGENT


# ---------------------------------------------------------------------------
# The residual E
# ---------------------------------------------------------------------------


def test_E_grows_when_the_ends_are_moved_off_the_solution(tangent):
    """
    ``E`` measures how badly the common-tangent conditions are violated, so
    displacing a converged end must increase it.
    """
    solved = float(tangent.E())
    tangent.x1 = float(tangent.x1) + 0.05
    assert float(tangent.E()) > solved


def test_E_is_non_negative(tangent):
    """``E`` is a root-sum-square, so it cannot come back negative."""
    for x1 in (0.05, 0.2, 0.4):
        tangent.x1 = x1
        assert float(tangent.E()) >= 0.0
        assert np.isfinite(float(tangent.E()))
