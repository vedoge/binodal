"""
When a common tangent exists, and what a tangent that does not exist reports.

The equilibrium conditions ``common_tangent`` solves -- equal mu1 and equal mu2
across the two ends -- are satisfied trivially by any single point, because a
phase is in equilibrium with itself at its own composition. Every solve therefore
has a degenerate solution available to it, and the only thing separating a real
tie line from that solution is that the two ends are distinct. These tests pin
that boundary down from both sides:

* a phase with no miscibility gap has no self-tangent, and the collapsed solve
  the solver lands on must be reported as no tangent rather than as one;
* a phase with a gap does have one, and it must not be lost to the same check;
* a tangent that does not exist must return NO_COMMON_TANGENT from every
  geometric accessor instead of dividing two vanishing differences.

The distinctness test is made within ``_X_TOL`` rather than exactly. A converged
fsolve leaves the two collapsed ends differing in their last bits -- of order
1e-16 -- so an exact comparison sees a two-phase field one part in 1e16 wide and
reports it as real, with a slope built from that noise.

All quantities are SI (see CLAUDE.md).
"""

from __future__ import annotations

import numpy as np
import pytest

from config import _X_TOL
from model.solvers.common_tangent import NO_COMMON_TANGENT, common_tangent
from model.solvers.solver import _self_tangent
from model.thermo.component import endmember
from model.thermo.phase import binary_phase

P_TEST = 1.0e5
T_TEST = 400.0


@pytest.fixture
def gapless(comp_a) -> binary_phase:
    """
    An ideal solution with the same component at both ends: one canyon, and its
    G curve is convex everywhere, so it has no tie line to itself.
    """
    return binary_phase(comp_a, comp_a, 0.0)


def test_a_convex_phase_has_no_self_tangent(gapless):
    """
    The reproduction case: seeds straddling the single minimum have nowhere to go
    but onto it, and the solver converges with both ends on the same point.
    That is the trivial solution, not a tie line.
    """
    assert gapless.is_one_canyon(P_TEST, T_TEST), "fixture must have no gap"
    tangent = common_tangent(gapless, gapless, 0.2, 0.8, 0.5, P_TEST, T_TEST)
    assert not tangent.valid


@pytest.mark.parametrize("seeds", [(0.2, 0.8), (0.05, 0.95), (0.45, 0.55)])
def test_a_convex_phase_has_no_self_tangent_from_any_seed(gapless, seeds):
    """The answer cannot depend on where the solve was started from."""
    tangent = common_tangent(gapless, gapless, *seeds, 0.5, P_TEST, T_TEST)
    assert not tangent.valid


def test_a_miscibility_gap_still_yields_its_tangent(phase_symmetric):
    """
    The distinctness check must not swallow real tie lines. The symmetric phase's
    gap at 400 K spans nearly the whole axis, so its tangent is as far from
    degenerate as the check will ever have to judge.
    """
    tangent = common_tangent(phase_symmetric, phase_symmetric,
                             phase_symmetric.min_1(P_TEST, T_TEST),
                             phase_symmetric.min_2(P_TEST, T_TEST),
                             0.5, P_TEST, T_TEST)
    assert tangent.valid
    assert not tangent.is_degenerate()
    assert tangent.x2 - tangent.x1 > _X_TOL


def test_a_collapsed_solve_is_degenerate_by_more_than_exact_equality(gapless):
    """
    The two ends of a collapsed solve are not bit-identical, which is why the
    check cannot be an equality. Reaching in and reinstating the compositions the
    solver actually returned -- the constructor overwrites them with
    NO_COMMON_TANGENT once it has ruled the tangent out -- shows the separation
    the check has to catch: nonzero, and far below anything physical.
    """
    tangent = common_tangent(gapless, gapless, 0.2, 0.8, 0.5, P_TEST, T_TEST)
    tangent.x1, tangent.x2 = 0.4999999292915468, 0.49999992929154824

    assert tangent.x1 != tangent.x2, "an exact test would call this a tie line"
    assert 0.0 < abs(tangent.x2 - tangent.x1) < _X_TOL
    assert tangent.is_degenerate()
    assert not tangent.is_common_tangent()


def test_a_degenerate_tangent_has_no_geometry(gapless):
    """
    Slope, intercept and the line itself are undefined without two distinct
    ends, and must say so. A quotient of two vanishing differences would instead
    hand back a plausible-looking number built from rounding error -- and the
    hull walk selects on exactly that number.
    """
    tangent = common_tangent(gapless, gapless, 0.2, 0.8, 0.5, P_TEST, T_TEST)
    tangent.x1, tangent.x2 = 0.4999999292915468, 0.49999992929154824

    assert tangent.slope() == NO_COMMON_TANGENT
    assert tangent.intercept() == NO_COMMON_TANGENT
    assert tangent.mu_2() == NO_COMMON_TANGENT
    assert tangent.value_at(0.5) == NO_COMMON_TANGENT


def test_a_gapped_phase_gets_its_self_tangent_built(phase_symmetric):
    """
    ``_self_tangent`` must produce the tie line of a phase that has one.

    It seeds the solve at the canyon minima rather than at the spinodal points
    that bound the gap: on the inflection points d2G vanishes, and the solve
    slides down that flat onto the trivial solution instead of out to the
    tangency points. For the symmetric phase the minima are the answer, so a
    converged solve must come back with them.
    """
    built = _self_tangent(phase_symmetric, P_TEST, T_TEST)

    assert len(built) == 1
    tangent = built[0]
    assert tangent.valid
    assert tangent.x1 == pytest.approx(phase_symmetric.min_1(P_TEST, T_TEST))
    assert tangent.x2 == pytest.approx(phase_symmetric.min_2(P_TEST, T_TEST))


def test_a_gapless_phase_gets_no_self_tangent(gapless):
    """
    One canyon, no tie line, and no exception either: an empty list is the
    answer. This is the branch ``is_one_canyon`` guards, and it must be the
    gapless phase that takes it.
    """
    assert _self_tangent(gapless, P_TEST, T_TEST) == []


def test_a_tilted_gap_still_gets_its_self_tangent(phase_regular, phase_symmetric):
    """
    phase_regular has a spinodal at 400 K but its endmembers differ by ~56
    kJ/mol, which tilts G enough that the upper canyon holds no *stationary
    point* -- ``min_2`` raises. The gap itself is untouched by that tilt, and the
    tie line must still be found.

    The two are separate facts and were once conflated: a missing stationary
    point was read as a missing gap, and this phase's two-phase field was
    dropped. What actually happens is that the linear endmember term cancels
    from both common-tangent conditions, so the contact compositions are fixed
    by the mixing model alone -- identical to those of the symmetric phase over
    the same model, as asserted below. ``minimum1_mixed``/``minimum2_mixed``
    share that invariance, which is why ``_self_tangent`` seeds from them.
    """
    assert not phase_regular.is_one_canyon(P_TEST, T_TEST)
    with pytest.raises(ValueError, match="no stationary point"):
        phase_regular.min_2(P_TEST, T_TEST)

    built = _self_tangent(phase_regular, P_TEST, T_TEST)
    assert len(built) == 1
    assert built[0].valid

    reference = _self_tangent(phase_symmetric, P_TEST, T_TEST)[0]
    assert built[0].x1 == pytest.approx(reference.x1, abs=1.0e-6)
    assert built[0].x2 == pytest.approx(reference.x2, abs=1.0e-6)


def test_a_tangent_that_does_not_exist_reports_no_geometry(gapless, comp_a):
    """
    A phase lying 50 kJ/mol above another shares no tangent with it at all: the
    solve does not converge and the constructor marks both ends
    NO_COMMON_TANGENT. Infinite compositions are degenerate too, so the accessors
    stay guarded rather than raising out of ``binary_phase.G``.
    """
    high = endmember(comp_a.equation_of_state, comp_a.Cp_model,
                     np.array([comp_a.P0, comp_a.T0, comp_a.H0 + 5.0e4, comp_a.S0]))
    far = common_tangent(gapless, binary_phase(high, high, 0.0),
                         0.2, 0.8, 0.5, P_TEST, T_TEST)

    assert not far.valid
    assert not np.isfinite(far.x1) and not np.isfinite(far.x2)
    assert far.is_degenerate()
    assert far.slope() == NO_COMMON_TANGENT
    assert far.value_at(0.5) == NO_COMMON_TANGENT
