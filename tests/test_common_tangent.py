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

from config import TOLERANCE, _X_TOL
from scipy.constants import R
from scipy.special import expit

from scipy.special import logit

from model.solvers.common_tangent import (NO_COMMON_TANGENT, _U_MAX, _U_MIN,
                                          _composition,
                                          common_tangent)
from model.solvers.slope_tangent import slope_tangents
from model.thermo.component import endmember
from model.thermo.phase import binary_phase

from tests.conftest import solved_tangent
from tests.conftest import constant_excess

P_TEST = 1.0e5
T_TEST = 400.0


@pytest.fixture
def gapless(comp_a) -> binary_phase:
    """
    An ideal solution with the same component at both ends: one canyon, and its
    G curve is convex everywhere, so it has no tie line to itself.
    """
    return binary_phase(comp_a, comp_a, constant_excess(0.0))


def test_a_convex_phase_has_no_self_tangent(gapless):
    """
    The reproduction case: seeds straddling the single minimum have nowhere to go
    but onto it, and the solver converges with both ends on the same point.
    That is the trivial solution, not a tie line.
    """
    assert gapless.is_one_canyon(P_TEST, T_TEST), "fixture must have no gap"
    tangent = solved_tangent(gapless, gapless, 0.2, 0.8, P_TEST, T_TEST)
    assert not tangent.valid


@pytest.mark.parametrize("seeds", [(0.2, 0.8), (0.05, 0.95), (0.45, 0.55)])
def test_a_convex_phase_has_no_self_tangent_from_any_seed(gapless, seeds):
    """The answer cannot depend on where the solve was started from."""
    tangent = solved_tangent(gapless, gapless, *seeds, P_TEST, T_TEST)
    assert not tangent.valid


def test_a_miscibility_gap_still_yields_its_tangent(phase_symmetric):
    """
    The distinctness check must not swallow real tie lines. The symmetric phase's
    gap at 400 K spans nearly the whole axis, so its tangent is as far from
    degenerate as the check will ever have to judge.
    """
    x1, x2 = phase_symmetric.minima(P_TEST, T_TEST)
    tangent = solved_tangent(phase_symmetric, phase_symmetric,
                             x1, x2, P_TEST, T_TEST)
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
    tangent = solved_tangent(gapless, gapless, 0.2, 0.8, P_TEST, T_TEST)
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
    tangent = solved_tangent(gapless, gapless, 0.2, 0.8, P_TEST, T_TEST)
    tangent.x1, tangent.x2 = 0.4999999292915468, 0.49999992929154824

    assert tangent.slope() == NO_COMMON_TANGENT
    assert tangent.intercept() == NO_COMMON_TANGENT
    assert tangent.mu_2() == NO_COMMON_TANGENT
    assert tangent.value_at(0.5) == NO_COMMON_TANGENT


def test_a_gapped_phase_gets_its_self_tangent_built(phase_symmetric):
    """
    the self-tangent scan must produce the tie line of a phase that has one.

    It seeds the solve at the canyon minima rather than at the spinodal points
    that bound the gap: on the inflection points d2G vanishes, and the solve
    slides down that flat onto the trivial solution instead of out to the
    tangency points. For the symmetric phase the minima are the answer, so a
    converged solve must come back with them.
    """
    built = slope_tangents(phase_symmetric, phase_symmetric, P_TEST, T_TEST)

    assert len(built) == 1
    tangent = built[0]
    assert tangent.valid
    X_min = phase_symmetric.minima(P_TEST, T_TEST)
    assert len(X_min) == 2
    assert tangent.x1 == pytest.approx(X_min[0])
    assert tangent.x2 == pytest.approx(X_min[1])


def test_a_gapless_phase_gets_no_self_tangent(gapless):
    """
    One canyon, no tie line, and no exception either: an empty list is the
    answer. This is the branch ``is_one_canyon`` guards, and it must be the
    gapless phase that takes it.
    """
    assert slope_tangents(gapless, gapless, P_TEST, T_TEST) == []


def test_a_tilted_gap_still_gets_its_self_tangent(phase_regular, phase_symmetric):
    """
    phase_regular has a spinodal at 400 K but its endmembers differ by ~56
    kJ/mol, which tilts G enough that the upper canyon holds no *stationary
    point* -- ``minima`` comes back one entry short. The gap itself is untouched
    by that tilt, and the tie line must still be found.

    The two are separate facts and were once conflated: a missing stationary
    point was read as a missing gap, and this phase's two-phase field was
    dropped. What actually happens is that the linear endmember term cancels
    from both common-tangent conditions, so the contact compositions are fixed
    by the mixing model alone -- identical to those of the symmetric phase over
    the same model, as asserted below. ``minima_mixed`` shares that invariance
    and keeps both entries, which is why the self-tangent scan seeds from it.
    """
    assert not phase_regular.is_one_canyon(P_TEST, T_TEST)
    assert len(phase_regular.minima(P_TEST, T_TEST)) == 1
    assert len(phase_regular.minima_mixed(P_TEST, T_TEST)) == 2

    built = slope_tangents(phase_regular, phase_regular, P_TEST, T_TEST)
    assert len(built) == 1
    assert built[0].valid

    reference = slope_tangents(phase_symmetric, phase_symmetric, P_TEST, T_TEST)[0]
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
    far = solved_tangent(gapless, binary_phase(high, high, constant_excess(0.0)),
                         0.2, 0.8, P_TEST, T_TEST)

    assert not far.valid
    assert not np.isfinite(far.x1) and not np.isfinite(far.x2)
    assert far.is_degenerate()
    assert far.slope() == NO_COMMON_TANGENT
    assert far.value_at(0.5) == NO_COMMON_TANGENT


class TestTheSolveStaysOnTheCompositionAxis:
    """Solves are done in logit coordinates so that (0, 1) is the whole domain.

    A composition clamped into range would make anything evaluated through it
    constant outside the axis, with a zero derivative there carrying no
    information about which way a root lies. Reading compositions back through
    ``_composition`` instead keeps every coordinate strictly inside the axis.
    """

    def test_the_coordinate_map_round_trips(self):
        for X in (1.0e-9, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 1.0e-9):
            assert _composition(float(logit(X))) == pytest.approx(X, rel=1.0e-9)

    def test_every_coordinate_maps_strictly_inside_the_axis(self):
        """Including the ends of the allowed range, and well past them."""
        for u in (-1.0e6, _U_MIN, -700.0, -36.0, 0.0, 36.0, _U_MAX, 1.0e6):
            X = _composition(u)
            assert 0.0 < X < 1.0

    def test_the_coordinate_bound_is_the_last_one_float64_resolves(self):
        """``_U_MAX`` is set by representability, so it must track float64.

        One step further and ``expit`` returns exactly 1.0, which would hand
        ``mu2`` an endpoint composition where it is -inf.
        """
        assert expit(_U_MAX) < 1.0
        assert expit(_U_MAX + 1.0) == 1.0

    def test_the_lower_bound_is_not_the_mirror_of_the_upper_one(self):
        """float64 does not resolve the two ends of the axis alike.

        Approaching X = 1 what must stay representable is ``1 - X``, and it is
        gone once ``expit`` rounds to 1.0. Approaching X = 0 it is ``X``
        itself, which survives some twenty orders of magnitude further. A
        symmetric bound would stop the search at ~2e-16 and put the tangency
        feet of the applet's line compounds out of reach.
        """
        assert _U_MIN < -_U_MAX
        assert _composition(_U_MIN) < 1.0e-300

    def test_the_lower_bound_stays_clear_of_underflow(self):
        """``expit`` reaches exactly 0.0 at u = -745, where ``mu1`` is -inf."""
        assert expit(_U_MIN) > 0.0
        assert expit(-745.0) == 0.0

class TestLineCompoundsAreReachable:
    """A stoichiometric compound's tangency foot sits far down the axis.

    Examples 6 to 10 of the applet write a line compound as a phase with a
    hugely negative interaction parameter, which makes ``d2G = RT/(X(1-X)) -
    2W`` enormous and positive: the Gibbs curve is a narrow spike at the
    compound's stoichiometry rather than a canyon. A tangent drawn to such a
    phase meets it where ``RT ln X`` balances an interaction term of order
    1e8 J/mol, which is a composition many orders of magnitude below anything
    a phase boundary resolves -- and below what a bound symmetric in the logit
    coordinate can reach. These are the cases that bound was losing.
    """

    def test_the_periclase_forsterite_foot_is_below_a_symmetric_bound(self):
        """The case the asymmetric bound exists for, stated as a number.

        Solved independently of ``common_tangent`` by parameterising the
        tangent on its slope: for a given slope each phase has one foot where
        ``dG`` takes that value, and a common tangent is a slope at which the
        two tangent lines share an intercept.
        """
        from scipy.optimize import brentq

        from model.examples import example

        P, T = 1.0e5, 1500.0
        sys_10 = example(10)
        per = next(p for p in sys_10 if p.name == "Periclase")
        fo = next(p for p in sys_10 if p.name == "Forsterite")

        def intercept(ph, s):
            # xtol must be set explicitly: brentq's default of 2e-12 is an
            # absolute width on the bracket, and would floor the foot at that
            # composition rather than resolve it.
            X = brentq(lambda x: float(ph.dG(x, P, T)) - s,
                       1.0e-300, 1.0 - 1.0e-16,
                       xtol=1.0e-300, rtol=8.9e-16, maxiter=500)
            return float(ph.G(X, P, T)) - s * X, X

        slope = brentq(lambda s: intercept(per, s)[0] - intercept(fo, s)[0],
                       -1.0e6, -1.0e5, xtol=1.0e-6)
        _, X_per = intercept(per, slope)
        _, X_fo = intercept(fo, slope)

        assert X_fo == pytest.approx(1.0 / 3.0, abs=1.0e-3), (
            "the Forsterite foot should sit on Mg2SiO4 stoichiometry")
        assert X_per < _composition(-_U_MAX), (
            "the Periclase foot lies below where a symmetric bound would stop, "
            "which is the whole reason _U_MIN is not -_U_MAX")
        assert _composition(_U_MIN) < X_per, (
            "and above the bound actually used, so the solve can reach it")

    @pytest.mark.parametrize("ex, T, expected", [
        (8, 1000.0, 5),
        (10, 1000.0, 7),
        (10, 1500.0, 7),
    ])
    def test_a_line_compound_system_resolves_its_fields(self, ex, T, expected):
        """Regression: these walked to a single segment before the fix.

        Every tangent leaving the compound that opens the sequence failed to
        solve, so the hull walk had nothing to wrap onto and reported one
        phase stable across the whole axis.

        The counts include the tie line onto the compound at X = 1 (example
        8's C, example 10's SiO2 polymorph), whose foot lies too close to 1 for
        float64 and is found as a pinned tangent. They match the Java applet's
        sections in ``tests/data/java_diagrams.json``.
        """
        from model.examples import example
        from model.solvers import build_tangents, find_stability

        P = 1.0e5
        sys_ = example(ex)
        sequence = find_stability(sys_, build_tangents(sys_, P, T), P, T)
        assert len(sequence) == expected

    def test_the_mgo_sio2_assemblages_are_the_real_minerals(self):
        """Example 10 is the MgO-SiO2 system, so the fields have names.

        Forsterite is Mg2SiO4 and Enstatite MgSiO3, which on this axis are
        X = 1/3 and X = 1/2. Recovering both, in order, either side of a
        periclase field is the physical check that the compounds are being
        placed rather than merely found.
        """
        from model.examples import example
        from model.solvers import build_tangents, find_stability

        P, T = 1.0e5, 1000.0
        sys_ = example(10)
        sequence = find_stability(sys_, build_tangents(sys_, P, T), P, T)
        # Quartz, not Liquid, at the silica end: its tie line to Enstatite has
        # a foot beyond float64 and is a pinned tangent. The Java applet's
        # section at 998.15 K agrees.
        assert [ph.name for ph in sequence.phases()] == [
            "Periclase", "Forsterite", "Enstatite", "Quartz"]
        X = sequence.X
        assert X[2] == pytest.approx(1.0 / 3.0, abs=1.0e-3)
        assert X[4] == pytest.approx(0.5, abs=1.0e-3)


# ---------------------------------------------------------------------------
# The analytic Jacobian of the solve
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("W", [0.0, 5.0e3, 2.0e4])
@pytest.mark.parametrize("u", [-25.0, -4.0, -0.7, 0.0, 1.3, 6.0])
@pytest.mark.parametrize("T", [400.0, 1500.0])
def test_dmu_du_matches_a_central_difference(comp_a, comp_b, W, u, T):
    """
    The Gibbs-Duhem Jacobian must be the derivative of the residual the solve
    actually works with, the chemical potentials read back through the logit
    map. A wrong Jacobian would not give wrong tangents, since those are judged
    on the residual, but it would quietly cost convergence.
    """
    from model.solvers.common_tangent import _dmu_du
    ph = binary_phase(comp_a, comp_b, constant_excess(W))
    h = 1.0e-5
    for index, mu in enumerate((ph.mu1, ph.mu2)):
        fd = (mu(_composition(u + h), P_TEST, T)
              - mu(_composition(u - h), P_TEST, T)) / (2.0 * h)
        analytic = _dmu_du(ph, u, P_TEST, T)[index]
        assert analytic == pytest.approx(fd, rel=1.0e-6, abs=1.0e-4)


def test_dmu_du_is_flat_where_the_coordinate_is_clamped(comp_a, comp_b):
    """
    Outside [_U_MIN, _U_MAX] the composition is clamped, so the residual does not
    move and the Jacobian must say so rather than extrapolate a slope.
    """
    from model.solvers.common_tangent import _dmu_du
    ph = binary_phase(comp_a, comp_b, constant_excess(1.0e4))
    assert _dmu_du(ph, _U_MAX + 1.0, P_TEST, T_TEST) == (0.0, 0.0)
    assert _dmu_du(ph, _U_MIN - 1.0, P_TEST, T_TEST) == (0.0, 0.0)


def test_dmu_du_survives_curvature_overflow(comp_a, comp_b):
    """
    At the lower end of the coordinate range RT/X overflows float64 at high
    temperature, while X(1-X) G'' stays finite and tends to RT. The fallback
    must return that finite limit rather than an infinity.
    """
    from model.solvers.common_tangent import _dmu_du
    T = 4000.0
    ph = binary_phase(comp_a, comp_b, constant_excess(1.0e4))
    X = _composition(_U_MIN)
    assert not np.isfinite(ph.d2G(X, P_TEST, T)), "fixture must overflow"
    dmu1, dmu2 = _dmu_du(ph, _U_MIN, P_TEST, T)
    assert dmu1 == pytest.approx(R * T, rel=1.0e-6)
    assert np.isfinite(dmu2) and abs(dmu2) < 1.0


# ---------------------------------------------------------------------------
# Pinned tangents: a foot beyond float64 reach of X = 1
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def phases():
    """Example 8's phases by name."""
    from model.examples import example
    return {ph.name: ph for ph in example(8)}


class TestPinnedTangents:
    """Tangents to a phase whose foot lies past the last representable composition.

    Reference slopes are the Java applet's, which reaches the same lines by
    halving a foot towards the boundary 25 times and reporting the chord; its
    chord and the pinned line agree to a few hundredths of a J/mol.
    """

    P, T = 6711.2e5, 998.684

    @pytest.mark.parametrize("free, slope_java", [
        ("A", -351693.376922201),
        ("Liquid", -351693.40438946337),
        ("B", -350897.40257051005),
    ])
    def test_tangents_to_example_8s_phase_c_are_found(self, phases, free, slope_java):
        """C's Gibbs minimum lies past X = 1, so every foot on it is at 1 - X ~ 1e-32.

        None of these was found before: the two-equation solve cannot converge
        on a composition float64 rounds to 1.
        """
        from model.solvers.common_tangent import _X_HI

        found = [t for t in slope_tangents(phases[free], phases["C"], self.P, self.T)
                 if t.ph2.name == "C" and t.pinned == "hi"]
        assert len(found) == 1
        tangent = found[0]
        assert tangent.valid
        assert tangent.x2 == _X_HI
        assert float(tangent.slope()) == pytest.approx(slope_java, abs=0.1)
        assert float(tangent.E()) <= TOLERANCE

    def test_the_three_c_tangents_share_one_line_at_the_invariant_curve(self, phases):
        """A-C, A-Liquid and Liquid-C coincide here: a point on Java's A-C-Liquid curve."""
        from model.solvers.univariant import univariant

        field = univariant(phases["A"], phases["C"], phases["Liquid"])
        assert field.error(self.P, self.T) < 0.1

    def test_a_pin_that_would_cut_the_pinned_phase_is_rejected(self, phases):
        """The pin must stand in for a true foot, not for a line crossing the phase.

        Liquid's gradient at the ceiling is far above any tie-line slope, so its
        true foot for such a line lies well inside the axis, where the line
        passes nowhere near its Gibbs energy.
        """
        from model.solvers.common_tangent import _X_HI, _pin_is_faithful

        A, liquid = phases["A"], phases["Liquid"]
        assert float(liquid.dG(_X_HI, self.P, self.T)) > -3.0e5
        assert not _pin_is_faithful(A, 1.0e-20, liquid, "hi", self.P, self.T)

    def test_a_foot_just_inside_the_ceiling_is_pinned_faithfully(self):
        """Example 10's Cristobalite meets Liquid at 1 - X ~ 2.5e-14 at 1500 K.

        Representable, but too close to the ceiling for the two-equation solve,
        and without it the hull wrapped onto the less stable Quartz. The pin is
        accepted because Cristobalite's true foot lies on the line to within
        TOLERANCE; the Java applet's tie line starts at 0.89649.
        """
        from model.examples import example

        P, T = 1.0e5, 1498.15
        phases = {ph.name: ph for ph in example(10)}
        found = slope_tangents(phases["Liquid"], phases["Cristobalite"], P, T)
        assert len(found) == 1
        assert found[0].pinned == "hi"
        assert float(found[0].x1) == pytest.approx(0.8964925, abs=1.0e-5)
