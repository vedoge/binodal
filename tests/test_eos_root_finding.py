"""
How each EOS inverts P(V) to get V(P, T), and what it does when it cannot.

``V`` is the only method on the EOS interface that has to solve rather than
evaluate, so it is the only one with a failure mode of its own. The cubics
(van der Waals, Redlich-Kwong, virial) select a root from ``np.roots``;
Birch-Murnaghan brackets and calls Brent. Both approaches can come back with
nothing, and the project guidelines require that to surface as an informative
exception rather than a NaN.

Two of these guards are reachable and two are not, and the distinction is worth
recording. The van der Waals and Redlich-Kwong cubics both evaluate to a
strictly negative number at V = b and grow without bound as V grows, so a real
root above the covolume always exists and their "no valid root" branches cannot
fire for any P > 0. The virial cubic has no such structure -- a sufficiently
negative third coefficient lifts its local minimum above zero and leaves no
positive real root -- so that guard is reachable and is tested below.

All quantities are SI (see CLAUDE.md).
"""

from __future__ import annotations

import numpy as np
import pytest

from model.thermo.eos.birch_murnaghan import BirchMurnaghan3rd
from model.thermo.eos.redlich_kwong import RedlichKwong
from model.thermo.eos.van_der_waals import VanDerWaals
from model.thermo.eos.virial import Virial
from tests.conftest import rel_err

T_TEST = 298.15
P_TEST = 1.0e5


# ---------------------------------------------------------------------------
# The cubic EOSes always have a root above the covolume
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("P", [1.0e3, 1.0e5, 1.0e8, 1.0e12, 1.0e15],
                         ids=["low", "ambient", "high", "extreme", "absurd"])
def test_van_der_waals_always_finds_a_root_above_the_covolume(vdw_a, P):
    """
    The van der Waals cubic has a real root above b at every positive pressure.

    At V = b the cubic evaluates to -RTb^2/P, which is strictly negative, and it
    grows without bound as V does -- so a sign change above b is guaranteed and
    the "no physically valid volume root" branch is unreachable for P > 0. The
    guard stays as defence in depth; this test records why it never fires, by
    pushing the pressure ten orders of magnitude past anything physical.
    """
    V = float(vdw_a.V(P, T_TEST))
    assert V > vdw_a.b
    assert np.isfinite(V)


@pytest.mark.parametrize("P", [1.0e3, 1.0e5, 1.0e8, 1.0e12, 1.0e15],
                         ids=["low", "ambient", "high", "extreme", "absurd"])
def test_redlich_kwong_always_finds_a_root_above_the_covolume(rk_a, P):
    """
    The same argument holds for Redlich-Kwong: its cubic is -2RTb^2/P at V = b,
    so its own no-root branch is likewise unreachable for P > 0.
    """
    V = float(rk_a.V(P, T_TEST))
    assert V > rk_a.b
    assert np.isfinite(V)


@pytest.mark.parametrize("eos_name", ["vdw_a", "rk_a", "virial_a"])
def test_the_selected_root_reproduces_the_requested_pressure(request, eos_name):
    """
    Root selection returns a volume the EOS agrees with.

    Each of these picks the largest admissible root, which is the vapour-like
    branch; the check that it is the *right* root is that feeding it back
    through ``P`` reproduces the pressure that was asked for.
    """
    eos = request.getfixturevalue(eos_name)
    V = float(eos.V(P_TEST, T_TEST))
    assert rel_err(float(eos.P(T_TEST, V)), P_TEST) < 1.0e-9


# ---------------------------------------------------------------------------
# The virial no-root guard, which is reachable
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("C", [-1.0e-3, -1.0e-1, -1.0],
                         ids=["small", "large", "very-large"])
def test_virial_reports_a_coefficient_set_with_no_positive_volume(C):
    """
    A sufficiently negative third virial coefficient leaves the cubic with no
    positive real root, and that is reported rather than returned as a NaN.

    The cubic's local minimum sits at V = 2RT/3P with value
    -(4/27)(RT/P)^3 - RTC/P, which is positive once -C exceeds (4/27)(RT/P)^2.
    Above that the only real root is negative -- an unphysical volume -- and the
    remaining two are complex. These C values are far outside anything a real
    fluid would produce, which is exactly the case the guard exists to catch.
    """
    with pytest.raises(ValueError, match="No physically valid volume root"):
        Virial(0.0, C).V(P_TEST, T_TEST)


def test_virial_no_root_message_names_the_conditions():
    """The failure names P and T, since the coefficients alone do not locate it."""
    with pytest.raises(ValueError, match=f"P={P_TEST}, T={T_TEST}"):
        Virial(0.0, -1.0).V(P_TEST, T_TEST)


def test_a_physical_virial_coefficient_set_still_inverts(virial_a):
    """
    The guard does not fire for coefficients of a realistic magnitude -- the
    boundary above is far outside the physical range.
    """
    assert float(virial_a.V(P_TEST, T_TEST)) > 0.0


# ---------------------------------------------------------------------------
# Birch-Murnaghan bracketing
# ---------------------------------------------------------------------------


def test_birch_murnaghan_returns_the_reference_volume_at_zero_pressure(bm3_a):
    """
    At P = 0 the third-order Birch-Murnaghan EOS is at its reference volume by
    construction, which fixes the one point on the curve that is known in
    closed form.
    """
    assert rel_err(float(bm3_a.V(0.0, T_TEST)), bm3_a.V0) < 1.0e-9


@pytest.mark.parametrize("P", [1.0e5, 1.0e9, 1.0e11],
                         ids=["ambient", "GPa", "hundred-GPa"])
def test_birch_murnaghan_compresses_under_positive_pressure(bm3_a, P):
    """
    Compression puts the root inside the initial bracket [V0/1000, V0], so the
    expansion loop is never entered for a positive pressure.
    """
    V = float(bm3_a.V(P, T_TEST))
    assert 1.0e-3 * bm3_a.V0 < V < bm3_a.V0
    assert rel_err(float(bm3_a.P(T_TEST, V)), P) < 1.0e-6


@pytest.mark.parametrize("P", [-1.0e9, -5.0e9, -2.0e10],
                         ids=["GPa-tension", "5-GPa-tension", "20-GPa-tension"])
def test_birch_murnaghan_expands_its_bracket_under_tension(bm3_a, P):
    """
    Under tension the root lies above V0, outside the initial bracket, and the
    bracket has to widen to reach it.

    The initial bracket is [V0/1000, V0] and P(V0) = 0, so for negative P the
    residual is positive at both ends and no sign change is available until the
    upper bound is pushed past the root. This is the only path that exercises
    the expansion loop, and a solid under tension -- the metastable branch below
    the P = 0 isochore -- is a state the tracer can legitimately ask about.
    """
    V = float(bm3_a.V(P, T_TEST))
    assert V > bm3_a.V0, "tension must expand the solid past its reference volume"
    assert rel_err(float(bm3_a.P(T_TEST, V)), P) < 1.0e-6


def test_birch_murnaghan_expansion_is_monotonic_in_tension(bm3_a):
    """Greater tension gives greater volume, over the range the loop reaches."""
    volumes = [float(bm3_a.V(P, T_TEST))
               for P in (-1.0e9, -5.0e9, -1.0e10, -2.0e10)]
    assert volumes == sorted(volumes)


@pytest.mark.parametrize("P", [-1.0e12, -1.0e14],
                         ids=["TPa-tension", "hundred-TPa-tension"])
def test_birch_murnaghan_reports_a_tension_it_cannot_bracket(bm3_a, P):
    """
    Past the EOS's minimum pressure no volume produces the requested tension,
    and the bounded expansion loop gives up and says so.

    A Birch-Murnaghan solid has a finite ideal tensile strength -- P(V) turns
    over and returns toward zero at large V -- so a tension beyond it has no
    root at all. Without the iteration cap the loop would double the bound
    forever; with it, the caller gets a ValueError naming the conditions.
    """
    with pytest.raises(ValueError, match="Could not bracket a volume root"):
        bm3_a.V(P, T_TEST)


def test_birch_murnaghan_bracket_failure_names_the_conditions(bm3_a):
    """The bracketing failure reports the P and T it was asked for."""
    with pytest.raises(ValueError, match=f"T={T_TEST}"):
        bm3_a.V(-1.0e14, T_TEST)


def test_birch_murnaghan_bracket_failure_terminates(bm3_b):
    """
    The failure is reached by a bounded loop, not by exhausting the float range.

    Recorded on the second Birch-Murnaghan fixture as well, so the cap is not
    tied to one parameter set.
    """
    with pytest.raises(ValueError, match="Could not bracket"):
        bm3_b.V(-1.0e14, T_TEST)


# ---------------------------------------------------------------------------
# Pressure and temperature validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("P", [0.0, -1.0, -1.0e5],
                         ids=["zero", "negative", "negative-large"])
def test_the_cubic_eoses_reject_non_positive_pressure(vdw_a, rk_a, virial_a, P):
    """
    A cubic EOS is inverted by dividing its coefficients by P, so P = 0 is
    rejected up front instead of producing infinities in the coefficient array.
    """
    for eos in (vdw_a, rk_a, virial_a):
        with pytest.raises(ValueError, match="[Pp]ressure must be positive"):
            eos.V(P, T_TEST)


@pytest.mark.parametrize("T", [0.0, -1.0], ids=["zero", "negative"])
def test_redlich_kwong_rejects_non_positive_temperature(rk_a, T):
    """
    Redlich-Kwong's attraction term carries a sqrt(T) in the denominator, so a
    non-positive temperature is rejected rather than allowed to divide by zero
    or take the root of a negative number.
    """
    with pytest.raises(ValueError, match="[Tt]emperature must be positive"):
        rk_a.V(P_TEST, T)


def test_the_ideal_limits_recover_the_ideal_gas_volume(vdw_ideal, rk_ideal, virial_ideal):
    """
    With the non-ideality switched off, all three cubics return RT/P.

    Three independent root selections converging on the same closed-form answer
    is the strongest available check that each is picking the physical root.
    """
    from scipy.constants import R
    ideal = R * T_TEST / P_TEST
    for eos in (vdw_ideal, rk_ideal, virial_ideal):
        assert rel_err(float(eos.V(P_TEST, T_TEST)), ideal) < 1.0e-9
