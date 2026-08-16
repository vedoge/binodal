"""
The Berman & Brown (1985) heat-capacity power series.

``BermanBrown`` and ``HaasFisher`` share a functional form but are kept as
separate classes to record which regression a coefficient set came from. That
makes the two easy to confuse, so this module pins ``BermanBrown`` down on its
own terms: the series is checked against its closed form, and each of the two
integrals is checked against a numerically quadratured version of the integrand
the docstring claims it integrates. A copied-but-wrong antiderivative -- the
failure mode duplicated functional forms invite -- shows up there.

The final test then asserts the two classes agree, which is the property that
makes the duplication safe.

All quantities are SI (see CLAUDE.md).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from model.thermo.heat_capacity.berman_brown import BermanBrown
from model.thermo.heat_capacity.haas_fisher import HaasFisher
from tests.conftest import rel_err

# Coefficients of a plausible magnitude for a silicate, in the units the
# constructor documents.
K = (30.0, -100.0, -1.0e5, 1.0e7)

T_GRID = (250.0, 400.0, 700.0, 1200.0)

# Temperature intervals used for the integral checks. The last one is
# deliberately narrow: an antiderivative that is wrong by a constant cancels on
# any interval, but one that is wrong in shape shows up worst where the interval
# is short and the answer is small.
T_INTERVALS = ((300.0, 900.0), (250.0, 1200.0), (400.0, 410.0))


@pytest.fixture
def bb() -> BermanBrown:
    """Berman-Brown Cp with the shared coefficient set."""
    return BermanBrown(*K)


@pytest.fixture
def bb_constant() -> BermanBrown:
    """Berman-Brown reduced to a constant Cp = k0, for closed-form comparisons."""
    return BermanBrown(25.0, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# cp
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
def test_cp_matches_the_documented_series(bb: BermanBrown, T: float):
    """Cp(T) is k0 + k1*T^-0.5 + k2*T^-2 + k3*T^-3, term for term."""
    k0, k1, k2, k3 = K
    expected = k0 + k1 * T**-0.5 + k2 * T**-2 + k3 * T**-3
    assert rel_err(float(bb.cp(T)), expected) < 1.0e-14


@pytest.mark.parametrize("T", T_GRID)
def test_cp_is_linear_in_each_coefficient(T: float):
    """
    The series is linear in (k0, k1, k2, k3), so the model built from a summed
    coefficient set equals the sum of the models built from each set.

    This catches a coefficient assigned to the wrong power, which a single
    all-coefficients-at-once comparison against the same formula would not.
    """
    left = BermanBrown(1.0, 2.0, 3.0e4, 4.0e6)
    right = BermanBrown(10.0, 20.0, 30.0e4, 40.0e6)
    combined = BermanBrown(11.0, 22.0, 33.0e4, 44.0e6)
    assert rel_err(float(combined.cp(T)),
                   float(left.cp(T)) + float(right.cp(T))) < 1.0e-13


def test_cp_of_a_constant_model_is_temperature_independent(bb_constant: BermanBrown):
    """With k1 = k2 = k3 = 0 the series collapses to k0 at every temperature."""
    for T in T_GRID:
        assert float(bb_constant.cp(T)) == pytest.approx(25.0, rel=1.0e-15)


def test_cp_accepts_an_array_of_temperatures(bb: BermanBrown):
    """
    The series is written in NumPy operations, so an array of temperatures must
    come back as the elementwise array of scalar results.
    """
    grid = np.asarray(T_GRID)
    vectorised = np.asarray(bb.cp(grid))
    assert vectorised.shape == grid.shape
    for value, T in zip(vectorised, T_GRID):
        assert rel_err(float(value), float(bb.cp(T))) < 1.0e-15


# ---------------------------------------------------------------------------
# cp_int and ent_int against quadrature
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T0, Tf", T_INTERVALS)
def test_cp_int_integrates_cp(bb: BermanBrown, T0: float, Tf: float):
    """
    The analytical antiderivative reproduces the integral of the very Cp the
    same object reports, computed independently by quadrature.
    """
    numerical, error = quad(lambda T: float(bb.cp(T)), T0, Tf)
    assert rel_err(float(bb.cp_int(T0, Tf)), numerical) < 1.0e-9
    assert error < 1.0e-6 * abs(numerical), "quadrature reference is not tight enough"


@pytest.mark.parametrize("T0, Tf", T_INTERVALS)
def test_ent_int_integrates_cp_over_T(bb: BermanBrown, T0: float, Tf: float):
    """
    ``ent_int`` integrates Cp/T, not Cp: a copied enthalpy antiderivative would
    pass :func:`test_cp_int_integrates_cp` and fail here.
    """
    numerical, error = quad(lambda T: float(bb.cp(T)) / T, T0, Tf)
    assert rel_err(float(bb.ent_int(T0, Tf)), numerical) < 1.0e-9
    assert error < 1.0e-6 * abs(numerical), "quadrature reference is not tight enough"


@pytest.mark.parametrize("integral", ["cp_int", "ent_int"], ids=["enthalpy", "entropy"])
def test_integrals_are_antisymmetric_in_their_limits(bb: BermanBrown, integral: str):
    """Reversing the limits negates the integral, for both integrands."""
    forward = float(getattr(bb, integral)(300.0, 900.0))
    backward = float(getattr(bb, integral)(900.0, 300.0))
    assert rel_err(forward, -backward) < 1.0e-14


@pytest.mark.parametrize("integral", ["cp_int", "ent_int"], ids=["enthalpy", "entropy"])
def test_integrals_are_additive_over_adjacent_intervals(bb: BermanBrown, integral: str):
    """
    Integrating 300 -> 600 -> 900 gives the same answer as 300 -> 900.

    Path independence is the defining property of an antiderivative, and it is
    what lets ``endmember`` accumulate reference-state offsets in any order.
    """
    method = getattr(bb, integral)
    split = float(method(300.0, 600.0)) + float(method(600.0, 900.0))
    assert rel_err(split, float(method(300.0, 900.0))) < 1.0e-13


@pytest.mark.parametrize("integral", ["cp_int", "ent_int"], ids=["enthalpy", "entropy"])
def test_integrals_vanish_on_a_degenerate_interval(bb: BermanBrown, integral: str):
    """An interval of zero width integrates to exactly zero."""
    assert float(getattr(bb, integral)(500.0, 500.0)) == 0.0


def test_constant_cp_integrals_match_their_closed_forms(bb_constant: BermanBrown):
    """
    For Cp = k0 the integrals are k0*(Tf - T0) and k0*ln(Tf/T0).

    This is the limiting case where the answer is known in closed form without
    reference to the implementation's own antiderivative.
    """
    T0, Tf, k0 = 300.0, 900.0, 25.0
    assert rel_err(float(bb_constant.cp_int(T0, Tf)), k0 * (Tf - T0)) < 1.0e-13
    assert rel_err(float(bb_constant.ent_int(T0, Tf)),
                   k0 * np.log(Tf / T0)) < 1.0e-13


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", [0.0, -1.0, -298.15], ids=["zero", "negative", "negative-large"])
def test_cp_rejects_non_positive_temperature(bb: BermanBrown, T: float):
    """
    T <= 0 is rejected rather than being allowed to produce a division by zero
    or a complex T^-0.5.
    """
    with pytest.raises(ValueError, match="[Tt]emperature must be positive"):
        bb.cp(T)


def test_cp_rejects_an_array_containing_a_non_positive_temperature(bb: BermanBrown):
    """
    The guard uses ``np.any``, so one bad entry rejects the whole array rather
    than quietly returning a NaN alongside good values.
    """
    with pytest.raises(ValueError, match="[Tt]emperature must be positive"):
        bb.cp(np.array([300.0, -1.0, 900.0]))


@pytest.mark.parametrize("integral", ["cp_int", "ent_int"], ids=["enthalpy", "entropy"])
@pytest.mark.parametrize("T0, Tf", [(0.0, 900.0), (300.0, 0.0), (-300.0, 900.0),
                                    (300.0, -900.0), (0.0, 0.0)],
                         ids=["lower-zero", "upper-zero", "lower-negative",
                              "upper-negative", "both-zero"])
def test_integrals_reject_non_positive_limits(bb: BermanBrown, integral: str,
                                              T0: float, Tf: float):
    """
    Either limit at or below absolute zero is rejected. Both antiderivatives
    have a pole at T = 0 (and ``ent_int`` a logarithm), so an unguarded call
    would return an infinity or a NaN instead of raising.
    """
    with pytest.raises(ValueError, match="[Tt]emperatures must be positive"):
        getattr(bb, integral)(T0, Tf)


# ---------------------------------------------------------------------------
# Agreement with HaasFisher
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", T_GRID)
def test_agrees_with_haas_fisher_on_shared_coefficients(bb: BermanBrown, T: float):
    """
    The two classes implement the same four-term series and differ only in the
    source they attribute coefficients to, so on identical coefficients they
    must agree to the last bit.

    This is the test that justifies keeping them separate: if it ever fails, one
    of the two has drifted and the duplication has become a real fork.
    """
    hf = HaasFisher(*K)
    assert float(bb.cp(T)) == float(hf.cp(T))


@pytest.mark.parametrize("T0, Tf", T_INTERVALS)
def test_integrals_agree_with_haas_fisher(bb: BermanBrown, T0: float, Tf: float):
    """Both antiderivatives agree with Haas-Fischer's on identical coefficients."""
    hf = HaasFisher(*K)
    assert float(bb.cp_int(T0, Tf)) == float(hf.cp_int(T0, Tf))
    assert float(bb.ent_int(T0, Tf)) == float(hf.ent_int(T0, Tf))
