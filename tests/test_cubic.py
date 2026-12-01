"""
The closed-form cubic solver behind the cubic equations of state.

Every van der Waals, Redlich-Kwong and virial volume is a real root of a monic
cubic, found by :func:`model.thermo.eos.cubic.real_cubic_roots`. The tests pin
it against roots known by construction, against the two regimes of the closed
form (three real roots, one real root), against the near-double roots of a
spinodal or critical point that the old ``np.roots`` filter kept as real, and
against the one numerically hard case of the equations of state: a liquid
volume thousands of times smaller than ``RT/P`` at low pressure.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import R

from config import _IMAG_TOL
from model.thermo.eos.cubic import (real_cubic_roots, real_cubic_roots_scalar,
                                     real_cubic_roots_vec, roots_above,
                                     roots_above_vec)


def _monic(roots: tuple[float, float, float]) -> tuple[float, float, float]:
    """Coefficients ``(c2, c1, c0)`` of ``(x - r1)(x - r2)(x - r3)``."""
    r1, r2, r3 = roots
    return -(r1 + r2 + r3), r1 * r2 + r1 * r3 + r2 * r3, -r1 * r2 * r3


@pytest.mark.parametrize("roots", [(1.0, 2.0, 3.0), (-5.0, 0.5, 40.0),
                                   (4.3e-5, 1.1e-4, 2.4e-2), (-1.0, 0.0, 1.0)])
def test_three_real_roots_are_recovered(roots):
    """A cubic built from three distinct real roots gives them back, ascending."""
    found = real_cubic_roots(*_monic(roots), _IMAG_TOL)
    assert found == pytest.approx(sorted(roots), rel=1e-12, abs=1e-15)


def test_one_real_root_is_recovered():
    """``(x - 2)(x^2 + 1)`` has the single real root 2; the pair ±i is dropped."""
    found = real_cubic_roots(-2.0, 1.0, -2.0, _IMAG_TOL)
    assert found == pytest.approx([2.0], rel=1e-14)


def test_a_complex_pair_within_tolerance_counts_as_a_double_root():
    """A pair whose imaginary part is below the tolerance is a repeated real root.

    ``(x - 1)((x - 3)^2 + e^2)`` for ``e`` below and above the tolerance: the
    former is a state within rounding of a double root, where the old
    ``np.roots`` filter kept both coincident branches, and so must this.
    """
    for eps, expected in ((0.1 * _IMAG_TOL, [1.0, 3.0, 3.0]), (10.0 * _IMAG_TOL, [1.0])):
        c2, c1, c0 = -7.0, 15.0 + eps**2, -(9.0 + eps**2)
        assert real_cubic_roots(c2, c1, c0, _IMAG_TOL) == pytest.approx(expected, rel=1e-7)


def test_a_liquid_volume_far_below_rt_over_p_keeps_full_precision():
    """At low pressure the liquid root is ~1e7 times smaller than the shift ``c2/3``.

    The closed form alone loses about seven digits to that cancellation there;
    the Newton polish must give them back. The reference is a van der Waals
    cubic built from its three roots.
    """
    b, T = 4.0e-5, 150.0
    V_liquid, V_unstable = 1.3 * b, 3.1 * b
    V_vapour = R * T / 1.0  # 1 Pa
    found = real_cubic_roots(*_monic((V_liquid, V_unstable, V_vapour)), _IMAG_TOL)
    assert found == pytest.approx([V_liquid, V_unstable, V_vapour], rel=1e-13)


def test_agrees_with_numpy_roots_across_van_der_waals_states():
    """Same roots, and the same number of them, as ``np.roots`` over many vdW states.

    Sub- and supercritical, from a millionth of the critical pressure to a
    hundred times it, and within 0.1 % of the critical point.
    """
    rng = np.random.default_rng(0)
    for _ in range(3000):
        a, b = 10**rng.uniform(-3, 1), 10**rng.uniform(-5.5, -4)
        Tc, Pc = 8 * a / (27 * R * b), a / (27 * b * b)
        if rng.random() < 0.5:
            T, P = Tc * 10**rng.uniform(-0.6, 0.8), Pc * 10**rng.uniform(-6, 2)
        else:
            T, P = Tc * (1 + rng.normal(0, 1e-3)), Pc * (1 + rng.normal(0, 1e-3))
        c2, c1, c0 = -(b + R * T / P), a / P, -a * b / P
        reference = np.roots([1.0, c2, c1, c0])
        reference = np.sort(reference[np.abs(reference.imag) < _IMAG_TOL].real)
        found = real_cubic_roots(c2, c1, c0, _IMAG_TOL)
        assert len(found) == len(reference)
        assert found[found > b] == pytest.approx(reference[reference > b], rel=1e-10)


def test_vectorised_roots_match_the_scalar_worker():
    """``real_cubic_roots_vec`` is ``real_cubic_roots_scalar`` elementwise.

    Covers three distinct real roots, one real root with a complex pair, both
    orders of a near-double root, and a liquid volume far below ``RT/P``.
    """
    rng = np.random.default_rng(0)
    cases = [_monic(r) for r in [(1.0, 2.0, 3.0), (-5.0, 0.5, 40.0),
                                 (4.3e-5, 1.1e-4, 2.4e-2), (1.0, 1.0, 2.0),
                                 (1.0, 2.0, 2.0)]]
    cases += [(-2.0, 1.0, -2.0)]
    cases += [tuple(c) for c in rng.normal(size=(200, 3))]
    for b, T, P in ((3.87e-5, 80.0, 1.0e3), (4.31e-5, 150.0, 2.0e6)):
        a = 0.2
        cases.append((-(b + R * T / P), a / P, -a * b / P))
    c2, c1, c0 = (np.array(c) for c in zip(*cases))
    n, r0, r1, r2 = real_cubic_roots_vec(c2, c1, c0, _IMAG_TOL)
    for i, case in enumerate(cases):
        want = real_cubic_roots_scalar(*case, _IMAG_TOL)
        assert n[i] == want[0], case
        assert (r0[i], r1[i], r2[i]) == pytest.approx(want[1:], rel=1e-13, abs=1e-15), case


def test_vectorised_roots_above_match_the_scalar_filter():
    """``roots_above_vec`` keeps the same suffix as ``roots_above`` for every bound."""
    triples = [(3, 1.0, 2.0, 3.0), (1, 2.0, 2.0, 2.0)]
    for n, r0, r1, r2 in triples:
        for lower in (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
            want = roots_above(n, r0, r1, r2, lower)
            got = roots_above_vec(np.array([n]), np.array([r0]), np.array([r1]),
                                  np.array([r2]), np.array([lower]))
            assert got[0][0] == want[0]
            np.testing.assert_array_equal([g[0] for g in got[1:]], want[1:])
