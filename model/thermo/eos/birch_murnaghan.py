from __future__ import annotations

import sys
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.constants import R
from scipy.optimize import brentq

from model.thermo.eos.eos import eos

type num = np.number[Any]


class BirchMurnaghan3rd(eos):
    """Third-order Birch-Murnaghan finite-strain equation of state.

    Implements: P(V) = (3/2)K₀[(V₀/V)^(7/3) - (V₀/V)^(5/3)]·
                       {1 + (3/4)(K₀' - 4)[(V₀/V)^(2/3) - 1]}

    This is an isothermal EOS: V₀, K₀, and K₀' are defined at a single reference
    state, and P depends only on V. Temperature is accepted to satisfy the abstract
    eos interface but does not affect calculations.

    :param V0: Reference molar volume in m³/mol.
    :type V0: num
    :param K0: Reference isothermal bulk modulus in Pa.
    :type K0: num
    :param K0p: Pressure derivative of bulk modulus at reference state (K₀', dimensionless).
    :type K0p: num
    :raises ValueError: If V0 ≤ 0 or K0 ≤ 0.
    """

    V0: num
    K0: num
    K0p: num

    def __init__(self, V0: num, K0: num, K0p: num):
        """Initialize Birch-Murnaghan EOS with parameters.

        :param V0: Reference molar volume in m³/mol.
        :type V0: num
        :param K0: Reference isothermal bulk modulus in Pa.
        :type K0: num
        :param K0p: Pressure derivative of bulk modulus at reference state.
        :type K0p: num
        :raises ValueError: If V0 ≤ 0 or K0 ≤ 0.
        """
        if V0 <= 0 or K0 <= 0:
            raise ValueError(
                f"Invalid Birch-Murnaghan parameters: V0={V0}, K0={K0}")
        self.V0 = V0
        self.K0 = K0
        self.K0p = K0p

    def P(self, T: num, V: num) -> ArrayLike:
        """Compute pressure from molar volume.

        Temperature is not used (see class docstring).

        :param T: Temperature in K (unused).
        :type T: num
        :param V: Molar volume in m³/mol.
        :type V: num
        :return: Pressure in Pa.
        :rtype: ArrayLike
        :raises ValueError: If V ≤ 0.
        """
        V = np.asarray(V, dtype=float)
        if np.any(V <= 0):
            raise ValueError(f"Molar volume must be positive; got V={V}")
        x = self.V0 / V
        a = 0.75 * (self.K0p - 4.0)
        return 1.5 * self.K0 * (x**(7.0 / 3.0) - x**(5.0 / 3.0)) * (1.0 + a * (x**(2.0 / 3.0) - 1.0))

    def volume_roots(self, P: num, T: num) -> NDArray[num]:
        """Find the molar volume at (P, T).

        Inverts P(V) using bracketed root search, rather than falling back
        on the base class's generic scan. When K₀' ≠ 4, the inverse has no
        closed form. Uses geometric bracket expansion from [10⁻³V₀, V₀]
        until the function changes sign, then applies Brent's method.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K (unused).
        :type T: num
        :return: The single molar volume root, in m³/mol -- this EOS is
                 isothermal and P(V) is monotone, so it has no liquid-vapour
                 loop to select a branch from.
        :rtype: NDArray[num]
        :raises ValueError: If no bracketing interval can be found.
        """
        def f(V: float) -> float:
            return float(self.P(T, V)) - P

        lo, hi = 1.0e-3 * self.V0, self.V0
        f_lo, f_hi = f(lo), f(hi)
        expansions = 0
        while f_lo * f_hi > 0.0 and expansions < 60:
            lo *= 0.5
            hi *= 2.0
            f_lo, f_hi = f(lo), f(hi)
            expansions += 1
        if f_lo * f_hi > 0.0:
            raise ValueError(
                f"Could not bracket a volume root for P={P}, T={T}")

        root = brentq(f, lo, hi, xtol=1.0e-16, rtol=1.0e-13, maxiter=200)
        return np.array([root])

    def Z(self, T: num, V: num) -> ArrayLike:
        """Compute compressibility factor Z = PV/(RT).

        :param T: Temperature in K.
        :type T: num
        :param V: Molar volume in m³/mol.
        :type V: num
        :return: Compressibility factor (dimensionless).
        :rtype: ArrayLike
        """
        P = self.P(T, V)
        return P * V / (R * T)

    def PdVint(self, T: num, V0: num, Vf: num) -> num:
        """Compute integral ∫P dV from V0 to Vf at constant temperature.

        Derives analytical result by substituting x = V₀/V and integrating
        term-by-term. Temperature is unused (see class docstring).

        :param T: Temperature in K (unused).
        :type T: num
        :param V0: Initial molar volume in m³/mol.
        :type V0: num
        :param Vf: Final molar volume in m³/mol.
        :type Vf: num
        :return: Integral value in J/mol.
        :rtype: num
        :raises ValueError: If V0 ≤ 0 or Vf ≤ 0.
        """
        if V0 <= 0 or Vf <= 0:
            raise ValueError(
                f"Molar volumes must be positive; got V0={V0}, Vf={Vf}")

        a = 0.75 * (self.K0p - 4.0)

        def antiderivative(V: num) -> num:
            x = self.V0 / V
            return -1.5 * self.K0 * self.V0 * (
                0.5 * a * x**2
                + 0.75 * (1.0 - 2.0 * a) * x**(4.0 / 3.0)
                - 1.5 * (1.0 - a) * x**(2.0 / 3.0)
            )

        return antiderivative(Vf) - antiderivative(V0)

    def VdPint(self, T: num, P0: num, Pf: num) -> num:
        """Compute integral ∫V dP from P0 to Pf at constant temperature.

        Uses integration by parts to maintain thermodynamic consistency with
        PdVint: ∫V dP = [PV]_P0^Pf - ∫P dV.

        :param T: Temperature in K.
        :type T: num
        :param P0: Initial pressure in Pa.
        :type P0: num
        :param Pf: Final pressure in Pa.
        :type Pf: num
        :return: Integral value in J/mol.
        :rtype: num
        """
        V0 = self.V(P0, T)
        Vf = self.V(Pf, T)
        return (Pf * Vf - P0 * V0) - self.PdVint(T, V0, Vf)

    def dVdPint_dT(self, T: num, P0: num, Pf: num) -> num:
        """Compute the temperature derivative of :meth:`VdPint`, which is zero.

        The model is isothermal (see class docstring): V does not depend on T,
        so neither does its pressure integral. Overriding the numerical default
        makes that exact and skips the dozen or more volume solves the default
        would spend confirming it.

        :param T: Temperature in K.
        :type T: num
        :param P0: Lower pressure limit of the integral in Pa.
        :type P0: num
        :param Pf: Upper pressure limit of the integral in Pa.
        :type Pf: num
        :return: 0.0 J/(mol·K).
        :rtype: num
        :raises ValueError: If T is not positive.
        """
        if T <= 0:
            raise ValueError(f"Temperature must be positive; got T={T}")
        return 0.0


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")