from __future__ import annotations

import sys
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.constants import R

from model.thermo.eos.cubic import (real_cubic_roots_scalar, roots_above,
                                    roots_array)
from model.thermo.eos.eos import eos

from config import _IMAG_TOL

type num = np.number[Any]


class VanDerWaals(eos):
    """Van der Waals equation of state.

    Implements the equation: (P + a/V²)(V - b) = RT

    :param a: Attraction parameter in Pa·m⁶/mol².
    :type a: num
    :param b: Excluded molar volume in m³/mol.
    :type b: num
    :raises ValueError: If a < 0 or b ≤ 0.
    """

    a: num
    b: num

    def __init__(self, a: num, b: num):
        """Initialize Van der Waals EOS with parameters a and b.

        :param a: Attraction parameter in Pa·m⁶/mol².
        :type a: num
        :param b: Excluded molar volume in m³/mol.
        :type b: num
        :raises ValueError: If a < 0 or b ≤ 0.
        """
        if a < 0 or b <= 0:
            raise ValueError(
                f"Invalid van der Waals parameters: a={a}, b={b}")
        self.a = a
        self.b = b

    @classmethod
    def from_critical_point(cls, Tc: num, Pc: num) -> VanDerWaals:
        """Build the van der Waals fluid with a given critical point.

        Inverts :meth:`critical_point`: ``a = 27 R^2 Tc^2 / (64 Pc)`` and
        ``b = R Tc / (8 Pc)``.

        :param Tc: Critical temperature in K.
        :type Tc: num
        :param Pc: Critical pressure in Pa.
        :type Pc: num
        :return: The equation of state.
        :rtype: VanDerWaals
        :raises ValueError: If Tc or Pc is not positive.
        """
        if Tc <= 0 or Pc <= 0:
            raise ValueError(
                f"A critical point needs positive Tc and Pc; got Tc={Tc}, Pc={Pc}")
        return cls(27.0 * R**2 * Tc**2 / (64.0 * Pc), R * Tc / (8.0 * Pc))

    def critical_point(self) -> tuple[num, num, num]:
        """Return the critical point of this fluid.

        Where ``dP/dV`` and ``d2P/dV2`` both vanish on an isotherm:
        ``Tc = 8a / (27 R b)``, ``Pc = a / (27 b^2)``, ``Vc = 3b``.

        :return: ``(Tc, Pc, Vc)`` in K, Pa and m³/mol. ``Tc`` and ``Pc`` are
            zero for a fluid with no attraction (``a = 0``), which has no
            liquid-vapour transition at all.
        :rtype: tuple[num, num, num]
        """
        return 8.0 * self.a / (27.0 * R * self.b), self.a / (27.0 * self.b**2), 3.0 * self.b

    def P(self, T: num, V: num) -> ArrayLike:
        """Compute pressure from temperature and molar volume.

        :param T: Temperature in K.
        :type T: num
        :param V: Molar volume in m³/mol.
        :type V: num
        :return: Pressure in Pa.
        :rtype: ArrayLike
        :raises ValueError: If V ≤ b (physically inaccessible excluded volume).
        """
        V = np.asarray(V, dtype=float)
        if np.any(V <= self.b):
            raise ValueError(
                f"Molar volume must exceed excluded volume b={self.b}; got V={V}")
        return R * T / (V - self.b) - self.a / V**2

    def _volume_roots_scalar(self, P: num, T: num) -> tuple[int, float, float, float]:
        """Find every physically real molar volume at (P, T), as scalars.

        Solves the cubic form of the van der Waals equation in closed form
        (:func:`~model.thermo.eos.cubic.real_cubic_roots_scalar`), rather than
        falling back on the base class's generic scan: below the critical
        temperature this cubic has three real roots (liquid, unstable and
        vapor branches), and one above it. Overriding the scalar form rather
        than :meth:`~model.thermo.eos.eos.eos.volume_roots` keeps the whole
        route from coefficients to the one volume
        :meth:`~model.thermo.eos.eos.eos.V` returns free of array allocation;
        :meth:`volume_roots` is then derived from this.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: ``(n, V_lo, V_mid, V_hi)`` over the roots exceeding the
            excluded volume b; see
            :meth:`~model.thermo.eos.eos.eos._volume_roots_scalar`.
        :rtype: tuple[int, float, float, float]
        :raises ValueError: If P ≤ 0 or if no physically valid root exists.
        """
        if P <= 0:
            raise ValueError(f"Pressure must be positive; got P={P}")
        n, r0, r1, r2 = real_cubic_roots_scalar(
            -(self.b + R * T / P), self.a / P, -self.a * self.b / P, _IMAG_TOL)
        found = roots_above(n, r0, r1, r2, self.b)
        if found[0] == 0:
            raise ValueError(
                f"No physically valid volume root found at P={P}, T={T}")
        return found

    def volume_roots(self, P: num, T: num) -> NDArray[num]:
        """Find every physically real molar volume at (P, T).

        The array shape of :meth:`_volume_roots_scalar`, which does the work.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Every real molar volume greater than the excluded volume
                 b, ascending, in m³/mol.
        :rtype: NDArray[num]
        :raises ValueError: If P ≤ 0 or if no physically valid root exists.
        """
        return roots_array(*self._volume_roots_scalar(P, T))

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

        Returns the analytical result:
        RT·ln((Vf - b)/(V0 - b)) + a·(1/Vf - 1/V0)

        :param T: Temperature in K.
        :type T: num
        :param V0: Initial molar volume in m³/mol.
        :type V0: num
        :param Vf: Final molar volume in m³/mol.
        :type Vf: num
        :return: Integral value in J/mol.
        :rtype: num
        :raises ValueError: If V0 ≤ b or Vf ≤ b.
        """
        if V0 <= self.b or Vf <= self.b:
            raise ValueError(
                f"Molar volumes must exceed excluded volume b={self.b}; got V0={V0}, Vf={Vf}")
        return R * T * np.log((Vf - self.b) / (V0 - self.b)) + self.a * (1.0 / Vf - 1.0 / V0)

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


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
