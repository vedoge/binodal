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


class Virial(eos):
    """Virial equation of state truncated at third virial coefficient.

    Implements: Z = PV/(RT) = 1 + B/V + C/V² or equivalently
    P = RT/V + RTB/V² + RTC/V³

    The virial expansion is valid at low density (large V), so Z should remain
    close to 1. B and C are taken as constants; temperature dependence can be
    added by constructing new instances with B(T), C(T).

    :param B: Second virial coefficient in m³/mol.
    :type B: num
    :param C: Third virial coefficient in m⁶/mol² (default: 0 for second-order).
    :type C: num
    """

    B: num
    C: num

    def __init__(self, B: num, C: num = 0.0):
        """Initialize Virial EOS with virial coefficients.

        :param B: Second virial coefficient in m³/mol.
        :type B: num
        :param C: Third virial coefficient in m⁶/mol² (default: 0).
        :type C: num
        """
        self.B = B
        self.C = C

    def P(self, T: num, V: num) -> ArrayLike:
        """Compute pressure from temperature and molar volume.

        :param T: Temperature in K.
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
        return R * T / V * (1.0 + self.B / V + self.C / V**2)

    def _volume_roots_scalar(self, P: num, T: num) -> tuple[int, float, float, float]:
        """Find every physically real molar volume at (P, T), as scalars.

        Solves the cubic form by clearing V³, in closed form
        (:func:`~model.thermo.eos.cubic.real_cubic_roots_scalar`), rather than
        falling back on the base class's generic scan. Overriding the scalar
        form rather than :meth:`~model.thermo.eos.eos.eos.volume_roots` keeps
        the route to the one volume :meth:`~model.thermo.eos.eos.eos.V`
        returns free of array allocation; :meth:`volume_roots` is then derived
        from this. Use only where Z remains close to 1.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: ``(n, V_lo, V_mid, V_hi)`` over the positive roots; see
            :meth:`~model.thermo.eos.eos.eos._volume_roots_scalar`.
        :rtype: tuple[int, float, float, float]
        :raises ValueError: If P ≤ 0 or no physically valid root exists.
        """
        if P <= 0:
            raise ValueError(f"Pressure must be positive; got P={P}")
        RT = R * T
        n, r0, r1, r2 = real_cubic_roots_scalar(
            -RT / P, -RT * self.B / P, -RT * self.C / P, _IMAG_TOL)
        found = roots_above(n, r0, r1, r2, 0.0)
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
        :return: Every real, positive molar volume, ascending, in m³/mol.
        :rtype: NDArray[num]
        :raises ValueError: If P ≤ 0 or no physically valid root exists.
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

        Returns: RT·ln(Vf/V0) - RTB·(1/Vf - 1/V0) - (RTC/2)·(1/Vf² - 1/V0²)

        :param T: Temperature in K.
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
        RT = R * T

        def antiderivative(V: num) -> num:
            return RT * (np.log(V) - self.B / V - self.C / (2.0 * V**2))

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


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
