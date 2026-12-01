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


class RedlichKwong(eos):
    """Redlich-Kwong equation of state.

    Implements: P = RT/(V - b) - a/(√T·V·(V + b))

    :param a: Attraction parameter in Pa·m⁶·K⁰·⁵/mol².
    :type a: num
    :param b: Excluded molar volume in m³/mol.
    :type b: num
    :raises ValueError: If a < 0 or b ≤ 0.
    """

    a: num
    b: num

    def __init__(self, a: num, b: num):
        """Initialize Redlich-Kwong EOS with parameters a and b.

        :param a: Attraction parameter in Pa·m⁶·K⁰·⁵/mol².
        :type a: num
        :param b: Excluded molar volume in m³/mol.
        :type b: num
        :raises ValueError: If a < 0 or b ≤ 0.
        """
        if a < 0 or b <= 0:
            raise ValueError(
                f"Invalid Redlich-Kwong parameters: a={a}, b={b}")
        self.a = a
        self.b = b

    def P(self, T: num, V: num) -> ArrayLike:
        """Compute pressure from temperature and molar volume.

        :param T: Temperature in K.
        :type T: num
        :param V: Molar volume in m³/mol.
        :type V: num
        :return: Pressure in Pa.
        :rtype: ArrayLike
        :raises ValueError: If T ≤ 0 or V ≤ b (excluded volume).
        """
        if T <= 0:
            raise ValueError(f"Temperature must be positive; got T={T}")
        V = np.asarray(V, dtype=float)
        if np.any(V <= self.b):
            raise ValueError(
                f"Molar volume must exceed excluded volume b={self.b}; got V={V}")
        return R * T / (V - self.b) - self.a / (np.sqrt(T) * V * (V + self.b))

    def _volume_roots_scalar(self, P: num, T: num) -> tuple[int, float, float, float]:
        """Find every physically real molar volume at (P, T), as scalars.

        Solves the cubic form by clearing denominators, in closed form
        (:func:`~model.thermo.eos.cubic.real_cubic_roots_scalar`), rather than
        falling back on the base class's generic scan. Below the critical
        temperature this cubic has three real roots (liquid, unstable and
        vapor branches), and one above it. Overriding the scalar form rather
        than :meth:`~model.thermo.eos.eos.eos.volume_roots` keeps the route to
        the one volume :meth:`~model.thermo.eos.eos.eos.V` returns free of
        array allocation; :meth:`volume_roots` is then derived from this.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: ``(n, V_lo, V_mid, V_hi)`` over the roots exceeding the
            excluded volume b; see
            :meth:`~model.thermo.eos.eos.eos._volume_roots_scalar`.
        :rtype: tuple[int, float, float, float]
        :raises ValueError: If P ≤ 0, T ≤ 0, or no physically valid root exists.
        """
        if P <= 0:
            raise ValueError(f"Pressure must be positive; got P={P}")
        if T <= 0:
            raise ValueError(f"Temperature must be positive; got T={T}")
        sqrtT = np.sqrt(T)
        n, r0, r1, r2 = real_cubic_roots_scalar(
            -R * T / P,
            self.a / (sqrtT * P) - R * T * self.b / P - self.b**2,
            -self.a * self.b / (sqrtT * P), _IMAG_TOL)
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
        :raises ValueError: If P ≤ 0, T ≤ 0, or no physically valid root exists.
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

        Returns: RT·ln((Vf - b)/(V0 - b)) - (a/(b·√T))·ln[Vf/(Vf + b) / V0/(V0 + b)]
        Uses partial-fraction decomposition: 1/(V(V + b)) = (1/b)[1/V - 1/(V + b)]

        :param T: Temperature in K.
        :type T: num
        :param V0: Initial molar volume in m³/mol.
        :type V0: num
        :param Vf: Final molar volume in m³/mol.
        :type Vf: num
        :return: Integral value in J/mol.
        :rtype: num
        :raises ValueError: If T ≤ 0 or V0 ≤ b or Vf ≤ b.
        """
        if T <= 0:
            raise ValueError(f"Temperature must be positive; got T={T}")
        if V0 <= self.b or Vf <= self.b:
            raise ValueError(
                f"Molar volumes must exceed excluded volume b={self.b}; got V0={V0}, Vf={Vf}")
        sqrtT = np.sqrt(T)

        def antiderivative(V: num) -> num:
            return R * T * np.log(V - self.b) - (self.a / (self.b * sqrtT)) * np.log(V / (V + self.b))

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
