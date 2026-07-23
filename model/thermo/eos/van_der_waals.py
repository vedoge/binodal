from __future__ import annotations

import sys
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.constants import R

from model.thermo.eos.eos import eos

from config import _IMAG_TOL

type num = np.number[Any]


class VanDerWaals(eos):
    """
    Van der Waals equation of state:

        (P + a/V^2)(V - b) = RT

    Parameters
    ----------
    a: num
        Attraction parameter, in Pa*m^6/mol^2.
    b: num
        Excluded molar volume, in m^3/mol.

    Raises
    ------
    ValueError
        If a < 0 or b <= 0.
    """

    a: num
    b: num

    def __init__(self, a: num, b: num):
        if a < 0 or b <= 0:
            raise ValueError(
                f"Invalid van der Waals parameters: a={a}, b={b}")
        self.a = a
        self.b = b

    def P(self, T: num, V: num) -> ArrayLike:
        """
        Returns the pressure at the given temperature and molar volume.

        Raises
        ------
        ValueError
            If V <= b, which is physically inaccessible (excluded volume).
        """
        V = np.asarray(V, dtype=float)
        if np.any(V <= self.b):
            raise ValueError(
                f"Molar volume must exceed excluded volume b={self.b}; got V={V}")
        return R * T / (V - self.b) - self.a / V**2

    def V(self, P: num, T: num) -> ArrayLike:
        """
        Returns the molar volume at the given pressure and temperature by solving
        the cubic form of the van der Waals equation:

            V^3 - (b + RT/P) V^2 + (a/P) V - ab/P = 0

        Below the critical temperature this cubic can have up to three real roots
        (liquid, unstable, and vapor branches). This implementation always returns
        the largest real root greater than b, i.e. the vapor/supercritical branch.

        Raises
        ------
        ValueError
            If P <= 0, or if no physically valid (real, > b) root exists.
        """
        if P <= 0:
            raise ValueError(f"Pressure must be positive; got P={P}")
        coeffs = [1.0, -(self.b + R * T / P), self.a / P, -self.a * self.b / P]
        roots = np.roots(coeffs)
        valid = roots[(np.abs(roots.imag) < _IMAG_TOL) & (
            roots.real > self.b)].real
        if valid.size == 0:
            raise ValueError(
                f"No physically valid volume root found at P={P}, T={T}")
        return np.max(valid)

    def Z(self, T: num, V: num) -> ArrayLike:
        """Returns the compressibility factor Z = PV/(RT) at the given (T, V)."""
        P = self.P(T, V)
        return P * V / (R * T)

    def PdVint(self, T: num, V0: num, Vf: num) -> num:
        """
        Returns the analytical integral of P dV from V0 to Vf at constant T:

            integral(P dV) = RT * ln((Vf - b)/(V0 - b)) + a*(1/Vf - 1/V0)

        Raises
        ------
        ValueError
            If V0 <= b or Vf <= b.
        """
        if V0 <= self.b or Vf <= self.b:
            raise ValueError(
                f"Molar volumes must exceed excluded volume b={self.b}; got V0={V0}, Vf={Vf}")
        return R * T * np.log((Vf - self.b) / (V0 - self.b)) + self.a * (1.0 / Vf - 1.0 / V0)

    def VdPint(self, T: num, P0: num, Pf: num) -> num:
        """
        Returns the integral of V dP from P0 to Pf at constant T, obtained via
        integration by parts against PdVint so this stays thermodynamically
        consistent with it rather than duplicating the identity independently:

            integral(V dP) = [P V] from P0 to Pf - integral(P dV) from V0 to Vf
        """
        V0 = self.V(P0, T)
        Vf = self.V(Pf, T)
        return (Pf * Vf - P0 * V0) - self.PdVint(T, V0, Vf)


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
