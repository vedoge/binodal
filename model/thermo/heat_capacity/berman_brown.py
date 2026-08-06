from __future__ import annotations

import sys
from typing import Any

import numpy as np

from model.thermo.heat_capacity.heat_capacity import Cp

type num = np.number[Any]


class BermanBrown(Cp):
    """Berman & Brown (1985) heat-capacity power series.

    Implements: Cp(T) = k₀ + k₁·T⁻⁰·⁵ + k₂·T⁻² + k₃·T⁻³
    Same functional form as HaasFischer but kept separate to track source
    (Haas & Fisher 1976 vs. Berman & Brown 1985 regression).

    :param k0: Constant term coefficient in J/(mol·K).
    :type k0: num
    :param k1: T⁻⁰·⁵ term coefficient in J·K⁰·⁵/mol.
    :type k1: num
    :param k2: T⁻² term coefficient in J·K/mol.
    :type k2: num
    :param k3: T⁻³ term coefficient in J·K²/mol.
    :type k3: num
    """

    k0: num
    k1: num
    k2: num
    k3: num

    def __init__(self, k0: num, k1: num, k2: num, k3: num):
        """Initialize Berman-Brown heat capacity model with coefficients.

        :param k0: Constant term coefficient in J/(mol·K).
        :type k0: num
        :param k1: T⁻⁰·⁵ term coefficient in J·K⁰·⁵/mol.
        :type k1: num
        :param k2: T⁻² term coefficient in J·K/mol.
        :type k2: num
        :param k3: T⁻³ term coefficient in J·K²/mol.
        :type k3: num
        """
        self.k0 = k0
        self.k1 = k1
        self.k2 = k2
        self.k3 = k3

    def cp(self, T: num) -> num:
        """Compute heat capacity at constant pressure at temperature T.

        :param T: Temperature in K.
        :type T: num
        :return: Heat capacity in J/(mol·K).
        :rtype: num
        :raises ValueError: If T ≤ 0.
        """
        if np.any(T <= 0):
            raise ValueError(f"Temperature must be positive; got T={T}")
        return self.k0 + self.k1 * T**-0.5 + self.k2 * T**-2 + self.k3 * T**-3

    def cp_int(self, T0: num, Tf: num) -> num:
        """Compute integral of Cp(T) from T0 to Tf.

        Uses analytical antiderivative:
        k₀·T + 2·k₁·√T - k₂/T - k₃/(2·T²)

        :param T0: Initial temperature in K.
        :type T0: num
        :param Tf: Final temperature in K.
        :type Tf: num
        :return: Enthalpy change in J/mol.
        :rtype: num
        :raises ValueError: If T0 ≤ 0 or Tf ≤ 0.
        """
        if np.any(T0 <= 0) or np.any(Tf <= 0):
            raise ValueError(
                f"Temperatures must be positive; got T0={T0}, Tf={Tf}")

        def antideriv(T: num) -> num:
            return self.k0 * T + 2.0 * self.k1 * np.sqrt(T) - self.k2 / T - self.k3 / (2.0 * T**2)

        return antideriv(Tf) - antideriv(T0)

    def ent_int(self, T0: num, Tf: num) -> num:
        """Compute integral of Cp(T)/T from T0 to Tf.

        Uses analytical antiderivative:
        k₀·ln(T) - 2·k₁/√T - k₂/(2·T²) - k₃/(3·T³)

        :param T0: Initial temperature in K.
        :type T0: num
        :param Tf: Final temperature in K.
        :type Tf: num
        :return: Entropy change in J/(mol·K).
        :rtype: num
        :raises ValueError: If T0 ≤ 0 or Tf ≤ 0.
        """
        if np.any(T0 <= 0) or np.any(Tf <= 0):
            raise ValueError(
                f"Temperatures must be positive; got T0={T0}, Tf={Tf}")

        def antideriv(T: num) -> num:
            return self.k0 * np.log(T) - 2.0 * self.k1 / np.sqrt(T) - self.k2 / (2.0 * T**2) - self.k3 / (3.0 * T**3)

        return antideriv(Tf) - antideriv(T0)


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
