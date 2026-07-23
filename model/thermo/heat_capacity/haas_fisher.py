from __future__ import annotations

import sys
from typing import Any

import numpy as np

from model.thermo.heat_capacity.heat_capacity import Cp

type num = np.number[Any]


class HaasFisher(Cp):
    """
    Haas & Fisher (1976) heat-capacity power series, as adopted by Berman & Brown
    (1985) for mineral thermodynamic databases:

        Cp(T) = k0 + k1*T^-0.5 + k2*T^-2 + k3*T^-3

    Parameters
    ----------
    k0, k1, k2, k3: num
        Power-series coefficients in SI units with T in K.

    Raises
    ------
    No exceptions
    """

    k0: num
    k1: num
    k2: num
    k3: num

    def __init__(self, k0: num, k1: num, k2: num, k3: num):
        self.k0 = k0
        self.k1 = k1
        self.k2 = k2
        self.k3 = k3

    def cp(self, T: num) -> num:
        """
        Calculates the heat capacity at temperature T from the power series.

        Raises
        ------
        ValueError
            If T <= 0.
        """
        if np.any(T <= 0):
            raise ValueError(f"Temperature must be positive; got T={T}")
        return self.k0 + self.k1 * T**-0.5 + self.k2 * T**-2 + self.k3 * T**-3

    def cp_int(self, T0: num, Tf: num) -> num:
        """
        Calculates the integral of Cp(T) from T0 to Tf using the analytical
        antiderivative:

            integral(Cp dT) = k0*T + 2*k1*sqrt(T) - k2/T - k3/(2*T^2)

        Raises
        ------
        ValueError
            If T0 <= 0 or Tf <= 0.
        """
        if np.any(T0 <= 0) or np.any(Tf <= 0):
            raise ValueError(
                f"Temperatures must be positive; got T0={T0}, Tf={Tf}")

        def antideriv(T: num) -> num:
            return self.k0 * T + 2.0 * self.k1 * np.sqrt(T) - self.k2 / T - self.k3 / (2.0 * T**2)

        return antideriv(Tf) - antideriv(T0)

    def ent_int(self, T0: num, Tf: num) -> num:
        """
        Calculates the integral of Cp(T)/T from T0 to Tf using the analytical
        antiderivative:

            integral(Cp/T dT) = k0*ln(T) - 2*k1/sqrt(T) - k2/(2*T^2) - k3/(3*T^3)

        Raises
        ------
        ValueError
            If T0 <= 0 or Tf <= 0.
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
