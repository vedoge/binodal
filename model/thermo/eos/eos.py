import numpy as np
import sys
from abc import ABC, abstractmethod


class eos(ABC):
    """Abstract base class for equations of state.

    Defines the interface that all EOS implementations must provide.
    """

    @abstractmethod
    def V(self, P, T) -> np.typing.ArrayLike:
        """Compute molar volume from pressure and temperature.

        :param P: Pressure in Pa.
        :type P: float or np.ndarray
        :param T: Temperature in K.
        :type T: float or np.ndarray
        :return: Molar volume in m³/mol.
        :rtype: np.typing.ArrayLike
        """
        ...

    @abstractmethod
    def P(self, T, V) -> np.typing.ArrayLike:
        """Compute pressure from temperature and molar volume.

        :param T: Temperature in K.
        :type T: float or np.ndarray
        :param V: Molar volume in m³/mol.
        :type V: float or np.ndarray
        :return: Pressure in Pa.
        :rtype: np.typing.ArrayLike
        """
        ...

    @abstractmethod
    def Z(self, T, V) -> np.typing.ArrayLike:
        """Compute compressibility factor from temperature and molar volume.

        :param T: Temperature in K.
        :type T: float or np.ndarray
        :param V: Molar volume in m³/mol.
        :type V: float or np.ndarray
        :return: Compressibility factor (dimensionless).
        :rtype: np.typing.ArrayLike
        """
        ...

    @abstractmethod
    def PdVint(self, T, V0, Vf):
        """Compute the integral ∫P dV from V0 to Vf at constant temperature.

        :param T: Temperature in K.
        :type T: float or np.ndarray
        :param V0: Initial molar volume in m³/mol.
        :type V0: float or np.ndarray
        :param Vf: Final molar volume in m³/mol.
        :type Vf: float or np.ndarray
        :return: Integral value in J/mol.
        :rtype: np.typing.ArrayLike
        """
        ...

    @abstractmethod
    def VdPint(self, T, P0, Pf):
        """Compute the integral ∫V dP from P0 to Pf at constant temperature.

        :param T: Temperature in K.
        :type T: float or np.ndarray
        :param P0: Initial pressure in Pa.
        :type P0: float or np.ndarray
        :param Pf: Final pressure in Pa.
        :type Pf: float or np.ndarray
        :return: Integral value in J/mol.
        :rtype: np.typing.ArrayLike
        """
        ...


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
