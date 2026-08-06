import numpy as np
from typing import Any, Literal
import sys
from abc import ABC, abstractmethod


class Cp(ABC):
    """Abstract base class for heat capacity models.

    Defines the interface that all heat capacity implementations must provide.
    """

    @abstractmethod
    def cp(self, T: np.number[Any]) -> np.number[Any]:
        """Compute heat capacity at constant pressure.

        :param T: Temperature in K.
        :type T: np.number[Any]
        :return: Intensive heat capacity at constant pressure in J/(mol·K).
        :rtype: np.number[Any]
        """
        ...

    @abstractmethod
    def cp_int(self, T0: np.number[Any], Tf: np.number[Any]) -> np.number[Any]:
        """Compute integral of Cp(T) from T0 to Tf.

        Returns the enthalpy change at constant pressure.

        :param T0: Initial temperature in K.
        :type T0: np.number[Any]
        :param Tf: Final temperature in K.
        :type Tf: np.number[Any]
        :return: Intensive enthalpy change at constant pressure in J/mol.
        :rtype: np.number[Any]
        """
        ...

    @abstractmethod
    def ent_int(self, T0: np.number[Any], Tf: np.number[Any]) -> np.number[Any]:
        """Compute integral of Cp(T)/T from T0 to Tf.

        Returns the entropy change at constant pressure.

        :param T0: Initial temperature in K.
        :type T0: np.number[Any]
        :param Tf: Final temperature in K.
        :type Tf: np.number[Any]
        :return: Intensive entropy change at constant pressure in J/(mol·K).
        :rtype: np.number[Any]
        """
        ...


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
