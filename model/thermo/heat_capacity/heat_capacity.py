import numpy as np
from typing import Any, Literal
import sys
from abc import ABC, abstractmethod


class Cp(ABC):
    @abstractmethod
    def cp(self, T: np.number[Any]) -> np.number[Any]:
        """
        Calculates the heat capacity of a material at temperature T. 

        Parameters
        ----------
        T: np.number[Any]
            Temperature

        Returns
        -------
        Cp: np.number[Any]
            (Intensive) heat capacity at constant pressure

        Raises
        ------
        No exceptions
        """
        ...

    @abstractmethod
    def cp_int(self, T0: np.number[Any], Tf: np.number[Any]) -> np.number[Any]:
        """
        Calculates the integral of Cp(T) from T0 to Tf
        Parameters
        ----------
        T0: np.number[Any]
            Initial temperature
        Tf: np.number[Any]
            Final temperature
        Returns
        -------
        ∆H: np.number[Any]
            The (intensive) enthalpy change at constant pressure
        Raises
        ------
        No exceptions
        """
        ...

    @abstractmethod
    def ent_int(self, T0: np.number[Any], Tf: np.number[Any]) -> np.number[Any]:
        """
        Calculates the integral of Cp(T)/T from T0 to Tf
        Parameters
        ----------
        T0: np.number[Any]
            Initial temperature
        Tf: np.number[Any]
            Final temperature
        Returns
        -------
        ∆S: np.number[Any]
            The (intensive) entropy change at constant pressure
        Raises
        ------
        No exceptions
        """
        ...


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
