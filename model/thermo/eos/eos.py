import numpy as np
import sys
from abc import ABC, abstractmethod
# abstract class that can be inherited by multiple equations of state (Ideal, VdW, Redlich-Kwong, Vinet, Birch-Murnaghan)


class eos(ABC):
    @abstractmethod
    def V(self, P, T) -> np.typing.ArrayLike:
        ...

    @abstractmethod
    def P(self, T, V) -> np.typing.ArrayLike:
        ...

    @abstractmethod
    def Z(self, T, V) -> np.typing.ArrayLike:
        ...

    @abstractmethod
    def PdVint(self, T, V0, Vf):
        ...

    @abstractmethod
    def VdPint(self, T, P0, Pf):
        ...


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
