from __future__ import annotations

import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray

from model.thermo.eos import eos
from model.thermo.heat_capacity import Cp

type num = np.number[Any]


class endmember:
    H0: np.number[Any]
    P0: np.number[Any]
    T0: np.number[Any]
    S0: np.number[Any]
    Cp_model: Cp
    equation_of_state: eos  # move all EOS dependence to phase

    def __init__(self, eos_model: eos, Cp_model: Cp, reference_state: NDArray[num]):
        assert reference_state.size == 4
        # object of type eos; implementations to be defined (Birch-Murnaghan, Vinet, VdW, etc)
        self.equation_of_state = eos_model
        # Berman / Debye / Einstein model (class Cp is a prototype class)
        self.Cp = Cp_model
        self.P0 = reference_state[0]
        self.T0 = reference_state[1]
        self.H0 = reference_state[2]
        self.S0 = reference_state[3]

    def mu(self, P: num, T: num) -> num:
        return self.H0 + self.Cp.cp_int(self.T0, T) - T * (self.S0 + self.Cp.ent_int(self.T0, T)) + self.equation_of_state.VdPint(T, self.P0, P)


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
# to fully define a component, you need:
# its entropy and enthalpy at a reference (P, T) state
# its heat capacity at constant pressure
# and its equation of state
# hence, you can find its \mu^\circ potential at the point you need.
# the next step is to use the expression you derived earlier to create the function G(X1, X2, ..., Xn) for all the phases
# draw common tangent hyperplanes
# then graph them
# return self.H0 + self.Cp.cp_int(self.T0, T) - T * (self.S0 + self.Cp.ent_int(self.T0, T)) + self.equation_of_state.VdPint(T, self.P0, P)
