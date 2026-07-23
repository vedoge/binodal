from config import TOLERANCE
import numpy as np
from typing import Any
from model.thermo import phase

type num = np.number[Any]
"""
Contains all of the information needed to draw a common tangent between phases """


class common_tangent:
    phases: list[phase.binary_phase]
    x1: num  # Coexistence composition of phase 1
    x2: num  # Coexistence composition of phase 2
    P: num
    T: num
    stable: bool

    def __init__(self, P: num, T: num):

        self.P = P
        self.T = T
        self.solve_equilibrium()
        self.validate()
        if not self.is_common_tangent():
            return None

    def slope(self):
        """Returns the slope of the common tangent line"""
        return (self.ph1.G(self.x1, self.P, self.T) - self.ph2.G(self.x2, self.P, self.T))/(self.x1-self.x2)

    def mu_2(self):
        """ Returns the chemical potential of component 2 in the mixture"""
        ...

    def E(self):
        # error function^2 = (chemical potential of component 1 difference)^2 + (Difference in gradients)^2
        ...

    def is_common_tangent(self) -> bool:
        return self.E() <= TOLERANCE  # check?

    def solve_equilibrium(self):
        """Successively applies and solves parabolic common tangent approximations to eventually converge on a correct answer"""
        ...

    def validate(self):
        ...  # for flips
