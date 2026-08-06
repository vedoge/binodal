from __future__ import annotations

import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray

from model.thermo.eos import eos
from model.thermo.heat_capacity import Cp

type num = np.number[Any]


class endmember:
    """Single chemical component with thermodynamic properties.

    Combines an equation of state, heat capacity model, and reference-state
    thermodynamic data to compute standard-state chemical potential at arbitrary
    (P, T) conditions. Implements result memoization for efficiency.

    :ivar H0: Reference-state enthalpy in J/mol.
    :ivar P0: Reference pressure in Pa.
    :ivar T0: Reference temperature in K.
    :ivar S0: Reference-state entropy in J/(mol·K).
    :ivar Cp_model: Heat capacity model.
    :ivar equation_of_state: Equation of state.
    """

    H0: np.number[Any]
    P0: np.number[Any]
    T0: np.number[Any]
    S0: np.number[Any]
    Cp_model: Cp
    equation_of_state: eos

    P_rtol: float = 1.0e-12
    P_atol: float = 1.0e-6
    T_rtol: float = 1.0e-12
    T_atol: float = 1.0e-9

    _mu_cache: tuple[num, num, num] | None

    def __init__(self, eos_model: eos, Cp_model: Cp, reference_state: NDArray[num]):
        """Initialize an endmember component.

        :param eos_model: Equation of state implementation.
        :type eos_model: eos
        :param Cp_model: Heat capacity model implementation.
        :type Cp_model: Cp
        :param reference_state: Array [P0, T0, H0, S0] with reference-state data.
        :type reference_state: NDArray[num]
        """
        assert reference_state.size == 4
        self.equation_of_state = eos_model
        self.Cp_model = Cp_model
        self.P0 = reference_state[0]
        self.T0 = reference_state[1]
        self.H0 = reference_state[2]
        self.S0 = reference_state[3]
        self._mu_cache = None

    def mu(self, P: num, T: num) -> num:
        """Compute standard-state chemical potential.

        Assembles μ° = H₀ + ∫ᵀ₀ᵀ Cp dT - T(S₀ + ∫ᵀ₀ᵀ Cp/T dT) + ∫ᴾ⁰ᴾ V dP
        from reference state, heat capacity, and equation of state.

        Results are memoized with relative tolerance P_rtol and T_rtol (defaults:
        1e-12) and absolute tolerances P_atol=1e-6 Pa and T_atol=1e-9 K.

        :param P: Pressure in Pa (must be scalar for caching).
        :type P: num
        :param T: Temperature in K (must be scalar for caching).
        :type T: num
        :return: Standard-state chemical potential in J/mol.
        :rtype: num
        """
        # Array arguments are passed straight through: a single stored value
        # cannot represent them, and comparing them would yield an array of
        # flags rather than a single decision.
        cacheable = np.ndim(P) == 0 and np.ndim(T) == 0

        if cacheable and self._mu_cache is not None:
            P_old, T_old, mu_old = self._mu_cache
            if (np.isclose(P, P_old, rtol=self.P_rtol, atol=self.P_atol)
                    and np.isclose(T, T_old, rtol=self.T_rtol, atol=self.T_atol)):
                return mu_old

        mu = (self.H0 + self.Cp_model.cp_int(self.T0, T)
              - T * (self.S0 + self.Cp_model.ent_int(self.T0, T))
              + self.equation_of_state.VdPint(T, self.P0, P))

        if cacheable:
            self._mu_cache = (P, T, mu)
        return mu

    def __eq__(self, other: object) -> bool:
        """Compare two endmembers for equality.

        Two endmembers are equal if their EOS, Cp model, and reference state
        agree. EOS and Cp implementations use object identity, so separate
        numerically-identical models compare unequal.

        :param other: Object to compare against.
        :type other: object
        :return: True if both endmembers describe same standard state. Returns
                 NotImplemented for non-endmembers.
        :rtype: bool
        """
        if not isinstance(other, endmember):
            return NotImplemented
        eos_equal = self.equation_of_state == other.equation_of_state
        heat_equal = self.Cp_model == other.Cp_model
        ref_pt_equal = (np.isclose(self.P0, other.P0)
                        and (np.isclose(self.T0, other.T0))
                        and (np.isclose(self.H0, other.H0))
                        and (np.isclose(self.S0, other.S0)))
        return bool(eos_equal and heat_equal and ref_pt_equal)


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
