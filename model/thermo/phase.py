from __future__ import annotations

from typing import Any, Optional, Type

import numpy as np
from scipy.constants import R
from scipy.optimize import brentq

from config import TOLERANCE
from model.thermo.component import endmember as component
from model.thermo.eos import eos
from model.thermo.heat_capacity import Cp

type num = np.number[Any]


class binary_phase:
    """ A class representing a phase in a binary system.
    Should always be used as part of a system object. Should never be used without it.
    Contains routines that deal with the phase's Gibbs energy, an important part of its nature."""
    component1: component
    component2: component
    mixing_parameter: num

    def __init__(self, component1: component, component2: component, mixing_parameter: num):
        self.component1 = component1
        self.component2 = component2
        self.mixing_parameter = mixing_parameter

    def G(self, X: num, P: num, T: num) -> num:
        """ Returns the Gibbs Free Energy of the given phase in P-T-X space

            Parameters
            ----------
            x : num
                Mole fraction(s) of component A
            P: num
                Pressure(s) at which to return the Gibbs Free Energy
            T: num
                Temperature(s) at which to return the Gibbs Free Energy

            Returns
            -------
            G: num
                Gibbs Free Energies at the (X, P, T) space specified.
            Raises
            ------
            ValueError
                Raised if X is out of bounds
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        return self.component1.mu(P, T) * X + self.component2.mu(P, T) * (1-X) + R*T*(X*np.log(X) + (1-X) * np.log(1-X)) + self.mixing_parameter * X * (1-X)

    def V(self, X: num, P: num, T: num) -> num:
        """
        Returns the molar volume of the phase through ideal mixing (linear interpolation of the endmembers)
        In the future, will also allow for excess volume (which creates a pressure dependence for the mixing parameters)

        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        V1 = self.component1.equation_of_state.V(P, T)
        V2 = self.component2.equation_of_state.V(P, T)
        return X*V1 + (1-X)*V2

    def Cp(self, X: num, T: num) -> num:
        """
            Returns the heat capacity of the phase through ideal mixing (linear interpolation of the endmemebers)

            Parameters
            ----------
            X: num
                Composition (molar fraction of component 1)
            T: num
                Temperature

            Returns
            -------
            Cp: num
                Heat capacity

            Exceptions
            ----------
            None explicitly thrown
        """
        return X*self.component1.Cp_model.cp(T) + (1-X)*self.component2.Cp_model.cp(T)

    def dG(self, X: num, P: num, T: num) -> num:
        """ Returns the first derivative of the Gibbs Free Energy with respect to composition of the given phase

            Parameters
            ----------
            x : num
                Mole fraction(s) of component A
            P: num
                Pressure(s) at which to return the Gibbs Free Energy
            T: num
                Temperature(s) at which to return the Gibbs Free Energy

            Returns
            -------
            G: num
                Gibbs Free Energies at the (X, P, T) space specified.
            Raises
            ------
            ValueError
                Raised if X is out of bounds (X not in [0, 1])
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        return self.component2.mu(P, T) - self.component1.mu(P, T) + R * T * (np.log(X) - np.log(1-X)) + self.mixing_parameter * (1 - 2 * X)

    def d2G(self, X: num, P: num, T: num) -> num:
        """ Returns the first derivative of the Gibbs Free Energy with respect to composition of the given phase

            Parameters
            ----------
            x : num
                Mole fraction(s) of component A
            P: num
                Pressure(s) at which to return the Gibbs Free Energy
            T: num
                Temperature(s) at which to return the Gibbs Free Energy

            Returns
            -------
            G: num
                Gibbs Free Energies at the (X, P, T) space specified.
            Raises
            ------
            ValueError
                Raised if X is out of bounds
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 0 or X == 1:
            return np.inf
        else:
            return R*T/(X * (1-X)) - 2*self.mixing_parameter

    def dG_mixed(self, X: num, P: num, T: num) -> num:
        """ Returns the first derivative of the Gibbs Free Energy with respect to composition,
            treating the two pure components as having equal chemical potential
            (i.e. ignoring component1.mu and component2.mu / their difference).

            P is accepted only for interface consistency with dG/d2G/inflection_point_1/2;
            the result does not depend on P since the chemical-potential difference term is dropped.

            Parameters
            ----------
            X : num
                Mole fraction(s) of component A
            P : num
                Unused; retained for signature consistency with dG/d2G
            T : num
                Temperature(s) at which to return the derivative

            Returns
            -------
            num
                The composition-derivative of the "mixing-only" Gibbs Free Energy at (X, T)

            Raises
            ------
            ValueError
                Raised if X is out of bounds (X not in [0, 1])
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        return R * T * (np.log(X) - np.log(1 - X)) + self.mixing_parameter * (1 - 2 * X)

    def mu1(self, X: num, P: num, T: num) -> num:
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 1:
            return -np.inf
        if X == 0:
            return self.component1.mu(P, T)
        return self.component1.mu(P, T) - R*T*np.log(X) + self.mixing_parameter * X * X

    def mu2(self, X: num, P: num, T: num) -> num:
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 1:
            return np.inf
        if X == 0:
            return -np.inf
        return self.component1.mu(P, T) - R*T*np.log(1-X) + self.mixing_parameter * (1 - X) * (1 - X)

    def inflection_point_1(self, P: num, T: num) -> num:
        if self.mixing_parameter < 2.0*R*T:
            return None
        return 0.5 * (1.0 - np.sqrt(1 - 2*R*T/self.mixing_parameter))

    def inflection_point_2(self, P: num, T: num) -> num:
        if self.mixing_parameter < 2.0*R*T:
            return None
        return 0.5 * (1.0 + np.sqrt(1 - 2*R*T/self.mixing_parameter))

    def parabolic_approxn_at(self, X: num, P: num, T: num) -> np.polynomial.Polynomial:
        return np.polynomial.Polynomial([
            self.G(X, P, T) - self.dG(X, P, T)*X + 0.5*self.d2G(X, P, T)*X**2,
            self.dG(X, P, T) - self.d2G(X, P, T)*X,
            0.5*self.d2G(X, P, T)
        ])

    def is_one_canyon(self, X: num, P: num, T: num) -> bool:
        return self.mixing_parameter > 2*R*T

    def intersection_with(self, ph: binary_phase, P: num, T: num) -> Optional[np.ndarray[num]]:
        if ph is None:
            return None
        g02 = self.component2.mu(P, T)
        g01 = self.component1.mu(P, T)
        g12 = ph.component2.mu(P, T)
        g11 = ph.component1.mu(P, T)
        a = ph.mixing_parameter - self.mixing_parameter
        b = (self.mixing_parameter - ph.mixing_parameter) + \
            (g02 - g12) - (g01 - g11)
        c = g01 - g11
        roots = np.polynomial.Polynomial([c, b, a]).roots()
        return roots[(np.abs(roots.imag) < TOLERANCE) & (roots.real >= 0.0) & (roots.real <= 1.0)]

    def min_range(self, P: num, T: num, X_min: num, X_max: num) -> num:
        mid = (X_min + X_max) / 2
        if (self.dG(X_min, P, T) > 0.0 or self.dG(X_max, P, T) < 0.0):
            return mid
        current_derivative = self.dG(mid, P, T)
        while X_max - X_min > 1.0e-12 and np.abs(current_derivative) > 1.0e-12:
            if (current_derivative > 0.0):
                X_min = mid
            else:
                X_max = mid
        return mid

    def min_1(self, P: num, T: num) -> num:
        return self.min_range(P, T, 0, self.inflection_point_1(P, T))

    def min_2(self, P: num, T: num) -> num:
        return self.min_range(P, T, self.inflection_point_2(P, T), 1)

    def minimum1_mixed(self, P: num, T: num) -> num:
        """ Returns the composition of the lower (X < 0.5) Gibbs Free Energy minimum,
            treating the two pure components as having equal chemical potential
            (ignoring component1.mu and component2.mu).

            Parameters
            ----------
            P : num
                Pressure (unused; retained for interface consistency, see dG_mixed)
            T : num
                Temperature at which to find the minimum

            Returns
            -------
            num
                The mole fraction X in (0, inflection_point_1) at which dG_mixed(X, T) == 0

            Raises
            ------
            ValueError
                Raised if mixing_parameter <= 2*R*T, in which case there is only a single
                Gibbs energy minimum (at X=0.5 by symmetry) rather than two, or if
                root-finding fails to converge.
        """
        x1 = self.inflection_point_1(P, T)
        if x1 is None:
            raise ValueError(
                f"No miscibility gap at T={T} (mixing_parameter={self.mixing_parameter} <= 2RT); "
                "there is only one Gibbs energy minimum (X=0.5 by symmetry), not two."
            )
        eps = 1.0e-10
        try:
            return brentq(lambda X: self.dG_mixed(X, P, T), eps, x1)
        except ValueError as e:
            raise ValueError(f"Failed to find minimum1_mixed at P={P}, T={T}: {e}") from e

    def minimum2_mixed(self, P: num, T: num) -> num:
        """ Returns the composition of the upper (X > 0.5) Gibbs Free Energy minimum,
            treating the two pure components as having equal chemical potential
            (ignoring component1.mu and component2.mu).

            Parameters
            ----------
            P : num
                Pressure (unused; retained for interface consistency, see dG_mixed)
            T : num
                Temperature at which to find the minimum

            Returns
            -------
            num
                The mole fraction X in (inflection_point_2, 1) at which dG_mixed(X, T) == 0

            Raises
            ------
            ValueError
                Raised if mixing_parameter <= 2*R*T, in which case there is only a single
                Gibbs energy minimum (at X=0.5 by symmetry) rather than two, or if
                root-finding fails to converge.
        """
        x2 = self.inflection_point_2(P, T)
        if x2 is None:
            raise ValueError(
                f"No miscibility gap at T={T} (mixing_parameter={self.mixing_parameter} <= 2RT); "
                "there is only one Gibbs energy minimum (X=0.5 by symmetry), not two."
            )
        eps = 1.0e-10
        try:
            return brentq(lambda X: self.dG_mixed(X, P, T), x2, 1.0 - eps)
        except ValueError as e:
            raise ValueError(f"Failed to find minimum2_mixed at P={P}, T={T}: {e}") from e

    def __eq__(self, other):
        return ((self.mixing_parameter - other.mixing_parameter) <= TOLERANCE) and (self.component1 == other.component1 and self.component2 == other.component2)

    def __repr__(self):
        return f"Phase component1 = {self.component1} component2 = {self.component2} param = {self.mixing_parameter}"

# Implement the following:
# Derivatives


"""
def dG(self, x: float, P: float, T: float) -> float  # First derivative
def d2G(self, x: float, P: float, T: float) -> float  # Second derivative

# Chemical potentials
def mu1(self, x: float, P: float, T: float) -> float
def mu2(self, x: float, P: float, T: float) -> float

# Geometry
def parabolic_approximation_at(self, x: float) -> Tuple[float, float, float]  # Returns (a, b, c)
def inflection_point1(self) -> float
def inflection_point2(self) -> float
def is_one_canyon(self, T: float) -> bool
def intersection_with(self, other_phase: binary_phase) -> Optional[np.ndarray]
def minimum1_mixed(self) -> float
def minimum2_mixed(self) -> float
"""
