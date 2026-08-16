from __future__ import annotations

from typing import Any, Optional, Type

import numpy as np
from scipy.constants import R
from scipy.optimize import brentq

from config import TOLERANCE, _EPS_CLAMP as _EPS
from .component import endmember as component
from .eos import eos
from .heat_capacity import Cp

type num = np.number[Any]

# TODO - implement the correct mixing rules depending on equations of state used

# TODO - add restriction on inconsistent EoSes (VdW + Birch = chaos right now)

# TODO - build an extensible excess energy model (so I can swap between one- and two- parameter Margules, etc)


class binary_phase:
    """Binary phase with composition-dependent thermodynamic properties.

    Represents a single phase in a binary system with ideal mixing of components.
    Should always be used as part of a System object. Provides Gibbs energy,
    chemical potentials, and related derivatives for phase equilibrium calculations.

    :ivar component1: First endmember component.
    :ivar component2: Second endmember component.
    :ivar mixing_parameter: Symmetric mixing parameter in J/mol.
    """

    component1: component
    component2: component
    mixing_parameter: num

    def __init__(self, component1: component, component2: component, mixing_parameter: num):
        """Initialize a binary phase.

        :param component1: First endmember component.
        :type component1: component
        :param component2: Second endmember component.
        :type component2: component
        :param mixing_parameter: Symmetric excess mixing parameter in J/mol.
        :type mixing_parameter: num
        """
        self.component1 = component1
        self.component2 = component2
        self.mixing_parameter = mixing_parameter

    def G(self, X: num, P: num, T: num) -> num:
        """Compute Gibbs free energy of the phase.

        Calculates: G = X·μ₁° + (1-X)·μ₂° + RT[X·ln(X) + (1-X)·ln(1-X)] + W_mix·X·(1-X)

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Molar Gibbs free energy in J/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 0:
            return self.component2.mu(P, T)
        elif X == 1:
            return self.component1.mu(P, T)
        return self.component1.mu(P, T) * X + self.component2.mu(P, T) * (1-X) + R*T*(X*np.log(X) + (1-X) * np.log(1-X)) + self.mixing_parameter * X * (1-X)

    def V(self, X: num, P: num, T: num) -> num:
        """Compute molar volume of the phase at composition.

        Uses ideal mixing (linear interpolation of endmember volumes).

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Molar volume in m³/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        V1 = self.component1.equation_of_state.V(P, T)
        V2 = self.component2.equation_of_state.V(P, T)
        return X*V1 + (1-X)*V2

    def Cp(self, X: num, T: num) -> num:
        """Compute heat capacity of the phase at composition.

        Uses ideal mixing (linear interpolation of endmember heat capacities).

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param T: Temperature in K.
        :type T: num
        :return: Molar heat capacity in J/(mol·K).
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        return X*self.component1.Cp_model.cp(T) + (1-X)*self.component2.Cp_model.cp(T)

    def dG(self, X: num, P: num, T: num) -> num:
        """Compute first derivative of Gibbs free energy with respect to composition.

        Calculates ∂G/∂X = μ₁° - μ₂° - RT·[ln(1-X) - ln(X)] + W_mix·(1 - 2X)

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Composition derivative in J/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        return self.component1.mu(P, T) - self.component2.mu(P, T) - R * T * (np.log(1-X) - np.log(X)) + self.mixing_parameter * (1 - 2 * X)

    def d2G(self, X: num, P: num, T: num) -> num:
        """Compute second derivative of Gibbs free energy with respect to composition.

        Calculates ∂²G/∂X² = RT/(X(1-X)) - 2·W_mix

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Composition second derivative in J/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 0 or X == 1:
            return np.inf
        else:
            return R*T/(X * (1-X)) - 2*self.mixing_parameter

    def dG_mixed(self, X: num, P: num, T: num) -> num:
        """Compute composition derivative of mixing-only Gibbs energy.

        Calculates ∂G_mix/∂X = RT·[ln(X) - ln(1-X)] + W_mix·(1 - 2X), ignoring
        the pure component chemical potential difference.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa (unused; retained for signature consistency).
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Composition derivative in J/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        return R * T * (np.log(X) - np.log(1 - X)) + self.mixing_parameter * (1 - 2 * X)

    def mu1(self, X: num, P: num, T: num) -> num:
        """Compute chemical potential of component 1 in the phase.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Chemical potential of component 1 in J/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 1:
            return -np.inf
        if X == 0:
            return self.component1.mu(P, T)
        return self.component1.mu(P, T) + R*T*np.log(X) + self.mixing_parameter * (1-X) * (1-X)

    def mu2(self, X: num, P: num, T: num) -> num:
        """Compute chemical potential of component 2 in the phase.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Chemical potential of component 2 in J/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 1:
            return self.component2.mu(P, T)
        if X == 0:
            return -np.inf
        return self.component2.mu(P, T) + R*T*np.log(1-X) + self.mixing_parameter * (X) * (X)

    def inflection_point_1(self, P: num, T: num) -> num:
        """Compute composition of lower spinodal point.

        Returns the lower composition where d²G/dX² = 0, if the miscibility gap
        exists (W_mix ≥ 2RT). Otherwise returns None.

        :param P: Pressure in Pa (unused).
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Spinodal composition or None if no miscibility gap.
        :rtype: num or None
        """
        if self.mixing_parameter < 2.0*R*T:
            return None
        return 0.5 * (1.0 - np.sqrt(1 - 2*R*T/self.mixing_parameter))

    def inflection_point_2(self, P: num, T: num) -> num:
        """Compute composition of upper spinodal point.

        Returns the upper composition where d²G/dX² = 0, if the miscibility gap
        exists (W_mix ≥ 2RT). Otherwise returns None.

        :param P: Pressure in Pa (unused).
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Spinodal composition or None if no miscibility gap.
        :rtype: num or None
        """
        if self.mixing_parameter < 2.0*R*T:
            return None
        return 0.5 * (1.0 + np.sqrt(1 - 2*R*T/self.mixing_parameter))

    def parabolic_approxn_at(self, X: num, P: num, T: num) -> np.polynomial.Polynomial:
        """Compute parabolic (quadratic) approximation of Gibbs energy at composition.

        Taylor expansion: G(x) ≈ G(X) + dG(X)·(x-X) + ½·d²G(X)·(x-X)²

        :param X: Reference composition in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Polynomial in shifted coordinate (x - X).
        :rtype: np.polynomial.Polynomial
        """
        return np.polynomial.Polynomial([
            self.G(X, P, T) - self.dG(X, P, T)*X + 0.5*self.d2G(X, P, T)*X**2,
            self.dG(X, P, T) - self.d2G(X, P, T)*X,
            0.5*self.d2G(X, P, T)
        ])

    def is_one_canyon(self, P: num, T: num) -> bool:
        """Check if phase has single (unmixed) Gibbs energy minimum.

        Returns True if W_mix <= 2RT (no miscibility gap). The critical point
        W_mix = 2RT counts as one canyon: the two minima have merged at X = 0.5,
        so there is a single (inflectional) minimum there and no tie line to draw.
        This is the complement of the condition under which
        ``inflection_point_1``/``inflection_point_2`` return spinodal
        compositions, up to that shared boundary.

        :param P: Pressure in Pa (unused).
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: True if single canyon exists.
        :rtype: bool
        """
        return self.mixing_parameter <= 2*R*T

    def intersection_with(self, ph: binary_phase, P: num, T: num) -> Optional[np.ndarray[num]]:
        """Find compositions where Gibbs energies of two phases are equal.

        Solves for intersections of G curves in composition space at fixed (P, T).
        The ideal entropy of mixing is identical in both phases and cancels, so
        the difference is the quadratic

        .. math::
            \\Delta G(X) = X A + (1 - X) B + \\Delta W \\, X (1 - X)

        with A the component-1 chemical potential difference, B the component-2
        difference and ΔW the difference of interaction parameters. Expanding in
        powers of X gives the coefficients used below.

        X is the mole fraction of *component 1* here, so that G(0) is the
        component-2 potential. The Java reference counts the other component, and
        its coefficients are the image of these under X -> 1 - X; the two are not
        interchangeable, and using them unaltered mirrors every crossing about
        X = 0.5.

        Degenerate cases fall out of the polynomial: with equal interaction
        parameters the quadratic term vanishes and a single root is returned, and
        two identical phases give the zero polynomial and hence no isolated
        intersections.

        :param ph: Second phase to intersect with.
        :type ph: binary_phase
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Array of intersection compositions in [0, 1], or None if no phase.
        :rtype: Optional[np.ndarray[num]]
        """
        if ph is None:
            return None
        A = self.component1.mu(P, T) - ph.component1.mu(P, T)
        B = self.component2.mu(P, T) - ph.component2.mu(P, T)
        dW = self.mixing_parameter - ph.mixing_parameter
        roots = np.polynomial.Polynomial([B, A - B + dW, -dW]).roots()
        # The imaginary part is screened against TOLERANCE rather than the much
        # tighter _IMAG_TOL so that a pair of curves on the verge of tangency
        # still reports its incipient crossing. Those near-tangent roots are the
        # only seeds the tangent solver has close to a critical point, and
        # dropping them makes the tangent set collapse there.
        physical = ((np.abs(roots.imag) < TOLERANCE)
                    & (roots.real >= 0.0) & (roots.real <= 1.0))
        return np.real(roots[physical]).astype(float)

    def min_range(self, P: num, T: num, X_min: num, X_max: num) -> num:
        """Find composition of Gibbs energy minimum in composition bracket.

        Finds the root of dG in (X_min, X_max) using Brent's method. Pulls
        endpoints inside (0, 1) by ε_clamp to avoid dG singularities.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param X_min: Lower bracket bound in [0, 1].
        :type X_min: num
        :param X_max: Upper bracket bound in [0, 1].
        :type X_max: num
        :return: Composition where dG = 0 in bracket.
        :rtype: num
        :raises ValueError: If bracket is empty, inverted, outside [0,1],
                            collapses when clamped, or contains no stationary point.
        """
        if not (0.0 <= X_min < X_max <= 1.0):
            raise ValueError(
                f"Invalid composition bracket [{X_min}, {X_max}]: "
                "require 0 <= X_min < X_max <= 1.")
        lo = max(X_min, _EPS)
        hi = min(X_max, 1.0 - _EPS)
        if lo >= hi:
            raise ValueError(
                f"Composition bracket [{X_min}, {X_max}] collapses once its "
                f"endpoints are moved inside (0, 1) by {_EPS}.")

        dG_lo = self.dG(lo, P, T)
        dG_hi = self.dG(hi, P, T)
        if dG_lo * dG_hi > 0.0:
            sign = "positive" if dG_lo > 0.0 else "negative"
            raise ValueError(
                f"Gibbs energy has no stationary point in [{X_min}, {X_max}] at "
                f"P={P}, T={T}: dG is {sign} across the whole bracket, so the "
                "minimum over it lies on an endpoint.")
        return brentq(lambda X: self.dG(X, P, T), lo, hi)

    def min_1(self, P: num, T: num) -> num:
        """Find composition of lower Gibbs energy minimum (X < inflection_point_1).

        Finds stationary point in the lower canyon of a miscibility gap.
        Raises ValueError if no miscibility gap exists.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Composition where dG = 0 in lower canyon.
        :rtype: num
        :raises ValueError: If no miscibility gap exists (W_mix ≤ 2RT) or
                            if canyon contains no stationary point.
        """
        X_spinodal = self.inflection_point_1(P, T)
        if X_spinodal is None:
            raise ValueError(
                f"No miscibility gap at T={T} (mixing_parameter={self.mixing_parameter} <= 2RT); "
                "there is a single Gibbs energy canyon, so min_1 is undefined."
            )
        return self.min_range(P, T, 0.0, X_spinodal)

    def min_2(self, P: num, T: num) -> num:
        """Find composition of upper Gibbs energy minimum (X > inflection_point_2).

        Finds stationary point in the upper canyon of a miscibility gap.
        Raises ValueError if no miscibility gap exists.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Composition where dG = 0 in upper canyon.
        :rtype: num
        :raises ValueError: If no miscibility gap exists (W_mix ≤ 2RT) or
                            if canyon contains no stationary point.
        """
        X_spinodal = self.inflection_point_2(P, T)
        if X_spinodal is None:
            raise ValueError(
                f"No miscibility gap at T={T} (mixing_parameter={self.mixing_parameter} <= 2RT); "
                "there is a single Gibbs energy canyon, so min_2 is undefined."
            )
        return self.min_range(P, T, X_spinodal, 1.0)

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
            # scipy implements this for us
            return brentq(lambda X: self.dG_mixed(X, P, T), eps, x1)
        except ValueError as e:
            raise ValueError(
                f"Failed to find minimum1_mixed at P={P}, T={T}: {e}") from e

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
            raise ValueError(
                f"Failed to find minimum2_mixed at P={P}, T={T}: {e}") from e

    def __eq__(self, other: object) -> bool:
        """Two phases are equal when their endmembers and interaction parameter agree.

        The comparison of the mixing parameter is on its absolute difference, so
        that equality is symmetric: ``tangent_list.between`` identifies phases
        with ``==``, and an ordering-dependent answer there would attribute a
        tangent to a phase it does not connect.

        Args:
            other: the object to compare against.

        Returns:
            True when both phases share endmembers and agree on the interaction
            parameter to within TOLERANCE. ``NotImplemented`` for non-phases, so
            Python falls back to identity comparison.
        """
        if not isinstance(other, binary_phase):
            return NotImplemented
        return bool(
            abs(self.mixing_parameter - other.mixing_parameter) <= TOLERANCE
            and self.component1 == other.component1
            and self.component2 == other.component2)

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
