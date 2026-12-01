from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
from scipy.constants import R

from config import TOLERANCE
from model.thermo.component import endmember as component
from model.thermo.excess import excess_model
from model.thermo.phase.phase import phase, branch

type num = np.number[Any]

def _S_pure(comp: component, P: num, T: num) -> num:
    """Compute the standard-state molar entropy of an endmember.

    Assembles ``S° = S₀ + ∫ Cp/T dT - (∂/∂T) ∫ V dP``, which is
    ``-(∂μ°/∂T)_P`` for the chemical potential ``component.mu`` builds: the
    reference entropy, the heat capacity model, and the equation of state
    contribute exactly the terms they contribute there, so the two cannot drift
    apart.

    :param comp: Endmember whose standard state is evaluated.
    :type comp: component
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: Standard-state molar entropy in J/(mol·K).
    :rtype: num
    """
    return (comp.S0 + comp.Cp_model.ent_int(comp.T0, T)
            - comp.equation_of_state.dVdPint_dT(T, comp.P0, P))

# TODO - implement the correct mixing rules depending on equations of state used

# TODO - add restriction on inconsistent EoSes (VdW + Birch = chaos right now)


class binary_phase(phase):
    """Binary phase with composition-dependent thermodynamic properties.

    Represents a single phase in a binary system with ideal mixing of components.
    Should always be used as part of a System object. Provides Gibbs energy,
    chemical potentials, and related derivatives for phase equilibrium calculations.

    :ivar component1: First endmember component.
    :ivar component2: Second endmember component.
    :ivar excess: Symmetric excess-energy model supplying the interaction
        parameter ``W(P)``; see :mod:`model.thermo.excess`.
    :ivar name: The phase name to display, e.g. on a diagram legend.
    """

    component1: component
    component2: component
    excess: excess_model
    name: str

    def __init__(self, component1: component, component2: component,
                 excess: excess_model, name: str = ""):
        """Initialize a binary phase.

        :param component1: First endmember component.
        :type component1: component
        :param component2: Second endmember component.
        :type component2: component
        :param excess: Symmetric excess-energy model supplying the
            interaction parameter ``W(P)`` that multiplies ``X * (1 - X)``
            in the Gibbs energy; see :mod:`model.thermo.excess`.
        :type excess: excess_model
        :param name: Display name for the phase, e.g. on a diagram legend
            (default: "", unnamed). Purely descriptive: it plays no part in
            :meth:`__eq__`, which compares phases by their thermodynamics.
        :type name: str
        """
        self.component1 = component1
        self.component2 = component2
        self.excess = excess
        self.name = name

    def G(self, X: num, P: num, T: num) -> num:
        """Compute Gibbs free energy of the phase.

        Calculates: G = X·μ₁° + (1-X)·μ₂° + RT[X·ln(X) + (1-X)·ln(1-X)] + W(P)·X·(1-X)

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
        return self.component1.mu(P, T) * X + self.component2.mu(P, T) * (1-X) + R*T*(X*np.log(X) + (1-X) * np.log(1-X)) + self.excess.W(P) * X * (1-X)

    def V(self, X: num, P: num, T: num, branch: branch = "vapour") -> num:
        """Compute molar volume of the phase at composition.

        Endmembers mix ideally (linear interpolation of their volumes, each
        taken on the requested branch), plus the excess volume ``∂G/∂P`` of
        the interaction term: ``dW/dP(P) * X * (1 - X)``. That term is exactly
        the pressure derivative of the excess Gibbs energy in :meth:`G`, which
        is what keeps ``V = ∂G/∂P`` -- the identity
        :meth:`~model.thermo.phase.phase.phase.dmu_dP`,
        :meth:`~model.thermo.phase.phase.phase.P_at_V` and the Legendre
        transforms rest on -- true for any excess model, not only a
        pressure-independent one. It vanishes identically when ``dW/dP = 0``,
        which is every model this project used before
        :mod:`model.thermo.excess` existed.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param branch: Which volume root each endmember's equation of state
            should report; see :data:`model.thermo.phase.phase.branch`.
            Defaults to "vapour", which preserves the volume this method has
            always reported.
        :type branch: branch
        :return: Molar volume in m³/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        V1 = self.component1.equation_of_state.V(P, T, branch=branch)
        V2 = self.component2.equation_of_state.V(P, T, branch=branch)
        return X*V1 + (1-X)*V2 + self.excess.dW_dP(P) * X * (1-X)

    def S(self, X: num, P: num, T: num) -> num:
        """Compute molar entropy of the phase.

        Calculates S = X·S₁° + (1-X)·S₂° - R[X·ln(X) + (1-X)·ln(1-X)], which is
        ``-(∂G/∂T)_{P,X}`` term by term for the Gibbs energy :meth:`G` returns.
        Both terms that survive the differentiation are closed form: the
        endmember standard-state entropies come from the heat capacity model and
        the equation of state, and the mixing term is the ideal configurational
        entropy. The equation-of-state term inside ``S°`` comes from
        :meth:`~model.thermo.eos.eos.eos.dVdPint_dT`, which is closed form for
        equations of state that override it and numerical otherwise, and which
        drops out entirely at the reference pressure.

        One model assumption is visible in what is absent: the excess model
        carries no temperature dependence (:mod:`model.thermo.excess` exposes
        only ``W(P)`` and ``dW/dP(P)``), so ``W(P)·X(1-X)`` contributes no
        excess entropy regardless of how ``W`` varies with pressure, and the
        pressure integrals inside ``S°`` are those of the pure endmembers
        exactly as before. That would have to be revisited together with
        :meth:`G` -- and with :meth:`V`, whose own excess term already
        reflects pressure dependence -- if an excess model ever gained a
        temperature dependence too.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Molar entropy in J/(mol·K).
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        S_endmembers = (X * _S_pure(self.component1, P, T)
                        + (1-X) * _S_pure(self.component2, P, T))
        if X == 0 or X == 1:
            return S_endmembers
        return S_endmembers - R * (X*np.log(X) + (1-X) * np.log(1-X))

    def dV_dX(self, X: num, P: num, T: num, branch: branch = "vapour") -> num:
        """Compute the composition derivative of the molar volume.

        Differentiates :meth:`V` term by term: the ideal part gives the
        difference of the endmember volumes on the requested branch, constant
        in X, and the excess part gives ``dW/dP(P) * (1 - 2X)``. The latter
        vanishes identically when ``dW/dP = 0``, recovering the old
        composition-independent result.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param branch: Which volume root each endmember's equation of state
            should report; see :data:`model.thermo.phase.phase.branch`.
        :type branch: branch
        :return: ``∂V/∂X`` in m³/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        return (self.component1.equation_of_state.V(P, T, branch=branch)
                - self.component2.equation_of_state.V(P, T, branch=branch)
                + self.excess.dW_dP(P) * (1 - 2*X))

    def dS_dX(self, X: num, P: num, T: num) -> num:
        """Compute the composition derivative of the molar entropy.

        Differentiates :meth:`S` term by term:
        ``∂S/∂X = S₁° - S₂° - R ln(X / (1 - X))``. The interaction parameter
        carries no temperature dependence, so the excess term contributes
        nothing here either. The configurational term diverges at the ends of
        the axis, where the signed limit is returned: ``+inf`` at X = 0 and
        ``-inf`` at X = 1.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Composition derivative of the molar entropy in J/(mol·K).
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 0:
            return np.inf
        if X == 1:
            return -np.inf
        return (_S_pure(self.component1, P, T) - _S_pure(self.component2, P, T)
                - R * (np.log(X) - np.log(1 - X)))

    def d3G(self, X: num, P: num, T: num) -> num:
        """Compute the third composition derivative of the Gibbs free energy.

        Calculates ∂³G/∂X³ = RT·[1/(1-X)² - 1/X²]. The endmember terms are
        linear in X and the excess term quadratic, so only the configurational
        term survives. Used by the critical-curve continuation (see
        :meth:`model.thermo.phase.phase.phase.d3G`). Returns the signed limit at
        the ends of the axis: ``-inf`` at X = 0 and ``+inf`` at X = 1.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa (unused; retained for signature consistency).
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: ``∂³G/∂X³`` in J/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 0:
            return -np.inf
        if X == 1:
            return np.inf
        return R * T * (1 / (1 - X)**2 - 1 / X**2)

    def d4G(self, X: num, P: num, T: num) -> num:
        """Compute the fourth composition derivative of the Gibbs free energy.

        Calculates ∂⁴G/∂X⁴ = 2RT·[1/X³ + 1/(1-X)³], from the configurational
        term alone, as for :meth:`d3G`. Used by the critical-curve continuation
        (see :meth:`model.thermo.phase.phase.phase.d4G`). Returns ``+inf`` at the
        ends of the axis.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa (unused; retained for signature consistency).
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: ``∂⁴G/∂X⁴`` in J/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 0 or X == 1:
            return np.inf
        return 2 * R * T * (1 / X**3 + 1 / (1 - X)**3)

    def d2V_dX2(self, X: num, P: num, T: num, branch: branch = "vapour") -> num:
        """Compute the second composition derivative of the molar volume.

        The ideal part of :meth:`V` is linear in X and drops out; only the
        excess term survives, giving ``-2 * dW/dP(P)``. This is also
        ``∂(∂²G/∂X²)/∂P``, the pressure column of the critical-curve
        continuation's Jacobian at the first critical condition (see
        :meth:`model.thermo.phase.phase.phase.d2V_dX2`): it is what gives the
        traced critical line real curvature in (P, T) when ``dW/dP != 0``,
        where a pressure-independent excess model (``dW/dP = 0`` everywhere)
        leaves it zero and the critical line flat, as documented in
        :class:`model.solvers.critical.critical`.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K (unused; retained for signature consistency).
        :type T: num
        :param branch: Volume root (unused; retained for signature consistency).
        :type branch: branch
        :return: ``∂²V/∂X²`` in m³/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        return -2 * self.excess.dW_dP(P)

    def d3V_dX3(self, X: num, P: num, T: num, branch: branch = "vapour") -> num:
        """Compute the third composition derivative of the molar volume.

        Still zero: the ideal part of :meth:`V` is linear in X and the excess
        part is quadratic, so both vanish under a third derivative regardless
        of ``dW/dP``. Used by the critical-curve continuation (see
        :meth:`model.thermo.phase.phase.phase.d3V_dX3`).

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa (unused; retained for signature consistency).
        :type P: num
        :param T: Temperature in K (unused; retained for signature consistency).
        :type T: num
        :param branch: Volume root (unused; retained for signature consistency).
        :type branch: branch
        :return: ``0.0`` m³/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        return 0.0

    def d2S_dX2(self, X: num, P: num, T: num) -> num:
        """Compute the second composition derivative of the molar entropy.

        Calculates ∂²S/∂X² = -R/(X(1-X)), from the configurational term; the
        endmember terms are linear in X and the interaction parameter carries no
        temperature dependence. Used by the critical-curve continuation (see
        :meth:`model.thermo.phase.phase.phase.d2S_dX2`). Returns ``-inf`` at the
        ends of the axis.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa (unused; retained for signature consistency).
        :type P: num
        :param T: Temperature in K (unused; retained for signature consistency).
        :type T: num
        :return: ``∂²S/∂X²`` in J/(mol·K).
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 0 or X == 1:
            return -np.inf
        return -R / (X * (1 - X))

    def d3S_dX3(self, X: num, P: num, T: num) -> num:
        """Compute the third composition derivative of the molar entropy.

        Calculates ∂³S/∂X³ = R·[1/X² - 1/(1-X)²], as for :meth:`d2S_dX2`. Used by
        the critical-curve continuation (see
        :meth:`model.thermo.phase.phase.phase.d3S_dX3`). Returns the signed limit
        at the ends of the axis: ``+inf`` at X = 0 and ``-inf`` at X = 1.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa (unused; retained for signature consistency).
        :type P: num
        :param T: Temperature in K (unused; retained for signature consistency).
        :type T: num
        :return: ``∂³S/∂X³`` in J/(mol·K).
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 0:
            return np.inf
        if X == 1:
            return -np.inf
        return R * (1 / X**2 - 1 / (1 - X)**2)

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

        Calculates ∂G/∂X = μ₁° - μ₂° - RT·[ln(1-X) - ln(X)] + W(P)·(1 - 2X)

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
        return self.component1.mu(P, T) - self.component2.mu(P, T) - R * T * (np.log(1-X) - np.log(X)) + self.excess.W(P) * (1 - 2 * X)

    def d2G(self, X: num, P: num, T: num) -> num:
        """Compute second derivative of Gibbs free energy with respect to composition.

        Calculates ∂²G/∂X² = RT/(X(1-X)) - 2·W(P)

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
            return R*T/(X * (1-X)) - 2*self.excess.W(P)

    def dG_mixed(self, X: num, P: num, T: num) -> num:
        """Compute composition derivative of mixing-only Gibbs energy.

        Calculates ∂G_mix/∂X = RT·[ln(X) - ln(1-X)] + W(P)·(1 - 2X), ignoring
        the pure component chemical potential difference.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa. Used: the excess term depends on it whenever
            the phase's excess model does.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Composition derivative in J/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        return R * T * (np.log(X) - np.log(1 - X)) + self.excess.W(P) * (1 - 2 * X)

    def mu1(self, X: num, P: num, T: num) -> num:
        """Compute chemical potential of component 1 in the phase.

        Calculates μ₁ = μ₁° + RT·ln(X) + W(P)·(1-X)²

        Both endpoints are the limits of that expression rather than separate
        conventions. At X = 1 the phase is pure component 1, the logarithm and
        the excess term both vanish, and μ₁ is the standard-state potential. At
        X = 0 component 1 is absent and the logarithm diverges: the first mole
        added to the pure other endmember gains an unbounded amount of mixing
        entropy, so the potential is -inf and not a finite number. A finite
        value there would let a common tangent anchor itself on the endpoint.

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
        if X == 0:
            return -np.inf
        if X == 1:
            return self.component1.mu(P, T)
        return self.component1.mu(P, T) + R*T*np.log(X) + self.excess.W(P) * (1-X) * (1-X)

    def mu2(self, X: num, P: num, T: num) -> num:
        """Compute chemical potential of component 2 in the phase.

        Calculates μ₂ = μ₂° + RT·ln(1-X) + W(P)·X²

        The mirror image of :meth:`mu1`: the endpoints are the limits of that
        expression, so μ₂ is the standard-state potential at X = 0, where the
        phase is pure component 2, and -inf at X = 1, where component 2 is the
        absent one.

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
            return -np.inf
        if X == 0:
            return self.component2.mu(P, T)
        return self.component2.mu(P, T) + R*T*np.log(1-X) + self.excess.W(P) * (X) * (X)

    def inflection_point_1(self, P: num, T: num) -> num:
        """Compute composition of lower spinodal point.

        Returns the lower composition where d²G/dX² = 0, if the miscibility gap
        exists (W(P) ≥ 2RT). Otherwise returns None.

        :param P: Pressure in Pa. Used: the gap condition is evaluated against
            ``W(P)``, which a pressure-dependent excess model varies with it.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Spinodal composition or None if no miscibility gap.
        :rtype: num or None
        """
        W = self.excess.W(P)
        if W < 2.0*R*T:
            return None
        return 0.5 * (1.0 - np.sqrt(1 - 2*R*T/W))

    def inflection_point_2(self, P: num, T: num) -> num:
        """Compute composition of upper spinodal point.

        Returns the upper composition where d²G/dX² = 0, if the miscibility gap
        exists (W(P) ≥ 2RT). Otherwise returns None.

        :param P: Pressure in Pa. Used: the gap condition is evaluated against
            ``W(P)``, which a pressure-dependent excess model varies with it.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Spinodal composition or None if no miscibility gap.
        :rtype: num or None
        """
        W = self.excess.W(P)
        if W < 2.0*R*T:
            return None
        return 0.5 * (1.0 + np.sqrt(1 - 2*R*T/W))

    def is_one_canyon(self, P: num, T: num) -> bool:
        """Check if phase has single (unmixed) Gibbs energy minimum.

        Returns True if W(P) <= 2RT (no miscibility gap). The critical point
        W(P) = 2RT counts as one canyon: the two minima have merged at X = 0.5,
        so there is a single (inflectional) minimum there and no tie line to draw.
        This is the complement of the condition under which
        ``inflection_point_1``/``inflection_point_2`` return spinodal
        compositions, up to that shared boundary.

        :param P: Pressure in Pa. Used: the gap condition is evaluated against
            ``W(P)``, which a pressure-dependent excess model varies with it.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: True if single canyon exists.
        :rtype: bool
        """
        return self.excess.W(P) <= 2*R*T

    def intersection_with(self, ph: phase, P: num, T: num) -> Optional[np.ndarray[num]]:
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

        :param ph: Second phase to intersect with. Must be another
            ``binary_phase``: the closed form below reads its endmembers and
            interaction parameter, which the abstract ``phase`` interface does
            not promise.
        :type ph: phase
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Array of intersection compositions in [0, 1], or None if no phase.
        :rtype: Optional[np.ndarray[num]]
        :raises TypeError: If ``ph`` is a phase of some other formalism, whose
                           Gibbs energy this quadratic does not describe.
        """
        if ph is None:
            return None
        if not isinstance(ph, binary_phase):
            raise TypeError(
                "binary_phase.intersection_with solves a regular-solution "
                f"quadratic and needs another binary_phase, got {type(ph).__name__}.")
        A = self.component1.mu(P, T) - ph.component1.mu(P, T)
        B = self.component2.mu(P, T) - ph.component2.mu(P, T)
        dW = self.excess.W(P) - ph.excess.W(P)
        roots = np.polynomial.Polynomial([B, A - B + dW, -dW]).roots()
        # The imaginary part is screened against TOLERANCE rather than the much
        # tighter _IMAG_TOL so that a pair of curves on the verge of tangency
        # still reports its incipient crossing. Those near-tangent roots are the
        # only seeds the tangent solver has close to a critical point, and
        # dropping them makes the tangent set collapse there.
        physical = ((np.abs(roots.imag) < TOLERANCE)
                    & (roots.real >= 0.0) & (roots.real <= 1.0))
        return np.real(roots[physical]).astype(float)

    def _canyons(self, P: num, T: num) -> list[tuple[float, float]]:
        """List the composition brackets of the phase's Gibbs energy canyons.

        Above the critical temperature of its gap a regular solution is convex
        across the whole axis and has one canyon, (0, 1). Below it the spinodals
        cut out the concave stretch and leave two, (0, IP1) and (IP2, 1). The
        critical point itself counts as one canyon, which is the convention
        :meth:`is_one_canyon` sets and which the spinodals agree with there --
        both have collapsed onto X = 0.5.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: One ``(X_min, X_max)`` bracket per canyon, in ascending
                 composition order.
        :rtype: list[tuple[float, float]]
        """
        if self.is_one_canyon(P, T):
            return [(0.0, 1.0)]
        return [(0.0, float(self.inflection_point_1(P, T))),
                (float(self.inflection_point_2(P, T)), 1.0)]

    def _minima_of(self, dG_f: Callable[[num, num, num], num],
                   P: num, T: num) -> np.ndarray:
        """Collect the stationary points of a composition derivative, one per canyon.

        Each canyon is convex, so it holds at most one stationary point and that
        point is a minimum -- which is what makes a bracketed solve the right
        tool here, and what a scan for sign changes over the whole axis would
        have to filter for, since the maximum between two canyons changes sign
        just as a minimum does.

        :param dG_f: Composition derivative to find the roots of, called as
                     ``dG_f(X, P, T)``.
        :type dG_f: Callable[[num, num, num], num]
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Ascending compositions at which ``dG_f`` vanishes, one per
                 canyon that holds a stationary point.
        :rtype: np.ndarray
        """
        roots = [self._min_in(dG_f, P, T, X_min, X_max)
                 for X_min, X_max in self._canyons(P, T)]
        return np.array([X for X in roots if X is not None], dtype=float)

    def minima(self, P: num, T: num) -> np.ndarray:
        """Find the compositions of every interior Gibbs energy minimum.

        Two entries below the critical temperature of the gap, one above it, and
        none when the endmember tilt is steep enough to carry ``dG`` clear of
        zero across every canyon. A tilt that clears only the upper canyon
        leaves one entry, and that entry is the lower minimum -- the gap is
        still there, so the length alone does not distinguish this phase from a
        single-canyon one and callers needing that distinction should ask
        :meth:`is_one_canyon`.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Ascending compositions in (0, 1) where dG/dX = 0.
        :rtype: np.ndarray
        """
        return self._minima_of(self.dG, P, T)

    def minima_mixed(self, P: num, T: num) -> np.ndarray:
        """Find the compositions of every mixing-only Gibbs energy minimum.

        The mixing curve carries no endmember tilt and is symmetric about
        X = 0.5, and its ideal term diverges at each pure endmember, so
        ``dG_mixed`` changes sign across every canyon and each one therefore
        does hold a root: two entries below the critical temperature, mirrored
        about the midpoint, and the single entry X = 0.5 above it. Unlike
        :meth:`minima`, this array never loses an entry of a gap that exists,
        which is why the self-tangent seeds come from here.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Ascending compositions in (0, 1) where dG_mix/dX = 0.
        :rtype: np.ndarray
        """
        return self._minima_of(self.dG_mixed, P, T)

    def __eq__(self, other: object) -> bool:
        """Two phases are equal when their endmembers and excess model agree.

        The excess model is compared by value (:meth:`excess_model.__eq__
        <model.thermo.excess.excess_model.excess_model.__eq__>`), the same way
        the old scalar ``mixing_parameter`` was compared on its absolute
        difference, so that equality stays symmetric: ``tangent_list.between``
        identifies phases with ``==``, and an ordering-dependent answer there
        would attribute a tangent to a phase it does not connect.

        Args:
            other: the object to compare against.

        Returns:
            True when both phases share endmembers and an equal excess model.
            ``NotImplemented`` for non-phases, so Python falls back to
            identity comparison.
        """
        if not isinstance(other, binary_phase):
            return NotImplemented
        return bool(
            self.excess == other.excess
            and self.component1 == other.component1
            and self.component2 == other.component2)

    def __repr__(self):
        return f"Phase component1 = {self.component1} component2 = {self.component2} excess = {self.excess!r}"
