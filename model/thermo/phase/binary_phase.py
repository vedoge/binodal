from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
from scipy.constants import R
from scipy.differentiate import derivative

from config import TOLERANCE
from model.thermo.component import endmember as component
from model.thermo.phase.phase import phase

type num = np.number[Any]

# Convergence targets for the one term of the entropy that is not closed form,
# the temperature derivative of the equation of state pressure integral. The
# absolute target is what makes the estimate converge at all for an EOS whose
# volume does not depend on temperature -- a Birch-Murnaghan solid, say -- where
# the derivative is identically zero and a relative target is unsatisfiable.
# 1e-8 J/(mol·K) is far below any entropy difference of physical interest and
# comfortably above the ~1e-10 noise the underlying root-finding leaves behind.
_dVdPint_dT_RTOL = 1.0e-10
_dVdPint_dT_ATOL = 1.0e-8


def _dVdPint_dT(comp: component, P: num, T: num) -> num:
    """Compute the temperature derivative of the EOS pressure integral.

    Returns ``(∂/∂T) ∫ V dP`` taken from the component reference pressure to
    ``P``, equivalently ``∫ (∂V/∂T)_P dP`` over the same interval. This is the
    only part of :meth:`binary_phase.S` that is not closed form, and it is
    numerical because the ``eos`` interface exposes the integral but no
    temperature derivative of it: a closed form exists for each individual
    equation of state, but reaching it from here would mean branching on the
    concrete EOS, which the abstraction the project is built on forbids.

    The integral vanishes identically in ``T`` when ``P`` is the reference
    pressure, so that case short circuits and the entropy there is exact.

    :param comp: Endmember whose equation of state is integrated.
    :type comp: component
    :param P: Upper limit of the pressure integral in Pa.
    :type P: num
    :param T: Temperature in K at which the derivative is taken.
    :type T: num
    :return: Derivative in J/(mol·K).
    :rtype: num
    :raises ValueError: If T is not positive, or if the extrapolation fails to
                        converge.
    """
    if T <= 0:
        raise ValueError(f"Temperature must be positive; got T={T}")
    if P == comp.P0:
        return 0.0

    eos = comp.equation_of_state

    def VdPint(T_trial: np.ndarray) -> np.ndarray:
        # The equations of state solve a cubic or run a bracketed search per
        # call and are scalar-only, so the elementwise loop SciPy expects here
        # has to be written out.
        trials = np.asarray(T_trial, dtype=float)
        values = [float(eos.VdPint(float(t), comp.P0, P)) for t in trials.ravel()]
        return np.array(values).reshape(trials.shape)

    result = derivative(VdPint, float(T), initial_step=1.0e-3 * float(T),
                        tolerances={"rtol": _dVdPint_dT_RTOL,
                                    "atol": _dVdPint_dT_ATOL})
    if not result.success:
        raise ValueError(
            f"Temperature derivative of the pressure integral did not converge "
            f"at P={P}, T={T} (status={result.status}).")
    return float(result.df)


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
            - _dVdPint_dT(comp, P, T))

# TODO - implement the correct mixing rules depending on equations of state used

# TODO - add restriction on inconsistent EoSes (VdW + Birch = chaos right now)

# TODO - build an extensible excess energy model (so I can swap between one- and two- parameter Margules, etc)


class binary_phase(phase):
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

    def S(self, X: num, P: num, T: num) -> num:
        """Compute molar entropy of the phase.

        Calculates S = X·S₁° + (1-X)·S₂° - R[X·ln(X) + (1-X)·ln(1-X)], which is
        ``-(∂G/∂T)_{P,X}`` term by term for the Gibbs energy :meth:`G` returns.
        Both terms that survive the differentiation are closed form: the
        endmember standard-state entropies come from the heat capacity model and
        the equation of state, and the mixing term is the ideal configurational
        entropy. The only numerical step is inside ``S°`` -- see
        :func:`_dVdPint_dT` -- and it drops out entirely at the reference
        pressure.

        Two model assumptions are visible in what is absent. The interaction
        parameter carries no temperature dependence, so ``W·X(1-X)`` contributes
        no excess entropy; and volume mixes ideally, so the pressure integrals
        are those of the pure endmembers. Both would have to be revisited
        together with :meth:`G` if either were relaxed.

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
