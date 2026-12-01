from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np
from numpy.typing import NDArray
from scipy.constants import R
from scipy.optimize import brentq

from config import _EPS_CLAMP as _EPS
from config import _IMAG_TOL
from config import FVV_CANCELLATION_ULPS as _FVV_CANCELLATION_ULPS
from config import TOLERANCE
from model.thermo.component import endmember as component
from model.thermo.eos.cubic import real_cubic_roots_vec, roots_above_vec
from model.thermo.eos.van_der_waals import VanDerWaals
from model.thermo.phase.phase import branch, phase

type num = np.number[Any]

# The fVV cancellation threshold relative to its terms, hoisted out of
# _v_family: np.finfo is a per-call object lookup, and _v_family runs once per
# Gibbs-energy derivative.
_FVV_CANCELLATION_RTOL = _FVV_CANCELLATION_ULPS * float(np.finfo(float).eps)

_SPINODAL_SCAN_POINTS = 400
"""Grid points :meth:`vdw_one_fluid_phase._spinodal_roots` scans for sign
changes of ``d2G``.

Fine enough that the (at most) two roots of the mixture spinodal are not
merged into the same scan interval; the same order of magnitude as the scans
in :mod:`model.thermo.eos.eos` and :mod:`model.thermo.volumetric`. The scan is
one vectorised evaluation (:meth:`vdw_one_fluid_phase._d2G_grid`), so its cost
grows only weakly with this number.
"""

# Where :meth:`vdw_one_fluid_phase._kinks` samples the Maxwell gap inside one
# three-root interval, as fractions of the interval's width. The fractions
# crowd towards both edges, where the root that is about to disappear sits
# near its own spinodal, so that a kink close to an edge is still bracketed;
# scaling by the width makes the sampling equally fine however narrow the
# interval is.
_KINK_SAMPLE_FRACTIONS = np.concatenate((
    [1e-9, 1e-6, 1e-3], np.linspace(0.01, 0.99, 50), [1.0 - 1e-3, 1.0 - 1e-6, 1.0 - 1e-9]))

# Largest imaginary part, relative to the root's modulus, for which a zero of
# the volume cubic's discriminant still counts as real in
# :meth:`vdw_one_fluid_phase._three_root_intervals`: the companion-matrix
# solver can return a real zero with a round-off imaginary part. Two zeros that
# nearly coincide -- a three-root interval about to vanish on the critical line
# -- may instead come back as a conjugate pair with one shared real part; the
# interval then has zero width and is dropped, which loses only a kink whose
# liquid and vapour roots have all but merged.
_IMAG_ROOT_TOL = 1e-9

type root = Literal["vapour", "liquid", "stable"]
"""Which volume root a :class:`vdw_one_fluid_phase` evaluates its potentials
on; see :attr:`vdw_one_fluid_phase.root`."""

_INTERSECTION_SCAN_POINTS = 400
"""Grid points :meth:`vdw_one_fluid_phase.intersection_with` scans for sign
changes of ``G_self - G_other``."""


def _mix_entropy(X: num) -> num:
    """Ideal configurational entropy of mixing, ``X ln X + (1-X) ln(1-X)``.

    Evaluated as an explicit zero at the endpoints rather than through the
    formula itself: ``X ln X`` there is ``0 * (-inf)``, which is ``nan`` in
    floating point, not the ``0`` the limit actually takes.

    :param X: Mole fraction of component 1 in [0, 1].
    :type X: num
    :return: Dimensionless mixing entropy, ``<= 0``.
    :rtype: num
    """
    if X == 0.0 or X == 1.0:
        return 0.0
    return X * np.log(X) + (1.0 - X) * np.log(1.0 - X)


def _mix_prime(X: num) -> num:
    """First derivative of :func:`_mix_entropy`, ``ln(X / (1 - X))``.

    Written as a difference of logarithms rather than the equivalent
    ``np.log(X / (1 - X))``: the latter divides by zero at ``X = 1`` before
    the logarithm ever sees it, where the difference form only takes
    ``np.log`` of zero, which is well-defined (``-inf``/``+inf``). :meth:`dG`
    does call this at the exact endpoints without guarding them -- matching
    :meth:`~model.thermo.phase.binary_phase.binary_phase.dG`, which has the
    same gap -- so at ``X = 0`` or ``X = 1`` this still raises under this
    project's ``error::RuntimeWarning`` test policy, even though it would
    return a correctly signed infinity outside of it.

    :param X: Mole fraction of component 1 in (0, 1).
    :type X: num
    :return: ``d(mix)/dX``, dimensionless.
    :rtype: num
    """
    return np.log(X) - np.log(1.0 - X)


def _mix_pp(X: num) -> num:
    """Second derivative of :func:`_mix_entropy`, ``1 / (X (1 - X))``.

    Diverges to ``+inf`` at both ends of the composition axis; callers must
    special-case ``X == 0`` and ``X == 1`` before reaching this, since the
    bare division here raises for plain Python floats rather than returning
    ``inf``.

    :param X: Mole fraction of component 1 in (0, 1).
    :type X: num
    :return: ``d2(mix)/dX2``, dimensionless.
    :rtype: num
    """
    return 1.0 / (X * (1.0 - X))


def _mix_ppp(X: num) -> num:
    """Third derivative of :func:`_mix_entropy`, ``-1/X**2 + 1/(1-X)**2``.

    :param X: Mole fraction of component 1 in (0, 1).
    :type X: num
    :return: ``d3(mix)/dX3``, dimensionless.
    :rtype: num
    """
    return -1.0 / X**2 + 1.0 / (1.0 - X)**2


def _mix_pppp(X: num) -> num:
    """Fourth derivative of :func:`_mix_entropy`, ``2/X**3 + 2/(1-X)**3``.

    :param X: Mole fraction of component 1 in (0, 1).
    :type X: num
    :return: ``d4(mix)/dX4``, dimensionless.
    :rtype: num
    """
    return 2.0 / X**3 + 2.0 / (1.0 - X)**3


@dataclass(frozen=True)
class _VFamily:
    """The ``V``- and mixed-partial derivatives of ``F`` needed at one state,
    together with the implicit-function derivatives of ``V(X, P, T)`` they
    determine.

    Every field is a smooth function of ``X`` across the whole composition
    axis -- unlike the pure ``X``-partials of ``F``, nothing here divides by
    ``X`` or ``1 - X`` -- so this bundle is safe to build at ``X = 0`` and
    ``X = 1`` without special-casing.

    :ivar V: Molar volume in m^3/mol.
    :ivar beta: ``V - b(X)``, the vdW free-volume in m^3/mol.
    :ivar fVV: ``d2F/dV2``.
    :ivar fVX: ``d2F/dV dX``.
    :ivar fVXX: ``d3F/dV dX2``.
    :ivar fVXXX: ``d4F/dV dX3``.
    :ivar fVVX: ``d3F/dV2 dX``.
    :ivar fVVXX: ``d4F/dV2 dX2``.
    :ivar fVVVX: ``d4F/dV3 dX``.
    :ivar Vp: ``dV/dX`` at fixed (P, T).
    :ivar Vpp: ``d2V/dX2`` at fixed (P, T).
    :ivar Vppp: ``d3V/dX3`` at fixed (P, T).
    """

    V: num
    beta: num
    fVV: num
    fVX: num
    fVXX: num
    fVXXX: num
    fVVX: num
    fVVXX: num
    fVVVX: num
    Vp: num
    Vpp: num
    Vppp: num


@dataclass(frozen=True)
class _XFamily:
    """The pure ``X``-partials of ``F`` at one state.

    Each carries the ideal mixing-entropy divergence at the ends of the
    composition axis (through :func:`_mix_pp`, :func:`_mix_ppp`,
    :func:`_mix_pppp`) and so must only be built once the caller has already
    ruled out ``X == 0`` and ``X == 1``.

    :ivar fXX: ``d2F/dX2``.
    :ivar fXXX: ``d3F/dX3``.
    :ivar fXXXX: ``d4F/dX4``.
    """

    fXX: num
    fXXX: num
    fXXXX: num


class vdw_one_fluid_phase(phase):
    """Binary fluid on the van der Waals one-fluid mixing rule.

    Every thermodynamic property is derived from a single molar Helmholtz
    free energy in its own natural variables,

    .. math::
        F(T, V, X) = -RT\\left[\\ln\\!\\big(C\\,T^{3/2}(V - b(X))\\big) + 1\\right]
        - \\frac{a(X)}{V} + RT\\big[X \\ln X + (1-X)\\ln(1-X)\\big],

    with the van der Waals one-fluid mixing rules on the attraction and
    excluded-volume parameters,

    .. math::
        a(X) = X^2 a_1 + 2X(1-X)\\,a_{12} + (1-X)^2 a_2, \\qquad
        a_{12} = (1 - k_{12})\\sqrt{a_1 a_2}, \\qquad
        b(X) = X b_1 + (1-X) b_2,

    where ``X`` is the mole fraction of :attr:`component1` -- so ``a(1) =
    a_1``, ``b(1) = b_1`` -- the opposite labelling convention from the one
    in the free-energy derivation this class implements, which counts ``x``
    as the mole fraction of the *second* species; the mixing rule above is
    that derivation's with the substitution ``x -> 1 - X`` already carried
    out, so it agrees with :meth:`V`, :meth:`dV_dX`, ... at ``X = 0`` and
    ``X = 1`` the same way :class:`~model.thermo.phase.binary_phase.binary_phase`
    does.

    Every other property -- pressure, entropy, internal energy, enthalpy,
    Gibbs energy, and every composition and volume derivative the ``phase``
    interface asks for -- is an exact analytic derivative of ``F`` above, not
    an independent empirical expression: :meth:`G`, :meth:`S` and
    :meth:`Cp` come from Legendre transforms and further differentiation of
    the same closed form, never from :attr:`component1.mu`,
    :attr:`component2.mu` or either endmember's ``Cp_model``. Both endmembers
    are required to carry a :class:`~model.thermo.eos.van_der_waals.VanDerWaals`
    equation of state, whose own ``a`` and ``b`` parameters feed the mixing
    rule; their heat-capacity models and reference enthalpy/entropy go
    unused, since ``F`` fixes the ideal-gas-like heat capacity (``Cv =
    3R/2``) and the absolute energy/entropy scale by itself.

    That scale is set by the single constant ``C`` above (the notebook this
    is drawn from calls it ``kQ / NA``, the ratio of the translational
    quantum-concentration prefactor to Avogadro's number): it never
    multiplies a derivative of order 1 or higher in ``V``, ``T`` or ``X``, so
    every pressure, spinodal, common tangent and stability calculation this
    project performs is exactly independent of it. It matters only for the
    *absolute* value of ``F``, ``G``, ``S``, ``U`` and ``H``, which is why
    :attr:`kq_over_NA` defaults to ``1.0`` rather than to a value calibrated
    against either endmember's own reference state: **the Gibbs energy this
    class returns is on its own private absolute scale and is not
    comparable, in a common-tangent sense, to a**
    :class:`~model.thermo.phase.binary_phase.binary_phase` **or any other
    phase whose reference state comes from H0/S0/Cp_model.** Comparing two
    instances of *this* class against one another is fine, since they share
    the convention.

    :ivar component1: First endmember; its equation of state must be
        :class:`~model.thermo.eos.van_der_waals.VanDerWaals`.
    :ivar component2: Second endmember; likewise.
    :ivar k12: Binary interaction parameter entering ``a12``, dimensionless.
    :ivar kq_over_NA: The calibration constant ``C`` above, in units that
        make ``C T^{3/2} (V - b)`` dimensionless (SI throughout, so K^-3/2
        mol/m^3); see the class docstring for why ``1.0`` is a defensible
        default.
    :ivar name: Display name for the phase, e.g. on a diagram legend.
    :ivar root: Which volume root the potentials are evaluated on wherever
        the mixture cubic has more than one. ``"vapour"`` (the default) is
        always the largest root. ``"stable"`` is whichever of the liquid and
        vapour roots has the lower Gibbs energy, so :meth:`G` is the Gibbs
        energy of the homogeneous fluid at (X, P, T) -- the minimum of
        ``F + PV`` over every mechanically stable volume -- and the phase
        describes liquid, vapour and supercritical fluid at once, with no
        identity to assign to any of them. Vapour-liquid equilibrium is then
        a self-tangent of this one phase: across a *kink*, where the stable
        root switches from liquid-like to vapour-like at fixed (P, T) (see
        :meth:`canyons`), or across a smooth concave dip near the critical
        line, where the root surface is a single continuous sheet.

        The vapour root alone is not a phase in that sense: where the root
        curve in the (X, V) plane is Z-shaped -- the mixture liquid-like at
        one end of the axis and vapour-like at the other -- the largest root
        jumps from one piece of the curve to the other at a fold, and ``G``
        on it is discontinuous there.

        ``"liquid"`` is the smallest root, and exists only where the mixture
        cubic has three. It is one of the two sheets :meth:`branches` returns
        for a stable-root phase -- used to find where they cross at a pure
        endmember -- and not a phase to put in a system: every potential
        raises ValueError wherever the liquid root does not exist, and
        :meth:`canyons` refuses it outright.
    """

    component1: component
    component2: component
    k12: num
    kq_over_NA: num
    name: str
    root: root

    def __init__(self, component1: component, component2: component,
                 k12: num = 0.0, kq_over_NA: num = 1.0, name: str = "",
                 root: root = "vapour"):
        """Initialize a van der Waals one-fluid binary phase.

        :param component1: First endmember; ``X`` counts this one.
        :type component1: component
        :param component2: Second endmember.
        :type component2: component
        :param k12: Binary interaction parameter (default: 0.0, giving the
            geometric-mean combining rule ``a12 = sqrt(a1 a2)``).
        :type k12: num
        :param kq_over_NA: Absolute-scale calibration constant; see the class
            docstring. Defaults to 1.0.
        :type kq_over_NA: num
        :param name: Display name for the phase (default: "", unnamed).
        :type name: str
        :param root: Which volume root the potentials are evaluated on:
            "vapour" (default), "stable", or "liquid"; see :attr:`root`.
        :type root: root
        :raises TypeError: If either component's equation of state is not
            :class:`~model.thermo.eos.van_der_waals.VanDerWaals`.
        :raises ValueError: If ``root`` is not "vapour", "liquid" or "stable".
        """
        if root not in ("vapour", "liquid", "stable"):
            raise ValueError(
                f'root must be "vapour", "liquid" or "stable"; got {root!r}.')
        eos1 = component1.equation_of_state
        eos2 = component2.equation_of_state
        if not isinstance(eos1, VanDerWaals):
            raise TypeError(
                "vdw_one_fluid_phase requires component1's equation of state "
                f"to be VanDerWaals; got {type(eos1).__name__}.")
        if not isinstance(eos2, VanDerWaals):
            raise TypeError(
                "vdw_one_fluid_phase requires component2's equation of state "
                f"to be VanDerWaals; got {type(eos2).__name__}.")

        self.component1 = component1
        self.component2 = component2
        self.k12 = k12
        self.kq_over_NA = kq_over_NA
        self.name = name
        self.root = root
        self._canyon_cache: Optional[tuple[float, float, list[tuple[float, float]]]] = None

        self._a1, self._b1 = eos1.a, eos1.b
        self._a2, self._b2 = eos2.a, eos2.b
        self._a12 = (1.0 - k12) * np.sqrt(self._a1 * self._a2)
        # b(X) is linear and a(X) quadratic in X, so b'(X) and a''(X) are
        # themselves constants of the phase, computed once here rather than
        # on every call.
        self._bd = self._b1 - self._b2
        self._a2d = 2.0 * (self._a1 + self._a2 - 2.0 * self._a12)

    # -----------------------------------------------------------------
    # The van der Waals one-fluid mixing rule
    # -----------------------------------------------------------------

    def _a(self, X: num) -> num:
        """Mixture attraction parameter ``a(X)``, in Pa*m^6/mol^2."""
        return X**2 * self._a1 + 2.0 * X * (1.0 - X) * self._a12 + (1.0 - X)**2 * self._a2

    def _b(self, X: num) -> num:
        """Mixture excluded volume ``b(X)``, in m^3/mol."""
        return X * self._b1 + (1.0 - X) * self._b2

    def _ap(self, X: num) -> num:
        """``da/dX``, in Pa*m^6/mol^2."""
        return (2.0 * X * self._a1 + 2.0 * (1.0 - 2.0 * X) * self._a12
                - 2.0 * (1.0 - X) * self._a2)

    def _eos_at(self, X: num) -> VanDerWaals:
        """The pure van der Waals equation of state the mixture reduces to at ``X``.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :return: A :class:`~model.thermo.eos.van_der_waals.VanDerWaals`
                 instance with the mixture's ``a(X)``, ``b(X)``.
        :rtype: VanDerWaals
        """
        return VanDerWaals(self._a(X), self._b(X))

    # -----------------------------------------------------------------
    # F, G, V, S, Cp -- all read off the primitive free energy directly
    # -----------------------------------------------------------------

    def _f(self, T: num, V: num, X: num) -> num:
        """The primitive molar Helmholtz free energy ``F(T, V, X)``.

        :param T: Temperature in K.
        :type T: num
        :param V: Molar volume in m^3/mol.
        :type V: num
        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :return: Molar Helmholtz free energy in J/mol.
        :rtype: num
        :raises ValueError: If ``V`` does not exceed the mixture excluded
                            volume ``b(X)``.
        """
        beta = V - self._b(X)
        if beta <= 0.0:
            raise ValueError(
                f"Molar volume must exceed the mixture excluded volume "
                f"b(X)={self._b(X)}; got V={V} at X={X}.")
        return (-R * T * (np.log(self.kq_over_NA * T**1.5 * beta) + 1.0)
                - self._a(X) / V + R * T * _mix_entropy(X))

    def F(self, T: num, V: num, X: num, branch: branch = "vapour") -> num:
        """Compute molar Helmholtz free energy directly from the primitive.

        Overrides :meth:`phase.F`. The base-class implementation inverts
        :meth:`V` numerically for a pressure and evaluates :meth:`G` there,
        which is only exact where the phase has one volume per pressure and
        tracks a single branch even below the critical temperature (see
        :mod:`model.thermo.volumetric`). ``F`` is this model's *primitive*,
        so no inversion is needed at all: this returns :meth:`_f` directly,
        exact on every volume -- including the unstable branch between a
        liquid and a vapour root, which the base-class version cannot reach.

        :mod:`model.thermo.volumetric`'s ``helmholtz_volumetric`` and
        ``maxwell_pressure`` do not apply to this phase and must not be used
        with it: both assume ideal volume mixing (``V = X V1(P) + (1-X)
        V2(P)``, each endmember's own pressure integral), which is exactly
        the assumption this one-fluid mixture replaces with a single mixture
        cubic. They will run without error and return a plausible wrong
        number. This override is what makes them unnecessary for this class
        in the first place: use this method directly on whichever branch is
        wanted, sub-critical or not.

        :param T: Temperature in K.
        :type T: num
        :param V: Molar volume in m^3/mol.
        :type V: num
        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param branch: Unused; accepted only to keep the base class's
            signature, since this closed form needs no branch disambiguation
            -- ``V`` is given directly rather than inferred from a pressure.
        :type branch: branch
        :return: Molar Helmholtz free energy in J/mol.
        :rtype: num
        :raises ValueError: If X is outside [0, 1], or V does not exceed the
                            mixture excluded volume.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        return self._f(T, V, X)

    def V(self, X: num, P: num, T: num, branch: Optional[branch] = None) -> num:
        """Compute molar volume of the mixture.

        The mixture obeys the ordinary (single-fluid) van der Waals equation
        of state with the mixing rule's ``a(X)``, ``b(X)``, so this defers to
        :class:`~model.thermo.eos.van_der_waals.VanDerWaals`'s exact cubic
        root finder rather than a numerical scan.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param branch: Which volume root to report; see
            :data:`model.thermo.phase.phase.branch`. Defaults to the phase's
            own :attr:`root`.
        :type branch: Optional[branch]
        :return: Molar volume in m^3/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1, or if no such volume exists.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        return self._eos_at(X).V(P, T, branch=self.root if branch is None else branch)

    def G(self, X: num, P: num, T: num) -> num:
        """Compute molar Gibbs free energy, ``F(T, V, X) + P V`` at ``V = V(X,P,T)``.

        Always evaluated on the phase's own :attr:`root`; the interface
        gives ``G`` no branch argument to select another.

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
        Vv = self.V(X, P, T)
        return self._f(T, Vv, X) + P * Vv

    def S(self, X: num, P: num, T: num) -> num:
        """Compute molar entropy, ``-(dF/dT)_{V,X}`` at ``V = V(X,P,T)``.

        Equal to ``-(dG/dT)_{P,X}`` for the ``G`` this class returns: since
        ``V(X, P, T)`` is defined by ``P = -(dF/dV)_{T,X}``, the volume
        dependence drops out of the total ``T``-derivative of
        ``F(T, V(X,P,T), X) + P V(X,P,T)`` and only the partial one survives.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Molar entropy in J/(mol*K).
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        Vv = self.V(X, P, T)
        beta = Vv - self._b(X)
        return (R * np.log(self.kq_over_NA * T**1.5 * beta) + 2.5 * R
                - R * _mix_entropy(X))

    def Cp(self, X: num, T: num) -> num:
        """Compute isobaric molar heat capacity at :attr:`component1`'s reference pressure.

        The abstract interface gives ``Cp`` no pressure argument, but this
        model's heat capacity is genuinely pressure-dependent -- unlike an
        endmember's ``Cp_model``, which is fit at one reference pressure and
        assumed constant with it, ``Cp - Cv`` here is the real-gas departure
        ``T (dP/dT)_V^2 / (-(dP/dV)_T)``, evaluated where ``Cv = 3R/2`` is
        exact from ``F``'s translational term. This evaluates it at
        :attr:`component1`'s reference pressure ``P0``, the same reference
        state :func:`model.thermo.volumetric.helmholtz_volumetric` defaults
        to, and is the closed-form second temperature derivative of
        :meth:`G` there: ``Cp = -T (d2G/dT2)_{P=P0,X}``.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param T: Temperature in K.
        :type T: num
        :return: Molar heat capacity in J/(mol*K), at ``P = component1.P0``.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        P_ref = self.component1.P0
        Vv = self.V(X, P_ref, T)
        beta = Vv - self._b(X)
        fVV = R * T / beta**2 - 2.0 * self._a(X) / Vv**3
        fVT = -R / beta
        return 1.5 * R + T * fVT**2 / fVV

    # -----------------------------------------------------------------
    # Shared partial-derivative bundles
    # -----------------------------------------------------------------

    def _v_family(self, X: num, P: num, T: num, branch: Optional[branch] = None) -> _VFamily:
        """Assemble the ``V``-partials of ``F`` and the implicit derivatives of ``V(X)``.

        Every quantity here is smooth across the whole composition axis (see
        :class:`_VFamily`), so this may be called at ``X = 0`` or ``X = 1``
        without guarding.

        The implicit derivatives follow from differentiating the defining
        relation ``(dF/dV)(T, V(X), X) + P = 0`` totally with respect to
        ``X``, once for each order; the recursion is Faa di Bruno's formula
        for a two-variable composition and was checked against high-precision
        finite differences of the exact cubic-root ``V(X)`` before being
        written down.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param branch: Which volume root to follow; see
            :data:`model.thermo.phase.phase.branch`. Defaults to the phase's
            own :attr:`root`.
        :type branch: Optional[branch]
        :return: The ``V``-partial bundle.
        :rtype: _VFamily
        """
        Vv = self.V(X, P, T, branch=branch)
        beta = Vv - self._b(X)
        a, ap, a2d, bd = self._a(X), self._ap(X), self._a2d, self._bd
        RT = R * T

        fVV_a, fVV_b = RT / beta**2, 2.0 * a / Vv**3
        fVV = fVV_a - fVV_b
        # fVV is F_VV = (dP/dV)_{T,X} on this branch (up to sign), so its
        # true zero is the exact mechanical (volume) spinodal of the pure
        # fluid a(X), b(X) reduces to at this composition: a genuine
        # physical degeneracy, not an input error, reachable because this
        # construction sweeps X at fixed (P, T) through compositions whose
        # own pseudo-critical temperature straddles T (see the class
        # docstring). There, fVV_a and fVV_b are equal in exact arithmetic
        # but their float64 difference is not reliably 0.0 -- measured
        # directly, the residual a subtraction like this leaves at the true
        # crossing is about one ULP relative to the terms themselves, and
        # whether that residual happens to land on exactly 0.0 or merely
        # near it is a coincidence of the particular a, b in play (see
        # config.FVV_CANCELLATION_ULPS). Below that many ULPs, fVV carries
        # no reliable sign or magnitude, so it -- and everything computed
        # from it -- is treated as unevaluable and raises, exactly as an EOS
        # with no real volume root does, rather than letting a division
        # by a near-zero (or exactly zero) float silently produce a
        # finite-but-meaningless result, +-inf (outside a warnings-as-errors
        # run), or an uncaught RuntimeWarning (under this project's
        # `error::RuntimeWarning` pytest policy, since RuntimeWarning is not
        # an ArithmeticError/ValueError the existing
        # `except (ArithmeticError, ValueError)` callers -- `_spinodal_roots`,
        # `intersection_with`, and `critical._stationary_minima` -- already
        # expect to catch and skip).
        if abs(fVV) <= _FVV_CANCELLATION_RTOL * max(
                abs(fVV_a), abs(fVV_b)):
            raise ValueError(
                f"The {self.root if branch is None else branch} branch is at "
                f"its own mechanical spinodal "
                f"(dP/dV = 0) at X={X}, P={P}, T={T}, to within floating-"
                "point cancellation: composition derivatives of V (and "
                "G_XX) are unreliable there.")
        fVVV = -2.0 * RT / beta**3 + 6.0 * a / Vv**4
        fVVVV = 6.0 * RT / beta**4 - 24.0 * a / Vv**5

        fVX = -RT * bd / beta**2 + ap / Vv**2
        fVXX = -2.0 * RT * bd**2 / beta**3 + a2d / Vv**2
        fVXXX = -6.0 * RT * bd**3 / beta**4

        fVVX = 2.0 * RT * bd / beta**3 - 2.0 * ap / Vv**3
        fVVXX = 6.0 * RT * bd**2 / beta**4 - 2.0 * a2d / Vv**3
        fVVVX = -6.0 * RT * bd / beta**4 + 6.0 * ap / Vv**4

        Vp = -fVX / fVV
        Vpp = -(fVVV * Vp**2 + 2.0 * fVVX * Vp + fVXX) / fVV
        Vppp = -(fVVVV * Vp**3 + 3.0 * fVVVX * Vp**2 + 3.0 * fVVV * Vp * Vpp
                  + 3.0 * fVVX * Vpp + 3.0 * fVVXX * Vp + fVXXX) / fVV

        return _VFamily(V=Vv, beta=beta, fVV=fVV, fVX=fVX, fVXX=fVXX,
                        fVXXX=fVXXX, fVVX=fVVX, fVVXX=fVVXX, fVVVX=fVVVX,
                        Vp=Vp, Vpp=Vpp, Vppp=Vppp)

    def _x_family(self, X: num, T: num, Vv: num, beta: num) -> _XFamily:
        """Assemble the pure ``X``-partials of ``F``.

        Carries the ideal-mixing-entropy divergence at the ends of the
        composition axis; callers must rule out ``X == 0`` and ``X == 1``
        before calling this (see :class:`_XFamily`).

        :param X: Mole fraction of component 1 in (0, 1).
        :type X: num
        :param T: Temperature in K.
        :type T: num
        :param Vv: Molar volume at the state in question, in m^3/mol.
        :type Vv: num
        :param beta: ``V - b(X)`` at the state in question, in m^3/mol.
        :type beta: num
        :return: The ``X``-partial bundle.
        :rtype: _XFamily
        """
        bd, a2d = self._bd, self._a2d
        RT = R * T
        fXX = RT * bd**2 / beta**2 - a2d / Vv + RT * _mix_pp(X)
        fXXX = 2.0 * RT * bd**3 / beta**3 + RT * _mix_ppp(X)
        fXXXX = 6.0 * RT * bd**4 / beta**4 + RT * _mix_pppp(X)
        return _XFamily(fXX=fXX, fXXX=fXXX, fXXXX=fXXXX)

    # -----------------------------------------------------------------
    # Composition derivatives of V
    # -----------------------------------------------------------------

    def dV_dX(self, X: num, P: num, T: num, branch: Optional[branch] = None) -> num:
        """Compute the composition derivative of the molar volume.

        Implicit-function derivative of the mixture's own pressure equation
        ``P = -(dF/dV)(T, V(X), X)``, held fixed in ``X``; see
        :meth:`_v_family`.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param branch: Which volume root to follow; see
            :data:`model.thermo.phase.phase.branch`. Defaults to the phase's
            own :attr:`root`.
        :type branch: Optional[branch]
        :return: ``dV/dX`` in m^3/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        return self._v_family(X, P, T, branch=branch).Vp

    def d2V_dX2(self, X: num, P: num, T: num, branch: Optional[branch] = None) -> num:
        """Compute the second composition derivative of the molar volume.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param branch: Which volume root to follow; see
            :data:`model.thermo.phase.phase.branch`. Defaults to the phase's
            own :attr:`root`.
        :type branch: Optional[branch]
        :return: ``d2V/dX2`` in m^3/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        return self._v_family(X, P, T, branch=branch).Vpp

    def d3V_dX3(self, X: num, P: num, T: num, branch: Optional[branch] = None) -> num:
        """Compute the third composition derivative of the molar volume.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param branch: Which volume root to follow; see
            :data:`model.thermo.phase.phase.branch`. Defaults to the phase's
            own :attr:`root`.
        :type branch: Optional[branch]
        :return: ``d3V/dX3`` in m^3/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        return self._v_family(X, P, T, branch=branch).Vppp

    # -----------------------------------------------------------------
    # Composition derivatives of G
    # -----------------------------------------------------------------

    def dG(self, X: num, P: num, T: num) -> num:
        """Compute first derivative of Gibbs free energy with respect to composition.

        Equal to ``(dF/dX)_{T,V}`` evaluated at ``V = V(X,P,T)`` -- the
        envelope theorem applied to ``G = F + PV`` with ``V`` chosen so that
        ``dF/dV = -P``, which makes the ``dV/dX`` contribution vanish
        identically and leaves only ``F``'s own composition partial:

        .. math::
            \\frac{dG}{dX} = \\frac{RT\\,b'(X)}{V - b(X)} - \\frac{a'(X)}{V}
            + RT \\ln\\frac{X}{1-X}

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
        Vv = self.V(X, P, T)
        beta = Vv - self._b(X)
        return R * T * self._bd / beta - self._ap(X) / Vv + R * T * _mix_prime(X)

    def d2G(self, X: num, P: num, T: num) -> num:
        """Compute second derivative of Gibbs free energy with respect to composition.

        The Schur complement of the Beegle-Modell-Reid/Heidemann-Khalil
        stability Hessian of ``F`` in ``(V, X)`` at fixed ``T``:
        ``G_XX = F_XX - F_VX^2 / F_VV = det(H) / F_VV``. Its zero locus is
        exactly the mixture spinodal (see :meth:`_spinodal_roots`).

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
        if X == 0.0 or X == 1.0:
            # The ideal mixing-entropy term RT/(X(1-X)) dominates every other,
            # finite contribution here and diverges to +inf from both sides.
            return np.inf
        v = self._v_family(X, P, T)
        x = self._x_family(X, T, v.V, v.beta)
        return x.fXX - v.fVX**2 / v.fVV

    def d3G(self, X: num, P: num, T: num) -> num:
        """Compute the third composition derivative of the Gibbs free energy.

        Differentiates :meth:`d2G` totally in ``X``, carrying the ``dV/dX``
        dependence :meth:`_v_family` provides.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: ``d3G/dX3`` in J/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 0.0:
            return -np.inf
        if X == 1.0:
            return np.inf
        v = self._v_family(X, P, T)
        x = self._x_family(X, T, v.V, v.beta)
        return (v.fVVX * v.Vp**2 + 2.0 * v.fVXX * v.Vp + v.fVX * v.Vpp
                + x.fXXX)

    def d4G(self, X: num, P: num, T: num) -> num:
        """Compute the fourth composition derivative of the Gibbs free energy.

        Differentiates :meth:`d3G` totally in ``X`` once more.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: ``d4G/dX4`` in J/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 0.0 or X == 1.0:
            return np.inf
        v = self._v_family(X, P, T)
        x = self._x_family(X, T, v.V, v.beta)
        return (v.fVVVX * v.Vp**3 + 3.0 * v.fVVXX * v.Vp**2
                + 3.0 * v.fVVX * v.Vp * v.Vpp + 3.0 * v.fVXX * v.Vpp
                + 3.0 * v.fVXXX * v.Vp + v.fVX * v.Vppp + x.fXXXX)

    # -----------------------------------------------------------------
    # Composition derivatives of S, and the mixing-only Gibbs curve
    # -----------------------------------------------------------------

    def dG_mixed(self, X: num, P: num, T: num) -> num:
        """Compute composition derivative of the mixing-only Gibbs energy.

        Model-independent: ``G_mixed(X) = G(X) - [X G(1) + (1-X) G(0)]``
        removes the endmembers' own tilt (a straight line through
        ``G(0, P, T)`` and ``G(1, P, T)``) without assuming anything about
        the formalism ``G`` was built from, so ``dG_mixed = dG - [G(1) -
        G(0)]``.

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
        tilt = self.G(1.0, P, T) - self.G(0.0, P, T)
        return self.dG(X, P, T) - tilt

    def dS_dX(self, X: num, P: num, T: num) -> num:
        """Compute the composition derivative of the molar entropy.

        ``S(X) = -(dF/dT)(T, V(X), X)`` along the same implicit ``V(X)``
        :meth:`dG` uses, so its total ``X``-derivative picks up a ``dV/dX``
        contribution that :meth:`dG` does not:

        .. math::
            \\frac{dS}{dX} = R\\,\\frac{V'(X) - b'(X)}{V - b(X)}
            - R \\ln\\frac{X}{1-X}

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Composition derivative of the molar entropy in J/(mol*K).
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 0.0:
            return np.inf
        if X == 1.0:
            return -np.inf
        v = self._v_family(X, P, T)
        return R * (v.Vp - self._bd) / v.beta - R * _mix_prime(X)

    def d2S_dX2(self, X: num, P: num, T: num) -> num:
        """Compute the second composition derivative of the molar entropy.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: ``d2S/dX2`` in J/(mol*K).
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 0.0 or X == 1.0:
            return -np.inf
        v = self._v_family(X, P, T)
        return (R * (v.Vpp / v.beta - (v.Vp - self._bd)**2 / v.beta**2)
                - R * _mix_pp(X))

    def d3S_dX3(self, X: num, P: num, T: num) -> num:
        """Compute the third composition derivative of the molar entropy.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: ``d3S/dX3`` in J/(mol*K).
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        if X > 1 or X < 0:
            raise ValueError(f"X out of range: got {X}")
        if X == 0.0:
            return np.inf
        if X == 1.0:
            return -np.inf
        v = self._v_family(X, P, T)
        bd, beta, Vp, Vpp, Vppp = self._bd, v.beta, v.Vp, v.Vpp, v.Vppp
        return (R * (Vppp / beta - 3.0 * Vpp * (Vp - bd) / beta**2
                     + 2.0 * (Vp - bd)**3 / beta**3)
                - R * _mix_ppp(X))

    # -----------------------------------------------------------------
    # Chemical potentials
    # -----------------------------------------------------------------

    def mu1(self, X: num, P: num, T: num) -> num:
        """Compute chemical potential of component 1 in the phase.

        ``mu1 = G + (1-X) dG/dX``, the standard partial-molar construction
        from a molar Gibbs energy and its composition derivative -- the same
        identity :meth:`~model.thermo.phase.phase.phase.dmu_dP` and
        :meth:`~model.thermo.phase.phase.phase.dmu_dT` use for volume and
        entropy. Evaluated at the exact endpoint values rather than the limit
        of that formula at ``X = 1``, where it is ``0 * inf``.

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
        if X == 1.0:
            return self.G(1.0, P, T)
        if X == 0.0:
            return -np.inf
        return self.G(X, P, T) + (1.0 - X) * self.dG(X, P, T)

    def mu2(self, X: num, P: num, T: num) -> num:
        """Compute chemical potential of component 2 in the phase.

        ``mu2 = G - X dG/dX``, the mirror image of :meth:`mu1`.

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
        if X == 0.0:
            return self.G(0.0, P, T)
        if X == 1.0:
            return -np.inf
        return self.G(X, P, T) - X * self.dG(X, P, T)

    # -----------------------------------------------------------------
    # Miscibility gap: spinodal, canyons, minima
    # -----------------------------------------------------------------

    def _volume_roots_grid(self, X: NDArray[np.float64], P: num, T: num
                           ) -> tuple[NDArray[np.float64], NDArray[np.float64],
                                      NDArray[np.int_], NDArray[np.float64],
                                      NDArray[np.float64]]:
        """Solve the mixture's volume cubic at every composition of an array.

        The array form of ``self._eos_at(X)._volume_roots_scalar(P, T)``:
        the same coefficients, solved by
        :func:`~model.thermo.eos.cubic.real_cubic_roots_vec` and filtered to
        the roots above ``b(X)`` by
        :func:`~model.thermo.eos.cubic.roots_above_vec`.

        :param X: Mole fractions of component 1.
        :type X: NDArray[np.float64]
        :param P: Pressure in Pa, positive.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: ``(a, b, m, V_lo, V_hi)``: the mixing-rule parameters at each
            ``X``, the number of roots above ``b``, and the lowest and highest
            of them in m^3/mol (``nan`` where there are none).
        :rtype: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int_],
            NDArray[np.float64], NDArray[np.float64]]
        """
        a, b = self._a(X), self._b(X)
        n, r0, r1, r2 = real_cubic_roots_vec(-(b + R * T / P), a / P, -a * b / P, _IMAG_TOL)
        m, V_lo, _, V_hi = roots_above_vec(n, r0, r1, r2, b)
        return a, b, m, V_lo, V_hi

    @staticmethod
    def _maxwell_gap_grid(a: NDArray[np.float64], b: NDArray[np.float64],
                          V_liq: NDArray[np.float64], V_vap: NDArray[np.float64],
                          P: num, T: num) -> NDArray[np.float64]:
        """Gibbs energy of the vapour root less that of the liquid root, elementwise.

        ``-PdVint(V_liq -> V_vap) + P (V_vap - V_liq)``, with
        :meth:`~model.thermo.eos.van_der_waals.VanDerWaals.PdVint` written
        out: the Maxwell comparison
        :func:`~model.thermo.eos.eos._select_branch_scalar` makes for the
        ``"stable"`` branch, and the quantity whose zeros :meth:`_kinks` finds.
        Negative favours the vapour root. Callers suppress floating-point
        warnings for elements without two distinct roots.

        :param a: Mixture attraction parameter at each composition.
        :type a: NDArray[np.float64]
        :param b: Mixture excluded volume at each composition.
        :type b: NDArray[np.float64]
        :param V_liq: Liquid (lowest) volume root, m^3/mol.
        :type V_liq: NDArray[np.float64]
        :param V_vap: Vapour (highest) volume root, m^3/mol.
        :type V_vap: NDArray[np.float64]
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: ``G_vap - G_liq`` in J/mol.
        :rtype: NDArray[np.float64]
        """
        PdV = R * T * np.log((V_vap - b) / (V_liq - b)) + a * (1.0 / V_vap - 1.0 / V_liq)
        return -PdV + P * (V_vap - V_liq)

    def _d2G_grid(self, X: NDArray[np.float64], P: num, T: num,
                  branch: Optional[branch] = None) -> NDArray[np.float64]:
        """Evaluate :meth:`d2G` at every composition of an array in one pass.

        The same Schur complement ``F_XX - F_VX^2 / F_VV`` as :meth:`d2G`,
        on the same volume root, but with the mixing rule, the volume cubic
        (:func:`~model.thermo.eos.cubic.real_cubic_roots_vec`) and the
        partials evaluated as arrays rather than once per composition: a scan
        of a few hundred points then costs about as much as a handful of
        scalar calls. Only the second-order partials are assembled; the
        third-order terms :meth:`_v_family` also builds are not needed here.

        Where the scalar :meth:`d2G` would raise -- no volume root above
        ``b(X)`` on the requested branch, or ``F_VV`` lost to cancellation at
        the branch's own mechanical spinodal (see :meth:`_v_family`) -- the
        entry is ``nan`` instead, and so is any entry that is not finite.

        :param X: Mole fractions of component 1, strictly inside (0, 1).
        :type X: NDArray[np.float64]
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param branch: Which volume root to follow: "vapour", "liquid" or
            "stable". Defaults to the phase's own :attr:`root`.
        :type branch: Optional[branch]
        :return: ``d2G/dX2`` in J/mol at each ``X``, ``nan`` where unevaluable.
        :rtype: NDArray[np.float64]
        :raises ValueError: If any ``X`` is outside (0, 1), ``P`` is not
            positive, or ``branch`` is not one of the three above.
        """
        X = np.asarray(X, dtype=float)
        if np.any((X <= 0.0) | (X >= 1.0)):
            raise ValueError("_d2G_grid needs every X strictly inside (0, 1).")
        if P <= 0:
            raise ValueError(f"Pressure must be positive; got P={P}")
        branch = self.root if branch is None else branch
        if branch not in ("vapour", "liquid", "stable"):
            raise ValueError(
                f'branch must be "vapour", "liquid" or "stable"; got {branch!r}.')
        RT = R * T
        a, b, m, V_lo, V_hi = self._volume_roots_grid(X, P, T)
        ap = self._ap(X)
        with np.errstate(all="ignore"):
            if branch == "vapour":
                Vv = V_hi
            elif branch == "liquid":
                Vv = np.where(m >= 3, V_lo, np.nan)
            else:
                dG = self._maxwell_gap_grid(a, b, V_lo, V_hi, P, T)
                Vv = np.where(m == 1, V_lo, np.where(dG < 0.0, V_hi, V_lo))
            beta = Vv - b
            fVV_a, fVV_b = RT / beta**2, 2.0 * a / Vv**3
            fVV = fVV_a - fVV_b
            fVX = -RT * self._bd / beta**2 + ap / Vv**2
            fXX = RT * self._bd**2 / beta**2 - self._a2d / Vv + RT * _mix_pp(X)
            d2G = fXX - fVX**2 / fVV
        cancelled = np.abs(fVV) <= _FVV_CANCELLATION_RTOL * np.maximum(np.abs(fVV_a), np.abs(fVV_b))
        return np.where(cancelled | ~np.isfinite(d2G), np.nan, d2G)

    def _spinodal_roots(self, P: num, T: num, X_lo: float = 0.0,
                        X_hi: float = 1.0) -> list[float]:
        """Find every composition where ``d2G`` changes sign.

        Scans a grid across (0, 1) rather than solving a closed-form
        condition, because unlike :class:`~model.thermo.phase.binary_phase.binary_phase`'s
        regular-solution quadratic, ``d2G`` here has no closed form in ``X``
        alone -- it depends on the implicit ``V(X, P, T)``. The grid is
        evaluated in one vectorised pass (:meth:`_d2G_grid`), and each sign
        change found on it is refined with Brent's method on the scalar
        :meth:`d2G`. A grid point where ``d2G`` cannot be evaluated (no cubic
        root at that composition) is skipped rather than failing the whole
        scan, matching :meth:`intersection_with` and
        :func:`~model.thermo.eos.eos.eos.volume_roots`.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param X_lo: Lower end of the composition interval to scan (default
            0); :meth:`canyons` scans each smooth piece between two kinks
            separately, since ``d2G`` jumps across a kink.
        :type X_lo: float
        :param X_hi: Upper end of the interval (default 1).
        :type X_hi: float
        :return: Ascending compositions in (X_lo, X_hi) where ``d2G`` vanishes.
        :rtype: list[float]
        """
        grid = np.linspace(max(X_lo, _EPS), min(X_hi, 1.0 - _EPS),
                           _SPINODAL_SCAN_POINTS)
        values = self._d2G_grid(grid, P, T)

        def safe_d2G(X: float) -> float:
            return self.d2G(X, P, T)

        roots: list[float] = []
        fa_all, fb_all = values[:-1], values[1:]
        cells = (fa_all * fb_all < 0.0) | ((fa_all == 0.0) & ~np.isnan(fb_all))
        for k in np.flatnonzero(cells):
            a, b, fa = float(grid[k]), float(grid[k + 1]), values[k]
            if fa == 0.0:
                roots.append(a)
                continue
            # Brent explores interior points of (a, b) the grid scan
            # above never evaluated, and one of those can land close
            # enough to the vapour branch's own mechanical spinodal to
            # raise (see _v_family's fVV guard) even though both
            # endpoints evaluated cleanly. That interior point is exactly
            # as unevaluable as a grid point that raised, so it is
            # skipped the same way rather than left to crash the caller.
            try:
                roots.append(brentq(safe_d2G, a, b))
            except (ArithmeticError, ValueError):
                continue
        return roots

    def inflection_point_1(self, P: num, T: num) -> Optional[num]:
        """Compute composition of the lower spinodal point.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Upper end of the lowest canyon (see :meth:`canyons`) -- the
                 lower spinodal, or the lowest kink of a :attr:`root`
                 ``"stable"`` phase -- or None if the phase has one canyon.
        :rtype: Optional[num]
        """
        canyons = self.canyons(P, T)
        return canyons[0][1] if len(canyons) > 1 else None

    def inflection_point_2(self, P: num, T: num) -> Optional[num]:
        """Compute composition of the upper spinodal point.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Lower end of the highest canyon (see :meth:`canyons`), or
                 None if the phase has one canyon.
        :rtype: Optional[num]
        """
        canyons = self.canyons(P, T)
        return canyons[-1][0] if len(canyons) > 1 else None

    def is_one_canyon(self, P: num, T: num) -> bool:
        """Check whether the phase has a single Gibbs energy minimum.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: True if a single canyon exists.
        :rtype: bool
        """
        return len(self.canyons(P, T)) <= 1

    def canyons(self, P: num, T: num) -> list[tuple[float, float]]:
        """List the composition intervals on which the Gibbs curve is smooth and convex.

        Overrides :meth:`~model.thermo.phase.phase.phase.canyons`. On the
        vapour root this is :meth:`_canyons`, the outer pair cut out by the
        spinodal. On the stable root the axis is first cut at every kink
        (:meth:`_kinks`), where ``G`` is the minimum of two smooth branches
        and so has a concave corner; each smooth piece between kinks is then
        scanned for spinodals of its own, and its convex stretches are the
        canyons.

        Memoised for the most recent (P, T): the seed rules of
        :mod:`model.solvers.solver` ask for the canyons of the same phase at
        the same state once per crossing and per seed. A sweep, by contrast,
        asks at a new state every time, so there the cost is that of the kink
        search and the vectorised spinodal scans themselves.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: One ``(X_lo, X_hi)`` interval per canyon, ascending.
        :rtype: list[tuple[float, float]]
        :raises ValueError: On the liquid root, which is a sheet of the stable
            phase rather than a phase with a Gibbs curve over the whole axis.
        """
        if self.root == "liquid":
            raise ValueError(
                "The liquid root exists only where the mixture cubic has three "
                "roots, so it has no canyons over the composition axis; it is a "
                "sheet of the stable-root phase (see branches), not a phase.")
        cached = self._canyon_cache
        if cached is not None and cached[0] == P and cached[1] == T:
            return list(cached[2])
        if self.root == "vapour":
            result = self._canyons(P, T)
        else:
            result = []
            edges = [0.0, *self._kinks(P, T), 1.0]
            for lo, hi in zip(edges[:-1], edges[1:]):
                cuts = [lo, *self._spinodal_roots(P, T, lo, hi), hi]
                for a, b in zip(cuts[:-1], cuts[1:]):
                    if b - a <= _EPS:
                        continue
                    try:
                        convex = self.d2G(0.5 * (a + b), P, T) > 0.0
                    except (ArithmeticError, ValueError):
                        convex = False
                    if convex:
                        result.append((float(a), float(b)))
        self._canyon_cache = (P, T, list(result))
        return result

    def corners(self, P: num, T: num) -> list[float]:
        """List the compositions where the Gibbs curve has a concave corner.

        Overrides :meth:`~model.thermo.phase.phase.phase.corners` with
        :meth:`_kinks` directly, skipping the spinodal scans that the default
        (through :meth:`canyons`) would pay for and never use. On the vapour
        root there are none.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Ascending compositions of every kink.
        :rtype: list[float]
        """
        return self._kinks(P, T) if self.root == "stable" else []

    def branches(self) -> tuple[phase, ...]:
        """List the liquid and vapour sheets of a stable-root phase.

        Overrides :meth:`~model.thermo.phase.phase.phase.branches`. On the
        stable root, ``G`` is the lower of the liquid-root and vapour-root
        Gibbs energies, so those are its two sheets. Where they cross at
        ``X = 0`` or ``X = 1`` the pure endmember boils: that curve is the
        endmember's vapour-pressure curve, and it ends at the endmember's
        critical point, where the two roots merge. A phase evaluated on one
        root only is a single sheet.

        :return: ``(liquid, vapour)`` copies of this phase, named after it, on
            the stable root; ``(self,)`` otherwise.
        :rtype: tuple[phase, ...]
        """
        if self.root != "stable":
            return (self,)
        return tuple(vdw_one_fluid_phase(self.component1, self.component2,
                                         k12=self.k12, kq_over_NA=self.kq_over_NA,
                                         name=f"{self.name} ({sheet})".strip(),
                                         root=sheet)
                     for sheet in ("liquid", "vapour"))

    def _kinks(self, P: num, T: num) -> list[float]:
        """Find the compositions where the stable volume root changes sheet.

        At fixed (X, P, T) the one-fluid mixture is a pure van der Waals
        fluid with ``a(X)``, ``b(X)``; where its cubic has three roots, the
        liquid and vapour roots differ in Gibbs energy by
        ``-PdVint(V_liq -> V_vap) + P (V_vap - V_liq)`` -- the same Maxwell
        comparison :data:`~model.thermo.eos.eos.branch` ``"stable"`` makes,
        and the full mixture difference too, since the ideal-mixing and
        ``kq_over_NA`` terms of ``F`` are equal on both roots. A kink is a
        zero of that difference. The stable root cannot change sheet
        anywhere else: leaving the three-root region means a fold, where the
        root that disappears is at its own spinodal and so never the stable
        one.

        The kinks are therefore searched for only inside the three-root
        intervals of :meth:`_three_root_intervals`, whose edges are found
        exactly rather than on a composition grid, and each interval is
        sampled at points spaced relative to its own width. Close below the
        critical line an interval can be far narrower than any fixed grid --
        about 1.5e-3 wide at 185 K and 44.4 bar -- and a fixed grid then
        brackets no sign change at all, silently dropping the kink. The
        samples of every interval are evaluated in one vectorised pass
        (:meth:`_volume_roots_grid`, :meth:`_maxwell_gap_grid`), and each sign
        change is refined with Brent's method on the scalar gap.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Ascending compositions in (0, 1) of every kink.
        :rtype: list[float]
        """

        def strict_gap(X: float) -> float:
            eos = self._eos_at(X)
            roots = eos.volume_roots(P, T)
            if roots.size < 3:
                raise ValueError(f"No liquid root at X={X}.")
            V_liq, V_vap = roots[0], roots[-1]
            return float(-eos.PdVint(T, V_liq, V_vap) + P * (V_vap - V_liq))

        intervals = self._three_root_intervals(P, T)
        if not intervals:
            return []
        # Every interval's samples in one vectorised pass; the sign changes
        # are then refined one by one on the scalar gap.
        grids = [lo + (hi - lo) * _KINK_SAMPLE_FRACTIONS for lo, hi in intervals]
        X = np.concatenate(grids)
        a, b, m, V_lo, V_hi = self._volume_roots_grid(X, P, T)
        with np.errstate(all="ignore"):
            values = np.where(m >= 3, self._maxwell_gap_grid(a, b, V_lo, V_hi, P, T), np.nan)
        kinks: list[float] = []
        start = 0
        for grid in grids:
            fa, fb = values[start:start + grid.size - 1], values[start + 1:start + grid.size]
            start += grid.size
            for k in np.flatnonzero(~np.isnan(fa) & ~np.isnan(fb) & ~(fa * fb > 0.0)):
                try:
                    kinks.append(brentq(strict_gap, float(grid[k]), float(grid[k + 1])))
                except (ArithmeticError, ValueError):
                    continue
        return sorted(kinks)

    def _three_root_intervals(self, P: num, T: num) -> list[tuple[float, float]]:
        """Find the composition intervals on which the volume cubic has three real roots.

        At fixed (P, T) the van der Waals cubic ``V^3 + B V^2 + C V + D = 0``
        has ``B = -(b + RT/P)``, ``C = a/P`` and ``D = -a b / P``. With ``b(X)``
        linear and ``a(X)`` quadratic, ``B``, ``C`` and ``D`` are polynomials
        of degree 1, 2 and 3 in X, so the discriminant
        ``18BCD - 4B^3 D + B^2 C^2 - 4C^3 - 27D^2`` is a polynomial of degree
        at most 6, whose real zeros are exactly the edges of the three-root
        region. It is positive where the cubic has three distinct real roots.
        For ``P > 0`` every real root exceeds ``b``, since ``P < 0`` for
        ``V < b``, so all three are physical.

        Volumes are measured in units of ``b2`` before the polynomial is
        formed, so that its coefficients are of order one.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Ascending, disjoint ``(X_lo, X_hi)`` intervals within
            ``[_EPS, 1 - _EPS]`` on which the discriminant is positive; empty
            if there are none.
        :rtype: list[tuple[float, float]]
        :raises ValueError: If ``P`` is not positive.
        """
        P, T = float(P), float(T)
        if P <= 0.0:
            raise ValueError(f"Pressure must be positive; got P={P}")
        scale = self._b2
        # Ascending coefficient arrays combined with np.convolve rather than
        # np.polynomial.Polynomial objects, whose per-operation overhead was
        # most of this method's cost; the polynomial itself is unchanged.
        mul = np.convolve
        b = np.array([self._b2, self._b1 - self._b2]) / scale
        a = np.array([self._a2, 2.0 * (self._a12 - self._a2),
                      self._a1 + self._a2 - 2.0 * self._a12]) / scale**2
        B = -(b + np.array([R * T / (P * scale), 0.0]))
        C = a / P
        D = -mul(a, b) / P
        terms = (18.0 * mul(mul(B, C), D), -4.0 * mul(mul(mul(B, B), B), D),
                 mul(mul(B, B), mul(C, C)), -4.0 * mul(mul(C, C), C), -27.0 * mul(D, D))
        disc = np.zeros(max(t.size for t in terms))
        for t in terms:
            disc[:t.size] += t
        disc = np.trim_zeros(disc, "b")
        P_poly = np.polynomial.polynomial

        edges = [float(z.real) for z in P_poly.polyroots(disc)
                 if abs(z.imag) <= _IMAG_ROOT_TOL * max(1.0, abs(z)) and _EPS < z.real < 1.0 - _EPS]
        bounds = [_EPS, *sorted(edges), 1.0 - _EPS]
        return [(lo, hi) for lo, hi in zip(bounds[:-1], bounds[1:])
                if hi > lo and P_poly.polyval(0.5 * (lo + hi), disc) > 0.0]

    def _canyons(self, P: num, T: num) -> list[tuple[float, float]]:
        """List the composition brackets of the phase's Gibbs energy canyons.

        Mirrors :meth:`~model.thermo.phase.binary_phase.binary_phase._canyons`:
        one canyon spanning the whole axis above the critical temperature of
        the gap, and the two outer brackets cut out by the spinodal below it.
        Only the outermost pair of spinodal roots is used, so a genuinely
        multi-lobed ``d2G`` (more than one gap) is not supported -- neither is
        it by :meth:`inflection_point_1`/:meth:`inflection_point_2`, which
        report only one pair.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: One ``(X_min, X_max)`` bracket per canyon, ascending.
        :rtype: list[tuple[float, float]]
        """
        roots = self._spinodal_roots(P, T)
        if not roots:
            return [(0.0, 1.0)]
        return [(0.0, roots[0]), (roots[-1], 1.0)]

    def _minima_of(self, dG_f, P: num, T: num) -> np.ndarray:
        """Collect the stationary points of a composition derivative, one per canyon.

        :param dG_f: Composition derivative to find the roots of, called as
                     ``dG_f(X, P, T)``.
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Ascending compositions at which ``dG_f`` vanishes, one per
                 canyon that holds a stationary point.
        :rtype: np.ndarray
        """
        roots = [self._min_in(dG_f, P, T, X_min, X_max)
                 for X_min, X_max in self.canyons(P, T)]
        return np.array([X for X in roots if X is not None], dtype=float)

    def minima(self, P: num, T: num) -> np.ndarray:
        """Find the compositions of every interior Gibbs energy minimum.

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

        Unlike :class:`~model.thermo.phase.binary_phase.binary_phase`, this
        model has no guarantee that ``dG_mixed`` brackets a root in every
        canyon its own spinodal cuts out -- that guarantee there follows from
        the specific symmetric structure of the regular-solution excess term,
        which this one-fluid model does not share. An absent stationary point
        in a canyon that genuinely has one would therefore be a bug were it
        seen; :meth:`~model.thermo.phase.phase.phase._min_in` reports it as a
        missing entry (see its docstring) rather than raising, consistent
        with the rest of the interface.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Ascending compositions in (0, 1) where dG_mix/dX = 0.
        :rtype: np.ndarray
        """
        return self._minima_of(self.dG_mixed, P, T)

    # -----------------------------------------------------------------
    # Intersections, equality, representation
    # -----------------------------------------------------------------

    def intersection_with(self, ph: phase, P: num, T: num) -> Optional[np.ndarray]:
        """Find compositions where the Gibbs energies of two phases are equal.

        Unlike :meth:`~model.thermo.phase.binary_phase.binary_phase.intersection_with`,
        this has no closed form to fall back on -- ``G(X)`` here is not a
        polynomial in ``X`` -- so ``ph`` is read only through the ``phase``
        interface, exactly as the abstract method promises: a grid scan of
        ``self.G(X,P,T) - ph.G(X,P,T)`` for sign changes, each refined with
        Brent's method. A grid point where either phase's ``G`` raises (for
        instance because ``ph`` has no state at that composition) is skipped
        rather than failing the whole search.

        :param ph: Second phase to intersect with.
        :type ph: phase
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Array of intersection compositions in [0, 1], or None if no phase.
        :rtype: Optional[np.ndarray]
        """
        if ph is None:
            return None

        grid = np.linspace(_EPS, 1.0 - _EPS, _INTERSECTION_SCAN_POINTS)

        def residual(X: float) -> Optional[float]:
            try:
                return float(self.G(X, P, T) - ph.G(X, P, T))
            except (ArithmeticError, ValueError):
                return None

        values = [residual(float(X)) for X in grid]
        roots: list[float] = []
        for (Xa, fa), (Xb, fb) in zip(zip(grid[:-1], values[:-1]),
                                      zip(grid[1:], values[1:])):
            if fa is None or fb is None:
                continue
            if fa == 0.0:
                roots.append(float(Xa))
            elif fa * fb < 0.0:
                roots.append(brentq(lambda X: self.G(X, P, T) - ph.G(X, P, T),
                                    float(Xa), float(Xb)))
        return np.array(roots, dtype=float)

    def __eq__(self, other: object) -> bool:
        """Two phases are equal when their endmembers, k12, calibration constant and root agree.

        :param other: The object to compare against.
        :type other: object
        :return: True when both phases share endmembers and root, and agree on ``k12``
                 and ``kq_over_NA`` to within TOLERANCE. ``NotImplemented``
                 for non-phases, so Python falls back to identity comparison.
        :rtype: bool
        """
        if not isinstance(other, vdw_one_fluid_phase):
            return NotImplemented
        return bool(
            abs(self.k12 - other.k12) <= TOLERANCE
            and abs(self.kq_over_NA - other.kq_over_NA) <= TOLERANCE
            and self.root == other.root
            and self.component1 == other.component1
            and self.component2 == other.component2)

    def __repr__(self) -> str:
        return (f"vdw_one_fluid_phase(component1={self.component1}, "
                f"component2={self.component2}, k12={self.k12}, "
                f"root={self.root!r})")
