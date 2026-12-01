from config import (TOLERANCE, _X_TOL,
                    SOLVE_TOL as _SOLVE_TOL, SOLVE_U_MAX as _U_MAX,
                    SOLVE_U_MIN as _U_MIN, PIN_MAXITER as _PIN_MAXITER,
                    DMU_FD_STEP as _FD_STEP)
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from typing import Any, Literal, Optional
from model.thermo.phase import phase

type num = np.number[Any]

NO_COMMON_TANGENT = np.inf

# Solvers work in logit coordinates rather than in composition, so that the
# open interval (0, 1) -- outside which the phase mu/dG methods are undefined --
# is the whole domain and needs no clamping.
#
# The logit bounds ``_U_MAX``/``_U_MIN``, the Brent tolerance ``_SOLVE_TOL``,
# the iteration cap ``_PIN_MAXITER`` and the finite-difference step ``_FD_STEP``
# are all defined in :mod:`config`; see there for the reasoning behind each
# value.


def _composition(u: float) -> float:
    """Map a logit coordinate onto a composition strictly inside (0, 1).

    The coordinate is confined to ``[_U_MIN, _U_MAX]``, which is asymmetric
    because float64 resolves the two ends of the composition axis differently;
    see :data:`_U_MIN`.

    :param u: Logit coordinate, any real number.
    :type u: float
    :return: Composition in (0, 1).
    :rtype: float
    """
    return float(expit(min(_U_MAX, max(_U_MIN, u))))


def _dmu_du(ph: phase, u: float, P: num, T: num) -> tuple[float, float]:
    """Differentiate a phase's two chemical potentials with respect to the logit coordinate.

    Uses only ``d2G`` from the abstract phase interface, through the Gibbs-Duhem
    relation. For a binary phase ``mu1 = G + (1 - X) G'`` and
    ``mu2 = G - X G'``, so differentiating in X gives::

        d(mu1)/dX = (1 - X) G''
        d(mu2)/dX = -X G''

    and the chain rule through ``X = expit(u)`` contributes
    ``dX/du = X (1 - X)``. The relation is thermodynamics rather than a
    property of any one solution model, so it holds for every phase whose
    ``mu1``, ``mu2`` and ``d2G`` describe the same Gibbs energy. A phase whose
    methods disagreed would only slow the solve, not corrupt it, because
    :meth:`common_tangent.is_common_tangent` judges the answer on the residual
    alone.

    The derivative is zero outside ``[_U_MIN, _U_MAX]``. :func:`_composition`
    confines the coordinate to that range, so the residual really is flat
    there, and reporting the same flatness keeps the Jacobian consistent with
    the function it differentiates.

    ``G''`` diverges like ``RT / X`` at the ends of the axis and can overflow
    to infinity within a few logit units of ``_U_MIN``, even though the product
    ``X (1 - X) G''`` stays finite. When that happens this falls back to a
    forward difference in u, which never evaluates ``G''``.

    :param ph: Phase whose chemical potentials are differentiated.
    :type ph: phase
    :param u: Logit coordinate of the composition.
    :type u: float
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: ``(d(mu1)/du, d(mu2)/du)`` in J/mol.
    :rtype: tuple[float, float]
    """
    if not (_U_MIN <= u <= _U_MAX):
        return 0.0, 0.0
    X = _composition(u)
    curvature = float(ph.d2G(X, P, T)) * X * (1.0 - X)
    dmu1, dmu2 = (1.0 - X) * curvature, -X * curvature
    if np.isfinite(dmu1) and np.isfinite(dmu2):
        return dmu1, dmu2

    # The step goes towards the interior, so both samples stay in range.
    h = _FD_STEP * max(1.0, abs(u))
    h = h if u < 0.0 else -h
    X_h = _composition(u + h)
    dmu1 = (float(ph.mu1(X_h, P, T)) - float(ph.mu1(X, P, T))) / h
    dmu2 = (float(ph.mu2(X_h, P, T)) - float(ph.mu2(X, P, T))) / h
    return dmu1, dmu2


# _FD_STEP is imported from config.


_X_LO = _composition(_U_MIN)
"""Smallest composition a tangency foot is read back at.

The floor of :func:`_composition`. A line compound's tangency foot can sit near
1e-18, far below the 1e-10 clamp used elsewhere, and a root search stopped
short of it would place the foot at the bracket end instead.
"""

_X_HI = _composition(_U_MAX)
"""Largest composition a tangency foot is read back at.

The last value ``expit`` resolves below 1.0 in float64. A foot beyond it cannot
be represented; a phase is then evaluated at this bound in its place, which
differs from ``X = 1`` itself in Gibbs energy by far less than any tolerance
applied to the result. See :attr:`common_tangent.pinned`.
"""

# _PIN_MAXITER is imported from config.


def _canyon_brackets(ph: phase, P: num, T: num) -> list[tuple[float, float]]:
    """List the composition brackets on which a phase's Gibbs curve is convex.

    :param ph: Phase whose canyons are wanted.
    :type ph: phase
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: One ``(lo, hi)`` bracket per canyon of
             :meth:`~model.thermo.phase.phase.phase.canyons`, in ascending
             order and clipped to the searchable axis: the whole of it for a
             single canyon, or the stretches below the lower spinodal and
             above the upper one for a single gap.
    :rtype: list[tuple[float, float]]
    """
    return [(max(float(lo), _X_LO), min(float(hi), _X_HI))
            for lo, hi in ph.canyons(P, T)]


def _canyon_of(ph: phase, X: num, P: num, T: num) -> int:
    """Index the canyon of a phase that a composition belongs to.

    :param ph: Phase.
    :type ph: phase
    :param X: Composition.
    :type X: num
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: The index, in :meth:`~model.thermo.phase.phase.phase.canyons`,
             of the canyon holding ``X``: 0 for the only or left canyon of a
             single gap, 1 for the right. A composition between two canyons
             counts as belonging to the nearer one, split at the midpoint of
             the stretch between them.
    :rtype: int
    """
    canyons = ph.canyons(P, T)
    X = float(X)
    for i, (lo, hi) in enumerate(canyons):
        if X <= hi:
            if X >= lo or i == 0:
                return i
            return i if X > 0.5 * (canyons[i - 1][1] + lo) else i - 1
    return len(canyons) - 1


def _pin_is_faithful(free: phase, X: num, fixed: phase,
                     end: Literal["hi", "lo"], P: num, T: num) -> bool:
    """Check that a foot pinned at an end of the axis stands in for the true foot.

    The line is the tangent to ``free`` at ``X``. The pinned phase's gradient
    rises without bound towards ``X = 1`` (and falls without bound towards
    ``X = 0``), so if its gradient at the pin has not yet reached the line's
    slope, its true tangency with a line of that slope lies beyond the pin,
    within ``1 - _X_HI`` of it, and the pin is faithful to far better than
    :data:`config.TOLERANCE`.

    Otherwise the true foot lies inside the pin, and it is found: the root of
    ``dG = slope`` on the pinned phase's end canyon. The pin is faithful if the
    pinned phase's Gibbs energy there still lies on the line to within
    :data:`config.TOLERANCE` -- the line touches it rather than cutting into
    it or passing above it.

    :param free: Phase the line is tangent to.
    :type free: phase
    :param X: Composition of the tangency with ``free``.
    :type X: num
    :param fixed: Phase held at the pin.
    :type fixed: phase
    :param end: ``"hi"`` for a pin at :data:`_X_HI`, ``"lo"`` for :data:`_X_LO`.
    :type end: Literal["hi", "lo"]
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: True if the pinned tangent describes a genuine tangent line.
    :rtype: bool
    """
    X = float(X)
    slope = float(free.dG(X, P, T))
    X_pin = _X_HI if end == "hi" else _X_LO
    gradient = float(fixed.dG(X_pin, P, T))
    if (gradient < slope) if end == "hi" else (gradient > slope):
        return True

    canyon = _canyon_brackets(fixed, P, T)[-1 if end == "hi" else 0]
    inner = canyon[0] if end == "hi" else canyon[1]

    def excess(u: float) -> float:
        return float(fixed.dG(_composition(u), P, T)) - slope

    u_inner, u_pin = float(logit(inner)), float(logit(X_pin))
    if not excess(u_inner) * excess(u_pin) <= 0.0:
        return False
    X_f = _composition(brentq(excess, min(u_inner, u_pin), max(u_inner, u_pin),
                              xtol=_SOLVE_TOL, maxiter=_PIN_MAXITER))
    line = float(free.G(X, P, T)) + slope * (X_f - X)
    return abs(float(fixed.G(X_f, P, T)) - line) <= TOLERANCE

"""
Contains all of the information needed to draw a common tangent between phases """


class common_tangent:
    """Common tangent line connecting two phases at equilibrium.

    Holds two phases and the compositions where a line touches both, and judges
    whether those feet really are a common tangent (equal chemical potentials
    of both components). Finding the feet is not this class's job: that is
    :func:`model.solvers.slope_tangent.slope_tangents`. Validity is indicated
    via the ``valid`` attribute.

    ``valid`` and ``stable`` are distinct claims and must not be conflated.
    ``valid`` is local: the feet satisfy the common-tangent conditions between
    the two phases. ``stable`` is global: that tangent survived the convex-hull
    construction and is therefore part of the equilibrium assemblage. Every stable
    tangent is valid, but a valid tangent is routinely metastable, lying above the
    lower hull. ``stable`` is set by the hull construction (see
    :mod:`model.solvers.stable_sequence`), never by this class.

    :ivar ph1: Phase at left side of tangent (composition x1).
    :ivar ph2: Phase at right side of tangent (composition x2).
    :ivar x1: Coexistence composition in phase 1.
    :ivar x2: Coexistence composition in phase 2 (x1 < x2 after validation).
    :ivar P: Pressure in Pa.
    :ivar T: Temperature in K.
    :ivar valid: True if compositions satisfy common-tangent conditions.
    :ivar stable: True if the tangent lies on the lower convex hull; False until
        a hull construction says otherwise.
    :ivar pinned: None for an ordinary tangent. ``"hi"`` or ``"lo"`` when one
        foot lies beyond the float64 reach of the composition axis and is held
        at :data:`_X_HI` (the right foot) or :data:`_X_LO` (the left foot)
        instead. The line is still well defined there: held at the pin, the far
        phase's Gibbs energy and chemical potential differ from their values at
        the true foot by about ``(1 - X) |dG|``, far inside
        :data:`config.TOLERANCE`. Only the chemical potential at the pinned end
        is then checked, and the pin must be faithful (see
        :func:`_pin_is_faithful`).
    """

    ph1: phase
    ph2: phase
    x1: num
    x2: num
    P: num
    T: num
    valid: bool
    stable: bool
    pinned: Optional[Literal["hi", "lo"]]

    def __init__(self, ph1: phase, ph2: phase, x1: num, x2: num, P: num, T: num,
                 pinned: Optional[Literal["hi", "lo"]] = None):
        """Judge a candidate common tangent between two phases.

        The feet are taken as given and put in ascending order; the tangent is
        valid if :meth:`is_common_tangent` accepts them. Passing the same phase
        twice describes a self-tangent bridging a miscibility gap.

        :param ph1: Phase of the foot at ``x1``.
        :type ph1: phase
        :param ph2: Phase of the foot at ``x2`` (or the same phase).
        :type ph2: phase
        :param x1: Composition of the foot on ``ph1``.
        :type x1: num
        :param x2: Composition of the foot on ``ph2``.
        :type x2: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param pinned: None for an ordinary tangent; ``"hi"`` if the right foot
            is held at :data:`_X_HI`, ``"lo"`` if the left foot is held at
            :data:`_X_LO`. Refers to the feet after they are put in ascending
            order.
        :type pinned: Optional[Literal["hi", "lo"]]

        Note: Check the ``valid`` attribute after construction; an invalid
        tangent has both feet set to :data:`NO_COMMON_TANGENT`
        (``__init__`` cannot abort).
        """
        self.ph1, self.ph2 = ph1, ph2
        self.x1, self.x2 = x1, x2
        self.P, self.T = P, T
        self.validate()
        self.pinned = pinned
        self.valid = self.is_common_tangent()
        if not self.valid:
            self.x1 = NO_COMMON_TANGENT
            self.x2 = NO_COMMON_TANGENT
        # Global stability is not knowable from a single tangent: it is decided
        # against every other tangent in the system by the hull construction.
        self.stable = False

    def is_degenerate(self) -> bool:
        """Check whether the two ends of the tangent are the same point.

        A tangent whose ends have collapsed defines no line: its slope is a
        quotient of two vanishing differences, i.e. noise. The ends are compared
        within _X_TOL rather than exactly, because a solve that has collapsed
        still leaves the last bits of x1 and x2 differing and an exact test would
        read that difference as a genuine two-phase field. Non-finite
        compositions (the NO_COMMON_TANGENT the constructor assigns to a tangent
        that does not exist) count as degenerate.

        :return: True if the tangent spans no composition interval.
        :rtype: bool
        """
        if not (np.isfinite(self.x1) and np.isfinite(self.x2)):
            return True
        return bool(abs(self.x1 - self.x2) <= _X_TOL)

    def slope(self) -> num:
        """Compute slope of the common tangent line.

        :return: Slope (dG/dX) or NO_COMMON_TANGENT if degenerate.
        :rtype: num
        """
        if self.is_degenerate():
            return NO_COMMON_TANGENT
        return (self.ph1.G(self.x1, self.P, self.T) - self.ph2.G(self.x2, self.P, self.T)) / (self.x1 - self.x2)

    def intercept(self) -> num:
        """Compute y-intercept (value at X = 0) of tangent line.

        Equals the chemical potential of component 2 read off the tangent line.

        :return: y-intercept or NO_COMMON_TANGENT if degenerate.
        :rtype: num
        """
        if self.is_degenerate():
            return NO_COMMON_TANGENT
        return self.ph1.G(self.x1, self.P, self.T) - self.slope() * self.x1

    def mu_2(self) -> num:
        """Compute chemical potential of component 2 from tangent line.

        For a shared tangent, this is the line's value at X = 0 (the intercept).

        :return: Chemical potential of component 2 in J/mol.
        :rtype: num
        """
        return self.intercept()

    def value_at(self, x: num) -> num:
        """Evaluate common tangent line at composition.

        :param x: Composition in [0, 1].
        :type x: num
        :return: Tangent line value at composition or NO_COMMON_TANGENT if degenerate.
        :rtype: num
        """
        if self.is_degenerate():
            return NO_COMMON_TANGENT
        return self.slope() * x + self.intercept()

    def E(self) -> num:
        """Compute root-sum-square error of common-tangent conditions.

        Error² = (Δμ₁)² + (Δ(dG/dX))²

        A pinned tangent satisfies only the condition at its pinned end, where
        its line meets the far phase's Gibbs energy; the gradient condition
        belongs to a foot that cannot be represented. Its error is the mismatch
        of that one chemical potential.

        :return: RMS error in J/mol.
        :rtype: num
        """
        if self.pinned is not None:
            return abs(self._pinned_residual())
        error1 = (self.ph1.mu1(self.x1, self.P, self.T) -
                  self.ph2.mu1(self.x2, self.P, self.T)) ** 2
        error2 = (self.ph1.dG(self.x1, self.P, self.T) -
                  self.ph2.dG(self.x2, self.P, self.T)) ** 2
        return np.sqrt(error1 + error2)

    def is_common_tangent(self) -> bool:
        """Check if current compositions satisfy common-tangent conditions.

        Returns True if both compositions are in (0, 1), are distinct to within
        _X_TOL, and satisfy the common-tangent equations within TOLERANCE.

        Distinctness carries as much weight as the equilibrium conditions: those
        conditions are satisfied trivially by any single point, since a phase is
        in equilibrium with itself at its own composition. Without the check a
        phase with no miscibility gap reports a tangent from a canyon minimum to
        itself.

        :return: True if compositions form valid common tangent.
        :rtype: bool
        """
        if not (0.0 < self.x1 < 1.0) or not (0.0 < self.x2 < 1.0):
            return False
        if self.is_degenerate():
            return False
        if self.pinned is not None and not self._pin_is_faithful():
            return False
        return self.E() <= TOLERANCE

    def same_as(self, other: "common_tangent", atol: num = _X_TOL) -> bool:
        """Check whether two tangents are the same tangent.

        Two tangents are the same when they connect the same phases at the same
        pair of compositions. :meth:`validate` has already put the left end in
        ``ph1``/``x1``, so the ordering is canonical and the comparison is made
        side by side rather than over both orderings.

        The Java reference compares compositions exactly. Compositions here come
        out of root searches and agree only to solver precision, so the comparison
        is made to ``atol``, defaulting to the same composition scale that
        :meth:`is_degenerate` uses. This matters wherever duplicate tangents must
        be discarded before their lines are compared: two copies of one tangent
        agree perfectly by construction and would otherwise read as a coincidence
        of two independent tangents.

        Composition alone is not enough, because a foot's composition can be
        far less well determined than the line it lies on. Where one phase is a
        line compound its Gibbs curve is a spike, and the equations barely
        constrain where on the other phase's flat canyon the line touches: two
        solves of the same Liquid-C line in example 8 left the Liquid
        feet 1.5e-8 apart with the lines identical to 1e-10 J/mol. So two
        tangents between the same phases also count as one when their lines
        agree to :data:`config.TOLERANCE` at the outermost of their feet and
        each foot lies in the same canyon of its phase.

        The lines are compared across the feet, not at the ends of the axis.
        Extrapolating to ``X = 0`` or ``X = 1`` magnifies a slope difference by
        the distance travelled, and a faithful pinned tangent (see
        :attr:`pinned`) differs from the ordinary tangent it stands in
        for by up to TOLERANCE at the pin: example 10's Periclase-Forsterite
        tangent and its pinned twin agree to 7e-4 J/mol over their feet but
        differ by 1.004e-3 at ``X = 1``, and kept apart they traced a phantom
        three-phase curve at 4000 K. The canyon condition, not the tolerance,
        is what keeps distinct tangents apart. Distinct tangents cannot
        meet both conditions: two tangents from one phase pair lying on one
        line must touch some phase in two different canyons -- a genuine
        coincidence, which must not be merged away.

        :param other: Tangent to compare against.
        :type other: common_tangent
        :param atol: Absolute tolerance on the tangency compositions.
        :type atol: num
        :return: True if both tangents connect the same phases at the same
                 compositions, or on the same line within the same canyons.
        :rtype: bool
        """
        if self.is_degenerate() or other.is_degenerate():
            return self.is_degenerate() and other.is_degenerate()
        if not (self.ph1 == other.ph1 and self.ph2 == other.ph2):
            return False
        if abs(self.x1 - other.x1) <= atol and abs(self.x2 - other.x2) <= atol:
            return True
        X_lo = min(self.x1, other.x1)
        X_hi = max(self.x2, other.x2)
        same_line = (abs(self.value_at(X_lo) - other.value_at(X_lo)) <= TOLERANCE
                     and abs(self.value_at(X_hi) - other.value_at(X_hi)) <= TOLERANCE)
        return bool(
            same_line
            and _canyon_of(self.ph1, self.x1, self.P, self.T)
            == _canyon_of(other.ph1, other.x1, other.P, other.T)
            and _canyon_of(self.ph2, self.x2, self.P, self.T)
            == _canyon_of(other.ph2, other.x2, other.P, other.T))

    def _pinned_residual(self) -> float:
        """Mismatch of the chemical potential at a pinned tangent's pinned end.

        :return: ``mu1`` difference for a ``"hi"`` pin, ``mu2`` difference for
                 a ``"lo"`` pin, in J/mol.
        :rtype: float
        """
        P, T = self.P, self.T
        if self.pinned == "hi":
            return float(self.ph1.mu1(self.x1, P, T) - self.ph2.mu1(self.x2, P, T))
        return float(self.ph2.mu2(self.x2, P, T) - self.ph1.mu2(self.x1, P, T))

    def _pin_is_faithful(self) -> bool:
        """Check that this tangent's pinned foot stands in for the true one.

        :return: True if the pin is faithful; see :func:`_pin_is_faithful`.
        :rtype: bool
        """
        if self.pinned == "hi":
            return _pin_is_faithful(self.ph1, self.x1, self.ph2, "hi", self.P, self.T)
        return _pin_is_faithful(self.ph2, self.x2, self.ph1, "lo", self.P, self.T)

    def validate(self):
        """Enforce x1 < x2 by swapping phases if necessary.

        Ensures ph1/x1 represent the left side and ph2/x2 the right side
        of the common tangent in composition space.
        """
        if self.x1 > self.x2:
            self.x1, self.x2 = self.x2, self.x1
            self.ph1, self.ph2 = self.ph2, self.ph1

    def __repr__(self):
        """Return string representation of tangent.

        :return: String with coexistence compositions and stability status.
        :rtype: str
        """
        return (f"common_tangent(x1={self.x1}, x2={self.x2}, "
                f"valid={getattr(self, 'valid', None)}, "
                f"stable={getattr(self, 'stable', None)})")
