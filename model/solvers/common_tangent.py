from config import TOLERANCE, _EPS_CLAMP as _EPS, _X_TOL
import numpy as np
from scipy.optimize import fsolve
from typing import Any
from model.thermo import phase

type num = np.number[Any]

NO_COMMON_TANGENT = np.inf

# Clamp used to keep compositions strictly inside the open interval (0, 1),
# where the phase mu/dG methods return +/-inf.

"""
Contains all of the information needed to draw a common tangent between phases """


class common_tangent:
    """Common tangent line connecting two phases at equilibrium.

    Given two phases and initial guesses for coexistence compositions, solves for
    the compositions where both phases share a tangent line (equal chemical potentials
    of both components). Validity is indicated via the ``valid`` attribute.

    ``valid`` and ``stable`` are distinct claims and must not be conflated.
    ``valid`` is local: the solver converged onto a genuine common tangent between
    the two phases. ``stable`` is global: that tangent survived the convex-hull
    construction and is therefore part of the equilibrium assemblage. Every stable
    tangent is valid, but a valid tangent is routinely metastable, lying above the
    lower hull. ``stable`` is set by the hull construction (see
    :mod:`model.solvers.stable_sequence`), never by this class.

    :ivar ph1: Phase at left side of tangent (composition x1).
    :ivar ph2: Phase at right side of tangent (composition x2).
    :ivar x1: Coexistence composition in phase 1.
    :ivar x2: Coexistence composition in phase 2 (x1 < x2 after validation).
    :ivar checkpoint: Composition that tangent must straddle (x1 < checkpoint < x2).
    :ivar P: Pressure in Pa.
    :ivar T: Temperature in K.
    :ivar valid: True if compositions satisfy common-tangent conditions.
    :ivar stable: True if the tangent lies on the lower convex hull; False until
        a hull construction says otherwise.
    """

    ph1: phase.binary_phase
    ph2: phase.binary_phase
    x1: num
    x2: num
    checkpoint: num
    P: num
    T: num
    valid: bool
    stable: bool

    def __init__(self, ph1: phase.binary_phase, ph2: phase.binary_phase,
                 x1: num, x2: num, checkpoint: num, P: num, T: num):
        """Construct and solve for a common tangent between two phases.

        Solves the 2×2 system requiring equal chemical potentials of both
        components across phases. Passing the same phase twice finds self-tangents
        that bridge miscibility gaps.

        :param ph1: First phase.
        :type ph1: phase.binary_phase
        :param ph2: Second phase (or same phase for self-tangent).
        :type ph2: phase.binary_phase
        :param x1: Initial guess for coexistence composition in phase 1.
        :type x1: num
        :param x2: Initial guess for coexistence composition in phase 2.
        :type x2: num
        :param checkpoint: Composition to straddle (x1 < checkpoint < x2).
        :type checkpoint: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num

        Note: Check the ``valid`` attribute after construction to verify
        whether a common tangent was found (``__init__`` cannot abort).
        """
        self.ph1 = ph1
        self.ph2 = ph2
        self.x1 = x1
        self.x2 = x2
        self.checkpoint = checkpoint
        self.P = P
        self.T = T

        self.solve_equilibrium()
        self.validate()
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

        :return: RMS error in J/mol.
        :rtype: num
        """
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
        return self.E() <= TOLERANCE

    def same_as(self, other: "common_tangent", atol: num = _X_TOL) -> bool:
        """Check whether two tangents are the same tangent.

        Two tangents are the same when they connect the same phases at the same
        pair of compositions. :meth:`validate` has already put the left end in
        ``ph1``/``x1``, so the ordering is canonical and the comparison is made
        side by side rather than over both orderings.

        The Java reference compares compositions exactly. Compositions here come
        out of ``fsolve`` and agree only to solver precision, so the comparison
        is made to ``atol``, defaulting to the same composition scale that
        :meth:`is_degenerate` uses. This matters wherever duplicate tangents must
        be discarded before their lines are compared: two copies of one tangent
        agree perfectly by construction and would otherwise read as a coincidence
        of two independent tangents.

        :param other: Tangent to compare against.
        :type other: common_tangent
        :param atol: Absolute tolerance on the tangency compositions.
        :type atol: num
        :return: True if both tangents connect the same phases at the same
                 compositions.
        :rtype: bool
        """
        if self.is_degenerate() or other.is_degenerate():
            return self.is_degenerate() and other.is_degenerate()
        return bool(
            self.ph1 == other.ph1
            and self.ph2 == other.ph2
            and abs(self.x1 - other.x1) <= atol
            and abs(self.x2 - other.x2) <= atol)

    def solve_equilibrium(self):
        """Solve for coexistence compositions by enforcing equal chemical potentials.

        Solves the 2×2 system:
        μ₁⁽¹⁾(x₁) - μ₁⁽²⁾(x₂) = 0
        μ₂⁽¹⁾(x₁) - μ₂⁽²⁾(x₂) = 0

        Uses scipy.optimize.fsolve with initial guesses (x1, x2) clamped to
        (ε, 1-ε) where ε is _EPS_CLAMP to avoid singularities.
        """
        def clamp(x: float) -> float:
            return min(1.0 - _EPS, max(_EPS, x))

        def residual(variables):
            a = clamp(variables[0])
            b = clamp(variables[1])
            return [
                self.ph1.mu1(a, self.P, self.T) -
                self.ph2.mu1(b, self.P, self.T),
                self.ph1.mu2(a, self.P, self.T) -
                self.ph2.mu2(b, self.P, self.T),
            ]

        guess = [clamp(self.x1), clamp(self.x2)]
        solution, _, converged, _ = fsolve(residual, guess, full_output=True)

        if converged == 1:
            self.x1, self.x2 = solution[0], solution[1]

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
