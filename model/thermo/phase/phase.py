from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

import numpy as np
from scipy.constants import R
from scipy.optimize import brentq

from config import _EPS_CLAMP as _EPS
from model.thermo.component import endmember as component

type num = np.number[Any]

# Search bounds and growth factor for the geometric bracket expansions that
# invert V(X, P, T) for P and S(X, P, T) for T; see :func:`_bracket`. They are
# deliberately far outside any state of physical interest -- they exist to
# terminate the search on an unattainable target, not to constrain the answer.
_P_BOUNDS = (1.0e-3, 1.0e15)
"""Bounds in Pa on the compression branch of the phase molar volume inversion."""

_TENSION_CEILING = 1.0e12
"""Largest tension in Pa the volume inversion searches, as a magnitude.

Pressure is the one variable here that is not confined to positive values: a
condensed phase stretched past the volume it takes at zero pressure is under
tension, and its equation of state answers there. The ceiling is far beyond the
tensile spinodal of any real solid, past which the equation of state has no
volume root at all and the search stops on its own.
"""

_T_BOUNDS = (1.0, 1.0e6)
"""Temperature bounds in K for the inversion of the phase molar entropy."""

_T_SEED = 300.0
"""Temperature in K from which the entropy inversion starts widening."""

_BRACKET_GROWTH = 10.0
"""Factor by which each bracketing step widens the interval."""

_WALL_REFINEMENTS = 24
"""Geometric bisections used to close in on a tensile spinodal.

The tension search steps by :data:`_BRACKET_GROWTH`, so the pressure at which
the equation of state runs out is only ever located to within a factor of ten.
The decade below it is not empty -- it is where a solid about to fail actually
sits -- so the search bisects into it rather than stopping at the last step that
worked. Twenty-four bisections resolve the wall to about one part in 10^7 of its
pressure, which is far finer than the spinodal itself is physically meaningful.
"""


def _bracket(f: Callable[[float], float],
             seed: float,
             lo_limit: float,
             hi_limit: float,
             growth: float = _BRACKET_GROWTH,
             max_steps: int = 64) -> tuple[float, float]:
    """Widen an interval about a seed until a function changes sign across it.

    Used to bracket the two inversions the Legendre transforms need. Both maps
    being inverted are monotone -- molar volume decreases with pressure in any
    mechanically stable phase, molar entropy increases with temperature wherever
    the heat capacity is positive -- so a bracket whose endpoints differ in sign
    contains exactly one root, and there is no risk of the expansion straddling
    a pair of them.

    A step that leaves the domain of ``f`` raises rather than returning a value:
    an equation of state may have no physical volume root at some pressure, and a
    heat capacity model need not be defined down to 1 K. Such a step is treated
    as a wall -- the search stops widening in that direction and keeps the last
    point that did evaluate -- rather than as a failure, since the root is
    usually on the other side.

    :param f: Continuous, monotone function of one positive variable.
    :type f: Callable[[float], float]
    :param seed: Point inside ``[lo_limit, hi_limit]`` to expand about.
    :type seed: float
    :param lo_limit: Smallest value of the variable the search may try.
    :type lo_limit: float
    :param hi_limit: Largest value of the variable the search may try.
    :type hi_limit: float
    :param growth: Factor by which the interval widens each step.
    :type growth: float
    :param max_steps: Maximum number of widening steps.
    :type max_steps: int
    :return: Bracket ``(lo, hi)`` with ``f(lo) * f(hi) <= 0``. The two are equal
             when the seed itself is the root.
    :rtype: tuple[float, float]
    :raises ValueError: If the seed lies outside the limits, or if the sign
                        never changes before both limits are reached.
    """
    if not lo_limit <= seed <= hi_limit:
        raise ValueError(
            f"Bracket seed {seed} lies outside the search limits "
            f"[{lo_limit}, {hi_limit}].")

    lo = hi = float(seed)
    f_lo = f_hi = float(f(lo))

    for _ in range(max_steps):
        if f_lo * f_hi <= 0.0:
            return lo, hi
        moved = False
        if lo > lo_limit:
            trial = max(lo / growth, lo_limit)
            try:
                # Evaluated before the assignment binds, so a step outside the
                # domain of f leaves the last good endpoint in place.
                f_lo, lo, moved = float(f(trial)), trial, True
            except (ArithmeticError, ValueError):
                lo_limit = lo
        if hi < hi_limit:
            trial = min(hi * growth, hi_limit)
            try:
                f_hi, hi, moved = float(f(trial)), trial, True
            except (ArithmeticError, ValueError):
                hi_limit = hi
        if not moved:
            break

    if f_lo * f_hi <= 0.0:
        return lo, hi
    raise ValueError(
        f"No sign change of the residual over [{lo}, {hi}]: the target lies "
        "outside the range the search could reach.")


def _approach_tensile_wall(f: Callable[[float], float],
                           reached: float,
                           failed: float,
                           refinements: int = _WALL_REFINEMENTS) -> Optional[float]:
    """Search the decade of tension in which the equation of state ran out.

    Called when the tension walk finds a state at one magnitude and none at the
    next: the tensile spinodal lies between the two, and so may the root. Closes
    in on the wall by geometric bisection, stepping toward it while states exist
    and away from it when they do not.

    :param f: Residual, decreasing in pressure, whose root is sought.
    :type f: Callable[[float], float]
    :param reached: Largest tension magnitude in Pa at which the phase has a
                    state and the residual is still negative.
    :type reached: float
    :param failed: Smallest tension magnitude in Pa known to be past the wall.
    :type failed: float
    :param refinements: Number of bisections to spend.
    :type refinements: int
    :return: Tension magnitude in Pa at which the residual has changed sign, or
             None if the wall was approached without it changing -- meaning the
             phase fails before it ever reaches the requested volume.
    :rtype: Optional[float]
    """
    lo, hi = reached, failed
    for _ in range(refinements):
        trial = float(np.sqrt(lo * hi))
        try:
            if float(f(-trial)) >= 0.0:
                return trial
            lo = trial
        except (ArithmeticError, ValueError):
            hi = trial
    return None


def _bracket_pressure(f: Callable[[float], float],
                      seed: float,
                      floor: float = _P_BOUNDS[0],
                      ceiling: float = _P_BOUNDS[1],
                      tension_ceiling: float = _TENSION_CEILING,
                      growth: float = _BRACKET_GROWTH) -> tuple[float, float]:
    """Bracket a pressure root, allowing the phase to be under tension.

    Geometric expansion cannot cross zero, so the pressure axis is searched in
    two parts. The compression branch is the ordinary widening of
    :func:`_bracket` over positive pressures, and answers for anything a fluid
    can do. When it finds no sign change, the residual says whether tension
    could help at all: it decreases with pressure, so a root below the floor
    exists only if the residual is still negative there. If it is positive, no
    amount of stretching will produce the target -- the phase is being asked for
    a volume smaller than it takes under any compression -- and the search stops
    with that diagnosis rather than wandering down the negative axis.

    Otherwise the search walks down the negative axis in geometric magnitude and
    pairs the first pressure that changes the sign with the compression floor
    itself. Keeping the floor as the upper endpoint, rather than reflecting the
    search about zero, is what stops a root in the sliver of pressure around
    zero from falling between two searches that each stopped short of it.

    A solid stretched far enough reaches its tensile spinodal, past which its
    equation of state has no volume root and the walk raises. That is a wall in
    the middle of a decade rather than at its edge, so the walk does not stop
    there: :func:`_approach_tensile_wall` bisects into the decade to look for a
    root on the near side of it. Without that step the last factor of ten before
    failure -- where a solid on the verge of fracture actually sits -- would be
    reported as unreachable.

    A fluid has no tension branch at all -- van der Waals rejects a non-positive
    pressure outright, and a phase mixing one in inherits that -- so the walk
    ends at its first step with nothing reached. The resulting exception is
    reported rather than swallowed: "this phase cannot be stretched" is the
    useful answer, and it reaches the caller as the reason the volume was
    unattainable.

    :param f: Residual, decreasing in pressure, whose root is sought.
    :type f: Callable[[float], float]
    :param seed: Positive pressure in Pa to start the compression search from.
    :type seed: float
    :param floor: Smallest positive pressure in Pa the search resolves; also the
                  upper endpoint of any bracket found under tension.
    :type floor: float
    :param ceiling: Largest pressure in Pa the compression search may try.
    :type ceiling: float
    :param tension_ceiling: Largest tension in Pa, as a magnitude, the search may
                            try.
    :type tension_ceiling: float
    :param growth: Factor by which each step widens the search.
    :type growth: float
    :return: Bracket ``(lo, hi)`` with ``f(lo) * f(hi) <= 0``, possibly spanning
             zero. The two are equal when the seed itself is the root.
    :rtype: tuple[float, float]
    :raises ValueError: If neither branch brackets a root.
    """
    try:
        return _bracket(f, seed, floor, ceiling, growth)
    except ValueError as e:
        # Bound to a second name so it outlives the except block, which unbinds
        # ``e``; the tension branch reports it as the other half of the failure.
        compression_failure = e

    try:
        f_floor = float(f(floor))
    except (ArithmeticError, ValueError) as e:
        raise ValueError(
            f"{compression_failure} The residual could not be evaluated at "
            f"{floor} Pa either, so the tension branch was not searched: {e}"
        ) from compression_failure

    if f_floor > 0.0:
        raise ValueError(
            f"{compression_failure} The residual is still positive at {floor} "
            "Pa, and it only grows as the pressure falls, so no tension "
            "reaches the target either.")

    magnitude = floor
    reached = None
    while magnitude <= tension_ceiling:
        try:
            if float(f(-magnitude)) >= 0.0:
                return -magnitude, floor
            reached = magnitude
        except (ArithmeticError, ValueError) as e:
            if reached is None:
                raise ValueError(
                    f"{compression_failure} The phase has no state under tension "
                    f"at all -- its equation of state already fails at "
                    f"{-magnitude} Pa -- so it cannot be stretched to the target "
                    f"volume: {e}") from compression_failure
            found = _approach_tensile_wall(f, reached, magnitude)
            if found is not None:
                return -found, floor
            raise ValueError(
                f"{compression_failure} Under tension the phase fails somewhere "
                f"between {-reached} and {-magnitude} Pa without ever reaching "
                f"the target volume: {e}") from compression_failure
        magnitude *= growth

    raise ValueError(
        f"{compression_failure} The residual had not changed sign by "
        f"{-tension_ceiling} Pa, the largest tension searched.")


def _clamp_bracket(X_min: num, X_max: num) -> tuple[float, float]:
    """Move a composition bracket strictly inside (0, 1).

    An ideal entropy of mixing puts a logarithmic singularity of ``dG`` at each
    pure endmember, so a bracket that reaches one cannot be evaluated there.
    Pulling the endpoints in by ``_EPS_CLAMP`` costs far less composition than
    any equilibrium resolves and leaves the root untouched.

    :param X_min: Lower bracket bound in [0, 1].
    :type X_min: num
    :param X_max: Upper bracket bound in [0, 1].
    :type X_max: num
    :return: Clamped bracket ``(lo, hi)`` with ``0 < lo < hi < 1``.
    :rtype: tuple[float, float]
    :raises ValueError: If the bracket is empty, inverted, outside [0, 1], or
                        collapses once clamped.
    """
    if not (0.0 <= X_min < X_max <= 1.0):
        raise ValueError(
            f"Invalid composition bracket [{X_min}, {X_max}]: "
            "require 0 <= X_min < X_max <= 1.")
    lo = max(float(X_min), _EPS)
    hi = min(float(X_max), 1.0 - _EPS)
    if lo >= hi:
        raise ValueError(
            f"Composition bracket [{X_min}, {X_max}] collapses once its "
            f"endpoints are moved inside (0, 1) by {_EPS}.")
    return lo, hi


class phase(ABC):
    """Abstract base class for phases.

    Defines the interface every phase model must provide, independent of the
    Gibbs energy formalism behind it (regular solution, one-fluid with a mixing
    rule, sublattice model, ...). Downstream algorithms -- the common tangent
    construction, the stable sequence, the univariant search -- are written
    against this interface alone and must never branch on the concrete class.

    Composition is always the mole fraction ``X`` of :attr:`component1`, so that
    ``X = 0`` is pure :attr:`component2`. Implementations are free to derive
    their properties however they like, but must remain internally consistent:
    ``dG`` and ``d2G`` are the first and second composition derivatives of ``G``,
    and ``mu1``/``mu2`` are the intercepts of the tangent to ``G`` at ``X = 1``
    and ``X = 0`` respectively.

    The other thermodynamic potentials are exposed as functions of their own
    natural variables: :meth:`F` of ``(T, V, X)``, :meth:`H` of ``(S, P, X)``
    and :meth:`U` of ``(S, V, X)``. Composition is a natural variable of all of
    them and is listed last, after the variables the transform changes.

    Several methods are implemented here rather than declared, because they
    follow from the abstract ones alone and so are the same for every model:
    :meth:`parabolic_approxn_at`, :meth:`min_range` and the bracketed root
    :meth:`_min_in` behind it follow from ``G``, ``dG`` and ``d2G``; the
    Legendre transforms :meth:`F`, :meth:`H` and :meth:`U`, and
    the inversions :meth:`P_at_V`, :meth:`T_at_S` and :meth:`T_at_S_V` they rest
    on, follow from ``G``, ``V`` and ``S``. A model therefore earns all three
    remaining potentials by supplying its entropy. Everything else is abstract.

    :ivar component1: First endmember component; ``X`` counts this one.
    :ivar component2: Second endmember component.
    """

    component1: component
    component2: component

    @abstractmethod
    def G(self, X: num, P: num, T: num) -> num:
        """Compute molar Gibbs free energy of the phase.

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
        ...

    @abstractmethod
    def V(self, X: num, P: num, T: num) -> num:
        """Compute molar volume of the phase at composition.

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
        ...

    @abstractmethod
    def S(self, X: num, P: num, T: num) -> num:
        """Compute molar entropy of the phase.

        Must be the temperature derivative of the Gibbs energy the same object
        reports, ``S = -(∂G/∂T)_{P,X}``. The Legendre transforms in :meth:`H`
        and :meth:`U` treat ``S`` and ``T`` as a conjugate pair on that
        assumption, and an entropy belonging to some other Gibbs energy would
        make them silently wrong rather than merely inaccurate.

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
        ...

    @abstractmethod
    def Cp(self, X: num, T: num) -> num:
        """Compute molar heat capacity of the phase at composition.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param T: Temperature in K.
        :type T: num
        :return: Molar heat capacity in J/(mol·K).
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        ...

    @abstractmethod
    def dG(self, X: num, P: num, T: num) -> num:
        """Compute first derivative of Gibbs free energy with respect to composition.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Composition derivative ∂G/∂X in J/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        ...

    @abstractmethod
    def d2G(self, X: num, P: num, T: num) -> num:
        """Compute second derivative of Gibbs free energy with respect to composition.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Composition second derivative ∂²G/∂X² in J/mol.
        :rtype: num
        :raises ValueError: If X < 0 or X > 1.
        """
        ...

    @abstractmethod
    def dG_mixed(self, X: num, P: num, T: num) -> num:
        """Compute composition derivative of the mixing-only Gibbs energy.

        This is ``dG`` with the pure component chemical potential difference
        removed, i.e. the derivative the phase would have if its two endmembers
        were degenerate in energy. It is what locates the miscibility gap
        independently of where the endmembers sit.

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
        ...

    @abstractmethod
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
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    def inflection_point_1(self, P: num, T: num) -> Optional[num]:
        """Compute composition of the lower spinodal point.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Lower composition where ∂²G/∂X² = 0, or None if the phase has
                 no miscibility gap at (P, T).
        :rtype: Optional[num]
        """
        ...

    @abstractmethod
    def inflection_point_2(self, P: num, T: num) -> Optional[num]:
        """Compute composition of the upper spinodal point.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Upper composition where ∂²G/∂X² = 0, or None if the phase has
                 no miscibility gap at (P, T).
        :rtype: Optional[num]
        """
        ...

    @abstractmethod
    def is_one_canyon(self, P: num, T: num) -> bool:
        """Check whether the phase has a single Gibbs energy minimum.

        The critical point counts as one canyon: the two minima have merged, so
        there is a single (inflectional) minimum and no tie line to draw. This
        is the complement of the condition under which
        :meth:`inflection_point_1` and :meth:`inflection_point_2` return
        spinodal compositions, up to that shared boundary.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: True if a single canyon exists.
        :rtype: bool
        """
        ...

    @abstractmethod
    def intersection_with(self, ph: phase, P: num, T: num) -> Optional[np.ndarray[num]]:
        """Find compositions where the Gibbs energies of two phases are equal.

        Implementations may only assume that ``ph`` satisfies this interface.
        A closed-form solution that relies on the other phase sharing the
        caller's formalism must check for that and raise rather than read
        attributes the interface does not promise.

        :param ph: Second phase to intersect with.
        :type ph: phase
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Array of intersection compositions in [0, 1], or None if no phase.
        :rtype: Optional[np.ndarray[num]]
        """
        ...

    @abstractmethod
    def minima(self, P: num, T: num) -> np.ndarray:
        """Find the compositions of every interior Gibbs energy minimum.

        One entry per canyon that holds a stationary point, in ascending
        composition order: two across a resolved miscibility gap, one for a
        single canyon, and none at all when ``dG`` keeps its sign over every
        canyon, which is the phase whose lowest energy sits on an endmember.

        The count is part of the answer, which is why this is one array rather
        than one method per minimum. A two-canyon phase tilted far enough by its
        endmembers loses the stationary point in its upper canyon while the gap
        itself is still there; that phase reports a single composition, where a
        per-minimum accessor could only raise and be mistaken for a phase with
        no gap at all. Callers must therefore check the length rather than
        unpack a fixed number of entries.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Ascending compositions in (0, 1) at which ``dG`` vanishes, one
                 per canyon holding a stationary point; empty if none does.
        :rtype: np.ndarray
        """
        ...

    @abstractmethod
    def minima_mixed(self, P: num, T: num) -> np.ndarray:
        """Find the compositions of every mixing-only Gibbs energy minimum.

        As :meth:`minima`, but for :meth:`dG_mixed`: the endmembers are treated
        as degenerate in energy, so these are the compositions the miscibility
        gap would take on an untilted curve. The tilt does not move the tie
        line, so this array is what seeds a self-tangent solve -- see
        :func:`model.solvers.solver._self_tangent` -- and it keeps both entries
        of a gap where :meth:`minima` may have lost one.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Ascending compositions in (0, 1) at which ``dG_mixed``
                 vanishes, one per canyon holding a stationary point; empty if
                 none does.
        :rtype: np.ndarray
        """
        ...

    def parabolic_approxn_at(self, X: num, P: num, T: num) -> np.polynomial.Polynomial:
        """Compute the parabolic (quadratic) approximation of G at a composition.

        Taylor expansion: G(x) ≈ G(X) + dG(X)·(x-X) + ½·d²G(X)·(x-X)²

        Written in terms of ``G``, ``dG`` and ``d2G`` only, so it holds for any
        phase model and is not overridden by implementations.

        :param X: Reference composition in [0, 1].
        :type X: num
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Polynomial in the unshifted coordinate x.
        :rtype: np.polynomial.Polynomial
        """
        return np.polynomial.Polynomial([
            self.G(X, P, T) - self.dG(X, P, T)*X + 0.5*self.d2G(X, P, T)*X**2,
            self.dG(X, P, T) - self.d2G(X, P, T)*X,
            0.5*self.d2G(X, P, T)
        ])

    def min_range(self, P: num, T: num, X_min: num, X_max: num) -> num:
        """Find composition of a Gibbs energy minimum in a composition bracket.

        Finds the root of ``dG`` in (X_min, X_max) using Brent's method, by way
        of :meth:`_min_in`, and turns an absent root into an exception: a caller
        naming a bracket has asserted that a minimum is in it. Callers that want
        the count instead want :meth:`minima`.

        Written in terms of ``dG`` only, so it holds for any phase model and is
        not overridden by implementations.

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
        X = self._min_in(self.dG, P, T, X_min, X_max)
        if X is None:
            lo, _ = _clamp_bracket(X_min, X_max)
            sign = "positive" if self.dG(lo, P, T) > 0.0 else "negative"
            raise ValueError(
                f"Gibbs energy has no stationary point in [{X_min}, {X_max}] at "
                f"P={P}, T={T}: dG is {sign} across the whole bracket, so the "
                "minimum over it lies on an endpoint.")
        return X

    def _min_in(self, dG_f: Callable[[num, num, num], num],
                P: num, T: num, X_min: num, X_max: num) -> Optional[num]:
        """Locate the stationary point of a composition derivative in a bracket.

        The one root-finding step behind both :meth:`min_range` and the arrays
        :meth:`minima` and :meth:`minima_mixed` return. It is written against a
        derivative passed in rather than against ``dG`` alone so that the
        mixing-only curve is walked by the same code as the full one: the two
        differ only in whether the endmember tilt is present, and duplicating
        the bracketing for each is what let the per-minimum accessors this
        interface used to carry drift apart from one another.

        An absent root is a result, not a failure. A canyon whose derivative
        keeps its sign end to end has its minimum on a boundary rather than
        inside, which is an ordinary state of a tilted phase, so it is reported
        as None and left to the caller to interpret. A malformed bracket is a
        different matter and still raises.

        :param dG_f: Composition derivative to find the root of, called as
                     ``dG_f(X, P, T)``.
        :type dG_f: Callable[[num, num, num], num]
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param X_min: Lower bracket bound in [0, 1].
        :type X_min: num
        :param X_max: Upper bracket bound in [0, 1].
        :type X_max: num
        :return: Composition where ``dG_f`` vanishes, or None if it keeps its
                 sign across the whole bracket.
        :rtype: Optional[num]
        :raises ValueError: If the bracket is empty, inverted, outside [0, 1],
                            or collapses when clamped.
        """
        lo, hi = _clamp_bracket(X_min, X_max)
        f_lo = float(dG_f(lo, P, T))
        f_hi = float(dG_f(hi, P, T))
        if f_lo * f_hi > 0.0:
            return None
        if f_lo == 0.0:
            return lo
        if f_hi == 0.0:
            return hi
        return brentq(lambda X: dG_f(X, P, T), lo, hi)

    # -----------------------------------------------------------------
    # Inversions onto the natural variables of the other potentials
    # -----------------------------------------------------------------

    def P_at_V(self, X: num, V: num, T: num) -> num:
        """Find the pressure at which the phase takes a given molar volume.

        The inverse of :meth:`V` in its pressure argument, and the step that
        makes ``V`` usable as an independent variable: ``F = G - PV`` is a
        Legendre transform only when ``P`` is the pressure the phase actually
        has at that volume.

        The inversion is numerical, and unavoidably so. ``V`` is assembled from
        the endmember equations of state through a mixing rule, and a general
        EOS has no analytic inverse -- a cubic root here, a bracketed search
        there -- so no closed form survives the mixing. What is closed form is
        everything built on the result: once ``P`` is known, :meth:`F` and
        :meth:`U` are algebra.

        Molar volume decreases monotonically with pressure in any mechanically
        stable phase, so the bracket from :func:`_bracket_pressure` holds exactly
        one root. The search starts from the ideal gas estimate ``RT/V``, which
        sets the right order of magnitude for a fluid and merely costs a few
        extra widening steps for a solid.

        The returned pressure may be negative. A condensed phase stretched past
        the volume it takes at zero pressure is under tension, which is a state
        its equation of state describes and which the Helmholtz energy at that
        volume requires; see :func:`_bracket_pressure`. How far the phase can be
        stretched is the equation of state's business, not this method's: beyond
        the tensile spinodal there is no volume root, and the search stops there
        of its own accord. A fluid cannot be stretched at all, and a volume
        larger than it takes at the lowest pressure searched is reported as
        unattainable.

        Written in terms of ``V`` only, so it holds for any phase model and is
        not overridden by implementations.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param V: Target molar volume in m³/mol.
        :type V: num
        :param T: Temperature in K.
        :type T: num
        :return: Pressure in Pa at which the phase has molar volume ``V``,
                 negative if that state is under tension.
        :rtype: num
        :raises ValueError: If ``V`` is not positive, or if no pressure the
                            search can reach, in compression or in tension,
                            gives the phase that volume.
        """
        if V <= 0.0:
            raise ValueError(f"Molar volume must be positive; got V={V}")

        lo_limit, hi_limit = _P_BOUNDS

        def residual(P: float) -> float:
            return float(self.V(X, P, T)) - float(V)

        seed = float(np.clip(R * T / V, lo_limit, hi_limit))
        try:
            lo, hi = _bracket_pressure(residual, seed, lo_limit, hi_limit)
        except ValueError as e:
            raise ValueError(
                f"No pressure in [{-_TENSION_CEILING}, {hi_limit}] Pa gives the "
                f"phase a molar volume of {V} m³/mol at X={X}, T={T}: {e}") from e
        if lo == hi:
            return lo
        return brentq(residual, lo, hi)

    def T_at_S(self, X: num, S: num, P: num) -> num:
        """Find the temperature at which the phase takes a given molar entropy.

        The inverse of :meth:`S` in its temperature argument, and what makes
        ``S`` usable as an independent variable in :meth:`H`.

        Molar entropy increases monotonically with temperature wherever the heat
        capacity is positive, so the bracket holds exactly one root.

        Written in terms of ``S`` only, so it holds for any phase model and is
        not overridden by implementations.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param S: Target molar entropy in J/(mol·K).
        :type S: num
        :param P: Pressure in Pa.
        :type P: num
        :return: Temperature in K at which the phase has molar entropy ``S``.
        :rtype: num
        :raises ValueError: If no temperature within the search bounds gives the
                            phase that entropy.
        """
        lo_limit, hi_limit = _T_BOUNDS

        def residual(T: float) -> float:
            return float(self.S(X, P, T)) - float(S)

        try:
            lo, hi = _bracket(residual, _T_SEED, lo_limit, hi_limit)
        except ValueError as e:
            raise ValueError(
                f"No temperature in [{lo_limit}, {hi_limit}] K gives the phase a "
                f"molar entropy of {S} J/(mol·K) at X={X}, P={P}: {e}") from e
        if lo == hi:
            return lo
        return brentq(residual, lo, hi)

    def T_at_S_V(self, X: num, S: num, V: num) -> num:
        """Find the temperature at which the phase has a given entropy and volume.

        The inversion :meth:`U` needs. Fixing both ``S`` and ``V`` determines
        the state, but neither :meth:`P_at_V` nor :meth:`T_at_S` alone can find
        it: the pressure that produces the volume depends on temperature, and
        the temperature that produces the entropy depends on pressure.

        Rather than solve the pair simultaneously, the two are nested -- the
        pressure is eliminated at each trial temperature by :meth:`P_at_V`, so
        the outer problem is the one-dimensional search for the temperature at
        which the phase, held at volume ``V``, has entropy ``S``. Nesting keeps
        both searches monotone and bracketed, which a simultaneous solve on
        ``(P, T)`` would not be: the two variables differ by several orders of
        magnitude, and a Newton step on them is badly scaled. Entropy along a
        constant-volume path increases with temperature whenever the isochoric
        heat capacity is positive, which is the outer monotonicity.

        Written in terms of ``S`` and ``V`` only, so it holds for any phase model
        and is not overridden by implementations.

        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :param S: Target molar entropy in J/(mol·K).
        :type S: num
        :param V: Molar volume in m³/mol held fixed along the search.
        :type V: num
        :return: Temperature in K at which the phase at volume ``V`` has molar
                 entropy ``S``.
        :rtype: num
        :raises ValueError: If no temperature within the search bounds puts the
                            phase at that entropy and volume together.
        """
        lo_limit, hi_limit = _T_BOUNDS

        def residual(T: float) -> float:
            return float(self.S(X, self.P_at_V(X, V, T), T)) - float(S)

        try:
            lo, hi = _bracket(residual, _T_SEED, lo_limit, hi_limit)
        except ValueError as e:
            raise ValueError(
                f"No temperature in [{lo_limit}, {hi_limit}] K puts the phase at "
                f"molar entropy {S} J/(mol·K) and molar volume {V} m³/mol "
                f"together at X={X}: {e}") from e
        if lo == hi:
            return lo
        return brentq(residual, lo, hi)

    # -----------------------------------------------------------------
    # The other thermodynamic potentials, in their natural variables
    # -----------------------------------------------------------------

    def F(self, T: num, V: num, X: num) -> num:
        """Compute molar Helmholtz free energy in its natural variables.

        The Legendre transform of ``G`` that trades pressure for volume,

        .. math::
            F(T, V, X) = G(X, P, T) - P V,
            \\qquad V = \\left(\\frac{\\partial G}{\\partial P}\\right)_{T,X}

        evaluated at the pressure :meth:`P_at_V` reports for this volume. Its
        differential is ``dF = -S dT - P dV + (mu_1 - mu_2) dX``, so the
        transform is correct exactly when ``-(∂F/∂V)_{T,X}`` returns the
        pressure that went into it and ``-(∂F/∂T)_{V,X}`` returns :meth:`S`.

        Written in terms of ``G`` and ``V`` alone, so it holds for any phase
        model and is not overridden by implementations.

        :param T: Temperature in K.
        :type T: num
        :param V: Molar volume in m³/mol.
        :type V: num
        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :return: Molar Helmholtz free energy in J/mol.
        :rtype: num
        :raises ValueError: If X is outside [0, 1], or if no pressure gives the
                            phase the requested volume at this temperature.
        """
        P = self.P_at_V(X, V, T)
        return self.G(X, P, T) - P * V

    def H(self, S: num, P: num, X: num) -> num:
        """Compute molar enthalpy in its natural variables.

        The Legendre transform of ``G`` that trades temperature for entropy,

        .. math::
            H(S, P, X) = G(X, P, T) + T S,
            \\qquad S = -\\left(\\frac{\\partial G}{\\partial T}\\right)_{P,X}

        evaluated at the temperature :meth:`T_at_S` reports for this entropy.
        Its differential is ``dH = T dS + V dP + (mu_1 - mu_2) dX``, so the
        transform is correct exactly when ``(∂H/∂S)_{P,X}`` returns the
        temperature that went into it and ``(∂H/∂P)_{S,X}`` returns :meth:`V`.

        Written in terms of ``G`` and ``S`` alone, so it holds for any phase
        model and is not overridden by implementations.

        :param S: Molar entropy in J/(mol·K).
        :type S: num
        :param P: Pressure in Pa.
        :type P: num
        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :return: Molar enthalpy in J/mol.
        :rtype: num
        :raises ValueError: If X is outside [0, 1], or if no temperature gives
                            the phase the requested entropy at this pressure.
        """
        T = self.T_at_S(X, S, P)
        return self.G(X, P, T) + T * S

    def U(self, S: num, V: num, X: num) -> num:
        """Compute molar internal energy in its natural variables.

        The double Legendre transform of ``G``, trading temperature for entropy
        and pressure for volume at once,

        .. math::
            U(S, V, X) = G(X, P, T) + T S - P V,

        evaluated at the ``(P, T)`` that :meth:`T_at_S_V` and :meth:`P_at_V`
        report for this entropy and volume. Its differential is
        ``dU = T dS - P dV + (mu_1 - mu_2) dX``, so the transform is correct
        exactly when ``(∂U/∂S)_{V,X}`` returns the temperature and
        ``-(∂U/∂V)_{S,X}`` the pressure that went into it.

        Written in terms of ``G``, ``V`` and ``S`` alone, so it holds for any
        phase model and is not overridden by implementations.

        :param S: Molar entropy in J/(mol·K).
        :type S: num
        :param V: Molar volume in m³/mol.
        :type V: num
        :param X: Mole fraction of component 1 in [0, 1].
        :type X: num
        :return: Molar internal energy in J/mol.
        :rtype: num
        :raises ValueError: If X is outside [0, 1], or if no state reaches the
                            requested entropy and volume together.
        """
        T = self.T_at_S_V(X, S, V)
        P = self.P_at_V(X, V, T)
        return self.G(X, P, T) + T * S - P * V

    @abstractmethod
    def __eq__(self, other: object) -> bool:
        """Compare two phases by value.

        Equality must be symmetric: ``tangent_list.between`` identifies phases
        with ``==``, and an ordering-dependent answer there would attribute a
        tangent to a phase it does not connect. Implementations should return
        ``NotImplemented`` for objects they do not recognise, so that Python
        falls back to identity comparison.

        :param other: The object to compare against.
        :type other: object
        :return: True when the two phases describe the same thermodynamics.
        :rtype: bool
        """
        ...

    @abstractmethod
    def __repr__(self) -> str:
        """Return a representation naming the model and its parameters.

        :return: Human-readable description of the phase.
        :rtype: str
        """
        ...
