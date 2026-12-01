from __future__ import annotations

# Aliased: ``sys`` is the name this package gives a binary_system argument.
import sys as _sys
from collections import OrderedDict
from typing import Any, Literal, Optional

import numpy as np
from numpy.typing import NDArray
from scipy.constants import R
from scipy.optimize import brentq
from scipy.special import expit, logit

from config import (CONTINUATION_MERGE_U, CONTINUATION_PIN_1MX,
                    CONTINUATION_PIN_U_LO, CONTINUATION_SHARED_FOOT_XTOL,
                    CONTINUATION_UNPIN_1MX, CONTINUATION_UNPIN_U_LO,
                    SOLVE_U_MAX, SOLVE_U_MIN, UNIVARIANT_TANGENT_CACHE_SIZE)
from model.curves.continuation import continuation_tracer, trace_method
from model.curves.curve_tracer import CurveTracer
from model.curves.track import Track
from model.thermo import phase, binary_system

from .common_tangent import _dmu_du, common_tangent
from .envelope import supports
from .slope_tangent import slope_tangents
from .tangent_list import tangent_list

type num = np.number[Any]

NOT_COINCIDENT = np.inf
"""Error returned when fewer than two distinct tangents exist to compare."""

from config import UNIVARIANT_ERROR_TOL as COINCIDENCE_TOL
# COINCIDENCE_TOL (three-phase coincidence threshold, J/mol) is defined in
# :mod:`config`; the Java applet ran it at 1e-3, tightened from the 1.0 used
# here because its tracer resolved a narrower channel.


class tangent_cache:
    """Admissible tangents of phase pairs, memoised by (P, T) for one system.

    Every triple of a system is built from the same few phase pairs, and its
    error field is assembled from their tangents. The seed scan samples every
    triple at the same grid points (see :meth:`CurveTracer._scan_line
    <model.curves.curve_tracer.CurveTracer._scan_line>`), so one cache shared by
    all of a system's triples solves each pair once per grid point instead of
    once per triple. Example 7's seven triples draw on nine ordered pairs;
    example 10's fifty on thirty-six.

    The key is the *ordered* pair: :func:`_admissible_tangents` seeds its solves
    from the order of its arguments and can return a different set of tangents
    for the swapped pair, so a swapped lookup would change results. Phases are
    keyed by identity, and each entry keeps its phases alive, so an identity
    cannot be reused while its entry exists. The least recently used entries
    are dropped beyond :data:`config.UNIVARIANT_TANGENT_CACHE_SIZE`.

    :ivar size: Most entries kept.
    """

    size: int

    def __init__(self, size: int = UNIVARIANT_TANGENT_CACHE_SIZE):
        """Create an empty cache.

        :param size: Most entries kept (default:
                     :data:`config.UNIVARIANT_TANGENT_CACHE_SIZE`).
        :type size: int
        """
        self.size = size
        self._entries: OrderedDict[tuple[int, int, float, float],
                                   tuple[phase, phase, tangent_list]] = OrderedDict()

    def tangents(self, ph1: phase, ph2: phase, P: num, T: num) -> tangent_list:
        """Return the admissible tangents between two phases, solving on a miss.

        :param ph1: First phase.
        :type ph1: phase
        :param ph2: Second phase, or the same phase for a self-tangent.
        :type ph2: phase
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: As :func:`_admissible_tangents`. The list is shared with later
                 lookups and must not be modified.
        :rtype: tangent_list
        """
        key = (id(ph1), id(ph2), float(P), float(T))
        entry = self._entries.get(key)
        if entry is not None:
            self._entries.move_to_end(key)
            return entry[2]
        tangents = _admissible_tangents(ph1, ph2, P, T)
        self.put(ph1, ph2, P, T, tangents)
        return tangents

    def put(self, ph1: phase, ph2: phase, P: num, T: num,
            tangents: tangent_list) -> None:
        """Store the admissible tangents of an ordered pair at (P, T).

        For solves made elsewhere -- the parallel map trace solves each pair on
        the edge grid in its own work unit, ahead of the triples that use it.
        The caller vouches that ``tangents`` is what :func:`_admissible_tangents`
        returns for these arguments, with its phases bound to ``ph1`` and ``ph2``.

        :param ph1: First phase.
        :type ph1: phase
        :param ph2: Second phase, or the same phase for a self-tangent.
        :type ph2: phase
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param tangents: The pair's admissible tangents there.
        :type tangents: tangent_list
        """
        key = (id(ph1), id(ph2), float(P), float(T))
        self._entries[key] = (ph1, ph2, tangents)
        self._entries.move_to_end(key)
        if len(self._entries) > self.size:
            self._entries.popitem(last=False)

    def __len__(self) -> int:
        """Return the number of entries held.

        :return: Entry count.
        :rtype: int
        """
        return len(self._entries)


class univariant:
    """Three-phase coincidence error field over (P, T).

    Three phases coexist when the tangent shared by each pair of them is one and
    the same line. This class measures the failure of that condition: at a given
    (P, T) it collects every common tangent among the three phases, compares each
    distinct pair of tangents, and reports the smallest disagreement found. The
    result is non-negative and vanishes on the univariant curve, which is exactly
    the contract :class:`~model.curves.curve_tracer.CurveTracer` expects of an
    ``ErrorField``, so an instance can be handed to the tracer directly.

    Passing the same phase twice is meaningful and is how the miscibility gap of
    one phase is tracked against a tangent to another: the repeated phase
    contributes its self-tangent.

    The error is an energy in J/mol. The Java reference returns the sum of
    squares instead; taking the root here keeps the field commensurate with
    :meth:`~model.solvers.common_tangent.common_tangent.E` and with
    ``config.TOLERANCE``, so one tolerance means the same thing throughout.

    :ivar phases: The three phases whose coincidence is being measured.
    :ivar cache: Pairwise tangents shared with the system's other triples, or
                 None to solve every pair afresh.
    """

    phases: tuple[phase, phase, phase]
    cache: Optional[tangent_cache]

    def __init__(self, ph1: phase, ph2: phase, ph3: phase,
                 cache: Optional[tangent_cache] = None):
        """Initialize the coincidence field for a phase triple.

        :param ph1: First phase.
        :type ph1: phase
        :param ph2: Second phase (may repeat ph1 or ph3).
        :type ph2: phase
        :param ph3: Third phase.
        :type ph3: phase
        :param cache: Pairwise tangents shared with the system's other triples
                      (default: None, no sharing).
        :type cache: Optional[tangent_cache]
        """
        self.phases = (ph1, ph2, ph3)
        self.cache = cache

    def tangents(self, P: num, T: num) -> tangent_list:
        """Collect every common tangent among the three phases at fixed (P, T).

        Each distinct pair drawn from the triple is visited once. Repeating a
        phase in the triple therefore collapses two of the three pairs into one,
        leaving that phase's self-tangent and the single connecting tangent
        rather than a duplicated pair.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Every admissible tangent among the three phases.
        :rtype: tangent_list
        """
        tangents = tangent_list()
        for ph_a, ph_b in self._distinct_pairs():
            tangents += (_admissible_tangents(ph_a, ph_b, P, T) if self.cache is None
                         else self.cache.tangents(ph_a, ph_b, P, T))
        return tangents

    def error(self, P: num, T: num) -> float:
        """Compute the three-phase coincidence error at (P, T).

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Smallest disagreement between two distinct tangents, in J/mol,
                 or :data:`NOT_COINCIDENT` if fewer than two distinct tangents
                 exist there.
        :rtype: float
        """
        return _min_pair_mismatch(self.tangents(P, T))

    def __call__(self, P: num, T: num) -> float:
        """Evaluate the error field, so the instance satisfies ``ErrorField``.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: The coincidence error at (P, T) in J/mol.
        :rtype: float
        """
        return self.error(P, T)

    def _distinct_pairs(self) -> list[tuple[phase, phase]]:
        """List the distinct unordered phase pairs drawn from the triple.

        :return: One entry per distinct pair; three when all phases differ, two
                 when one phase is repeated.
        :rtype: list[tuple[phase, phase]]
        """
        pairs: list[tuple[phase, phase]] = []
        for i, j in ((0, 1), (0, 2), (1, 2)):
            ph_a, ph_b = self.phases[i], self.phases[j]
            if any((ph_a == p and ph_b == q) or (ph_a == q and ph_b == p)
                   for p, q in pairs):
                continue
            pairs.append((ph_a, ph_b))
        return pairs

    def __repr__(self) -> str:
        """Return string representation of the coincidence field.

        :return: String naming the three phases.
        :rtype: str
        """
        return f"univariant(phases={self.phases})"


def _admissible_tangents(ph1: phase, ph2: phase,
                         P: num, T: num) -> tangent_list:
    """Collect the admissible common tangents connecting two phases.

    A filtered view of the pairwise scan in
    :func:`~model.solvers.slope_tangent.slope_tangents`, giving the tangents a
    phase equilibrium could actually be built on rather than every tangent the
    solver can find. Three things separate it from that scan:

    * it dispatches on whether the two phases are the same, so a phase passed
      twice gives the self-tangent bridging its miscibility gap;
    * it drops tangents that did not solve, and tangents that a phase's own gap
      supersedes (see :func:`_is_valid_tangent`);
    * it is total. Every outcome is an empty list, never an exception. That is
      what this module needs: the coincidence error is evaluated across a whole
      (P, T) window, most of which has no tangent of any kind, and
      :class:`~model.curves.curve_tracer.CurveTracer` cannot minimise over a
      function that raises.

    :func:`~model.solvers.solver.build_tangents` deliberately does *not* go
    through here. The hull construction has to see metastable tangents in order
    to rank them, and deciding global stability is its job, not this filter's.

    :param ph1: First phase.
    :type ph1: phase
    :param ph2: Second phase, or the same phase for a self-tangent.
    :type ph2: phase
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: Admissible tangents, empty if there are none.
    :rtype: tangent_list
    """
    admissible = tangent_list()
    # Equal by value is treated as the same phase, as the self-tangent case:
    # slope_tangents tells the cases apart by identity.
    try:
        candidates = slope_tangents(ph1, ph1 if ph1 == ph2 else ph2, P, T)
    except ArithmeticError:
        # A canyon that cannot be inverted is one more (P, T) with nothing to
        # contribute, which is the ordinary case across most of a window.
        return admissible

    for tangent in candidates:
        if tangent.valid and _is_valid_tangent(tangent):
            admissible += tangent
    return admissible


def _is_valid_tangent(tangent: common_tangent) -> bool:
    """Reject a tangent that a phase's own miscibility gap supersedes.

    When a tangent reaches so far that its far foot lands between the spinodal
    points of the phase at its near foot, it has been drawn clear across that
    phase's miscibility gap. The gap spans the same compositions with a tangent
    of its own, and where the two compete the self-tangent is the lower line, so
    the construction describes a metastable assemblage rather than an
    equilibrium. Comparing the tangent's slope against the phase's endmember
    chord is what picks out the orientation in which that is the case; both feet
    are tested, one against each phase, with opposite inequalities because the
    left phase is undercut by a steeper self-tangent and the right phase by a
    shallower one.

    Such a tangent is a genuine solution of the tangency equations and is not
    undercut by either Gibbs curve -- it is rejected for being beaten by another
    tangent, not for being geometrically wrong. That makes this a cheap local
    stand-in for the hull walk, usable where running the full hull at every
    (P, T) would be too expensive, and not a replacement for it.

    :param tangent: Tangent to test; must already be solved and valid.
    :type tangent: common_tangent
    :return: True if the tangent is a physically admissible equilibrium tangent.
    :rtype: bool
    """
    return _is_admissible(tangent.ph1, tangent.x1, tangent.ph2, tangent.x2,
                          tangent.slope(), tangent.P, tangent.T)


def _is_admissible(ph1: phase, x1: num, ph2: phase, x2: num, slope: num,
                   P: num, T: num, tol: num = COINCIDENCE_TOL) -> bool:
    """Test a tangent line, given by its feet and slope, against both phases' gaps.

    The test behind :func:`_is_valid_tangent`, taking the tangent apart so a
    caller that holds the feet and the line without a solved
    :class:`~model.solvers.common_tangent.common_tangent` -- the continuation
    tracer -- can apply the very same criterion.

    Only a foot inside one of the phase's unstable stretches -- between two
    adjacent canyons -- has reached across a gap. For a phase with two canyons
    that is anywhere between them; for one with more, a foot inside a middle
    canyon is a tangency to that canyon and is left alone.

    The slope is compared against the endmember chord with a tolerance, not
    exactly. Where a phase's own self-tangent *is* the line -- the three-phase
    line of a curve on which that phase's gap and another phase coexist -- the
    two agree to rounding, and an exact comparison then accepts or rejects on
    the sign of that rounding: example 5's Olivine-Liquid-Olivine curve flipped
    between the two from one point to the next. A line only counts as beaten by
    the self-tangent when it is steeper (or shallower) by more than ``tol``.

    :param ph1: Phase at the left foot.
    :type ph1: phase
    :param x1: Left foot composition.
    :type x1: num
    :param ph2: Phase at the right foot.
    :type ph2: phase
    :param x2: Right foot composition, not below ``x1``.
    :type x2: num
    :param slope: Slope of the tangent line, dG/dX, in J/mol.
    :type slope: num
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :param tol: Margin in J/mol by which the slope must pass the chord before
                the tangent counts as superseded (default:
                :data:`COINCIDENCE_TOL`, the tolerance the curve is traced to).
    :type tol: num
    :return: True if the tangent is a physically admissible equilibrium tangent.
    :rtype: bool
    """
    # Each phase is tested against the *other* foot, which is the one that has
    # to have reached across its gap.
    sides = ((ph1, x2, +1.0), (ph2, x1, -1.0))
    for ph, X_far, direction in sides:
        canyons = ph.canyons(P, T)
        if len(canyons) <= 1:
            continue
        # An unstable stretch between two adjacent canyons: the spinodals of
        # one gap. For two canyons that is the whole span between them; with
        # more, a foot inside a middle canyon is a genuine tangency there, not
        # a reach across a gap -- the middle foot of a three-phase line within
        # one phase (see _phase_triples) lies in one.
        if not any(left[1] < X_far < right[0]
                   for left, right in zip(canyons[:-1], canyons[1:])):
            continue
        # G(1) - G(0) for this phase: the chord joining its two endmembers.
        # Read off the phase itself rather than its components' own mu, which
        # a phase with its own absolute energy scale (vdw_one_fluid_phase)
        # does not use.
        chord = ph.G(1.0, P, T) - ph.G(0.0, P, T)
        if direction * (slope - chord) > tol:
            return False
    return True


def _min_pair_mismatch(tangents: tangent_list) -> float:
    """Find the smallest disagreement between any two distinct tangents.

    Two tangents are compared by evaluating both lines at ``X = 0`` and
    ``X = 1`` -- the chemical potentials of the two components each line
    assigns -- and taking the root of the summed squared gaps. Three phases
    coexist exactly when the tangents between them give the same chemical
    potentials, so this is the condition itself rather than a proxy for it.

    The Java reference compares the lines at the two ends of their combined
    composition span instead. That is equivalent while the span is wide and
    fails when it collapses: two narrow tie lines at nearly the same
    composition agree at both ends of a span 1e-7 wide whatever their slopes,
    and example 7 traced a false three-phase curve out of pairs whose slopes
    differed by 7e4 J/mol but whose span-end mismatch was 4e-3 J/mol.

    Duplicate tangents are skipped, since a tangent agrees with a copy of itself
    perfectly and would otherwise report a coincidence that is not there.

    :param tangents: Tangents to compare; all must be valid, i.e. solved onto a
                     genuine common tangent. Global stability is not required and
                     is not knowable here -- a univariant curve is found from the
                     geometry of the tangents, and which stretches of it are
                     stable is decided afterwards by the hull construction.
    :type tangents: tangent_list
    :return: Smallest disagreement in J/mol, or :data:`NOT_COINCIDENT` if there
             is no pair of distinct tangents to compare.
    :rtype: float
    """
    return _best_pair(tangents)[0]


def _best_pair(tangents: tangent_list
               ) -> tuple[float, Optional[tuple[common_tangent, common_tangent]]]:
    """Find the two distinct tangents that agree most closely.

    The search behind :func:`_min_pair_mismatch`, returning the pair as well as
    their disagreement, so the line a univariant point stands on can be
    recovered from the same comparison that located the point.

    :param tangents: Tangents to compare; all must be valid.
    :type tangents: tangent_list
    :return: ``(mismatch, pair)``: the smallest disagreement in J/mol, or
             :data:`NOT_COINCIDENT`, and the pair of tangents that produced it,
             or None when there is no pair of distinct tangents to compare.
    :rtype: tuple[float, Optional[tuple[common_tangent, common_tangent]]]
    """
    smallest, best = NOT_COINCIDENT, None
    for i in range(len(tangents) - 1):
        t1 = tangents[i]
        for j in range(i + 1, len(tangents)):
            t2 = tangents[j]
            if t1.same_as(t2):
                continue
            mismatch = float(np.hypot(t1.value_at(0.0) - t2.value_at(0.0),
                                      t1.value_at(1.0) - t2.value_at(1.0)))
            if mismatch < smallest:
                smallest, best = mismatch, (t1, t2)
    return smallest, best


def _tag_stability(track: Track, sys: binary_system, field: univariant,
                   tol: num = COINCIDENCE_TOL) -> None:
    """Mark each point of a univariant track stable or metastable, in place.

    A univariant point is part of the equilibrium diagram only if the line its
    three phases share lies on the system's lower Gibbs-energy envelope -- if no
    phase in the *whole system*, not just the three coexisting ones, dips below
    it anywhere on the composition axis. The error field cannot see this: it
    compares tangents among the triple and never looks at a fourth phase. So a
    univariant curve continues straight through an invariant point, where a
    fourth phase starts to undercut it, and on past it along its metastable
    extension. This is what separates the two halves Schreinemakers' rules
    require of every curve through an invariant point.

    The shared line is recovered from the same comparison that put the point on
    the curve: the best-agreeing pair of tangents, whose two lines agree to
    within the tracer's tolerance, averaged at the two ends of the axis. A
    point where no such pair can be rebuilt is marked metastable, since there
    is no line to realise it.

    :param track: Track to tag; mutated in place.
    :type track: Track
    :param sys: The whole binary system, against every phase of which the line
                is tested.
    :type sys: binary_system
    :param field: The field that produced the track.
    :type field: univariant
    :param tol: Depth in J/mol a phase may reach below the line before the
                point counts as metastable (default: :data:`COINCIDENCE_TOL`).
                The three phases on the line touch it only to the tolerance the
                point was traced at, so this cannot be tighter than that.
    :type tol: num
    """
    for i, point in enumerate(track):
        track.stable[i] = _is_stable_at(sys, field, point.P, point.T, tol)


def _is_stable_at(sys: binary_system, field: univariant, P: num, T: num,
                  tol: num = COINCIDENCE_TOL) -> bool:
    """Decide whether one univariant point lies on the system's lower envelope.

    The per-point test of :func:`_tag_stability`: rebuild the shared line from
    the best-agreeing pair of tangents at (P, T) and ask whether any phase of
    the system undercuts it.

    :param sys: The whole binary system.
    :type sys: binary_system
    :param field: The field that produced the point.
    :type field: univariant
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :param tol: Depth in J/mol a phase may reach below the line.
    :type tol: num
    :return: True if the point is stable; False if it is metastable or no line
             can be rebuilt there.
    :rtype: bool
    """
    _, pair = _best_pair(field.tangents(P, T))
    if pair is None:
        return False
    slope, intercept = _shared_line(pair)
    return supports(sys, slope, intercept, P, T, tol)


def _shared_line(pair: tuple[common_tangent, common_tangent]) -> tuple[float, float]:
    """Recover the single line two coinciding tangents stand for.

    The two lines agree only to within the tolerance the univariant point was
    traced at, so neither is preferred: they are averaged at the two ends of
    the composition axis, which is where :func:`_min_pair_mismatch`'s
    comparison of them is anchored in spirit, and the averaged end values
    define the line.

    :param pair: Two valid, coinciding tangents.
    :type pair: tuple[common_tangent, common_tangent]
    :return: ``(slope, intercept)`` of the shared line in J/mol, the intercept
             being its value at ``X = 0``.
    :rtype: tuple[float, float]
    """
    at_0 = 0.5 * (float(pair[0].value_at(0.0)) + float(pair[1].value_at(0.0)))
    at_1 = 0.5 * (float(pair[0].value_at(1.0)) + float(pair[1].value_at(1.0)))
    return at_1 - at_0, at_0


# ---------------------------------------------------------------------------
# Continuation: the three-phase equations themselves
# ---------------------------------------------------------------------------

type pin = Optional[Literal["hi", "lo"]]
"""Which end of the composition axis a foot is pinned to, if any: ``"hi"`` at
:data:`_X_HI`, ``"lo"`` at :data:`_X_LO`, or None for a free foot."""


def _pin_coordinate(end: Literal["hi", "lo"]) -> float:
    """Logit coordinate of a pinned foot.

    :param end: The end of the axis the foot is pinned to.
    :type end: Literal["hi", "lo"]
    :return: :data:`config.SOLVE_U_MAX` or :data:`config.SOLVE_U_MIN`, the
             coordinates of :data:`_X_HI` and :data:`_X_LO`.
    :rtype: float
    """
    return SOLVE_U_MAX if end == "hi" else SOLVE_U_MIN


class univariant_equations:
    """The three-phase equilibrium equations, for continuation of a univariant curve.

    Three phases coexist when one line is tangent to all three Gibbs curves:
    every foot then has the same two chemical potentials, the line's values at
    ``X = 1`` and ``X = 0``. With the feet ``a, b, c`` and one free foot ``r``
    taken as reference, that is::

        μ₁(k) - μ₁(r) = 0,   μ₂(k) - μ₂(r) = 0      for each other free foot k

    four equations in pressure, temperature and the three feet's logit
    coordinates -- a curve. Each equation is divided by ``RT`` at the seed, so
    the residual is dimensionless and of order one per ``RT`` of mismatch.

    A foot whose tangency lies beyond float64 reach -- a line compound's, near
    ``X = 1`` -- is *pinned* at the end of the axis exactly as
    :attr:`~model.solvers.common_tangent.common_tangent.pinned` describes:
    only the chemical potential at that end is matched (``μ₁`` for a ``"hi"``
    pin, ``μ₂`` for ``"lo"``), and the foot's coordinate is held by the trivial
    equation ``u - u_pin = 0``. That keeps four equations in five unknowns
    whether or not a foot is pinned, so pinning and releasing a foot mid-track
    changes the equations but not the shape of the problem. Feet are pinned and
    released in :meth:`update`, on the thresholds in :mod:`config`.

    The Jacobian is analytic. Composition columns come from the Gibbs-Duhem
    relation through :func:`~model.solvers.common_tangent._dmu_du`; pressure and
    temperature columns from the partial molar volumes and entropies,
    :meth:`~model.thermo.phase.phase.phase.dmu_dP` and
    :meth:`~model.thermo.phase.phase.phase.dmu_dT`. Nothing here depends on the
    solution model behind the phases.

    :ivar field: The error field of the same curve, whose tangents seed it.
    :ivar phases: The phase at each foot, the shared foot in the middle.
    :ivar pins: The pin of each foot.
    :ivar energy_scale: ``RT`` at the seed, in J/mol: the energy one unit of
        residual stands for.
    """

    field: univariant
    phases: list[phase]
    pins: list[pin]
    energy_scale: float

    def __init__(self, field: univariant):
        """Bind the equations to a univariant field.

        :param field: The error field of the curve to follow.
        :type field: univariant
        """
        self.field = field
        self.phases = []
        self.pins = []
        self.energy_scale = 1.0
        self._rows: list[tuple[str, int]] = []
        self._ref = 0

    # -- curve_equations interface ---------------------------------------
    def seed(self, P: num, T: num) -> Optional[NDArray[np.float64]]:
        """Set up the equations from the best-agreeing pair of tangents at a seed.

        :param P: Pressure in Pa of a point within tolerance of the curve.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: The logit coordinates of the three feet, or None if no two
                 tangents there share a foot on a common phase.
        :rtype: Optional[NDArray[np.float64]]
        """
        _, pair = _best_pair(self.field.tangents(P, T))
        if pair is None:
            return None
        feet = _three_feet(pair)
        if feet is None or all(end is not None for _, _, end in feet):
            return None
        if feet[0][0] == feet[1][0] == feet[2][0]:
            # All three feet on one phase: any two of its three self-tangents
            # share a foot, so the shared one need not be the middle one. Order
            # the feet along the axis, so that the pairs stop_reason tests,
            # (0, 1) and (1, 2), are the two adjacent tie lines.
            feet.sort(key=lambda foot: foot[1])
        self.phases = [ph for ph, _, _ in feet]
        self.pins = [end for _, _, end in feet]
        self.energy_scale = float(R * T)
        self._layout()
        return np.array([_pin_coordinate(end) if end is not None else float(logit(X))
                         for _, X, end in feet])

    def F(self, P: num, T: num, u: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate the residual.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Logit coordinates of the three feet.
        :type u: NDArray[np.float64]
        :return: Four chemical-potential mismatches over ``RT`` and pin
                 residuals, zero on the curve.
        :rtype: NDArray[np.float64]
        """
        mu = self._potentials(P, T, u)
        r = self._ref
        out = np.empty(len(self._rows))
        for row, (kind, k) in enumerate(self._rows):
            if kind == "pin":
                out[row] = u[k] - _pin_coordinate(self.pins[k])
            else:
                i = 0 if kind == "mu1" else 1
                out[row] = (mu[k][i] - mu[r][i]) / self.energy_scale
        return out

    def jacobian(self, P: num, T: num, u: NDArray[np.float64]
                 ) -> tuple[NDArray[np.float64], NDArray[np.float64],
                            NDArray[np.float64]]:
        """Differentiate the residual analytically.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Logit coordinates of the three feet.
        :type u: NDArray[np.float64]
        :return: ``(dF/dP, dF/dT, dF/du)``, per Pa, per K and per logit unit.
        :rtype: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        """
        X = [self._composition(k, u) for k in range(3)]
        by_P = [ph.dmu_dP(X[k], P, T) for k, ph in enumerate(self.phases)]
        by_T = [ph.dmu_dT(X[k], P, T) for k, ph in enumerate(self.phases)]
        by_u = [(0.0, 0.0) if self.pins[k] is not None
                else _dmu_du(ph, float(u[k]), P, T)
                for k, ph in enumerate(self.phases)]

        n, r, scale = len(self._rows), self._ref, self.energy_scale
        dF_dP, dF_dT, dF_du = np.zeros(n), np.zeros(n), np.zeros((n, 3))
        for row, (kind, k) in enumerate(self._rows):
            if kind == "pin":
                dF_du[row, k] = 1.0
                continue
            i = 0 if kind == "mu1" else 1
            dF_dP[row] = (by_P[k][i] - by_P[r][i]) / scale
            dF_dT[row] = (by_T[k][i] - by_T[r][i]) / scale
            dF_du[row, k] += by_u[k][i] / scale
            dF_du[row, r] -= by_u[r][i] / scale
        return dF_dP, dF_dT, dF_du

    def energy_rows(self) -> NDArray[np.bool_]:
        """Mark the chemical-potential rows as energies and the pin rows as not.

        A pin row, ``u - u_pin``, is in logit units, so it is judged against
        the step tolerance rather than scaled by ``RT``.

        :return: One flag per residual row, True for a chemical-potential row.
        :rtype: NDArray[np.bool_]
        """
        return np.array([kind != "pin" for kind, _ in self._rows], dtype=bool)

    def stop_reason(self, P: num, T: num, u: NDArray[np.float64]) -> Optional[str]:
        """Report whether the three-phase curve ends at a converged point.

        It ends at a critical endpoint, where the miscibility gap holding two of
        its feet closes -- for a line with all three feet on one phase, where
        that phase has fewer than three canyons left -- and where either of its two tangents stops being
        admissible (:func:`_is_admissible`) -- the same test that removes such
        tangents from the error field.

        The gap is judged closed by the phase's own
        :meth:`~model.thermo.phase.phase.phase.is_one_canyon`, not only by the
        two feet meeting: the corrector converges onto the last few points
        before the endpoint with the feet still a thousandth of a logit unit
        apart, where the phase already has no spinodal and two feet cannot
        share a line, so waiting for them to merge overshoots onto a point no
        error field recognises.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Logit coordinates of the three feet.
        :type u: NDArray[np.float64]
        :return: ``"critical endpoint"``, ``"inadmissible"`` or None.
        :rtype: Optional[str]
        """
        for a, b in ((0, 1), (1, 2), (0, 2)):
            if self.phases[a] == self.phases[b] and (
                    abs(u[a] - u[b]) < CONTINUATION_MERGE_U
                    or self.phases[a].is_one_canyon(P, T)):
                return "critical endpoint"
        if self.phases[0] == self.phases[1] == self.phases[2] and \
                len(self.phases[0].canyons(P, T)) < 3:
            # All three feet on one phase: two of its canyons have merged, and
            # the line has lost a foot while the third canyon keeps the phase
            # from being one canyon.
            return "critical endpoint"
        slope, _ = self.record(P, T, u)
        for a, b in ((0, 1), (1, 2)):
            left, right = sorted((a, b), key=lambda k: u[k])
            if not _is_admissible(self.phases[left], self._composition(left, u),
                                  self.phases[right], self._composition(right, u),
                                  slope, P, T):
                return "inadmissible"
        return None

    def update(self, P: num, T: num, u: NDArray[np.float64]
               ) -> Optional[NDArray[np.float64]]:
        """Pin a foot that has reached float64's reach, or release one that has left it.

        A free foot near ``X = 1`` is pinned once ``1 - X`` falls below
        :data:`config.CONTINUATION_PIN_1MX`, and near ``X = 0`` once its
        coordinate falls below :data:`config.CONTINUATION_PIN_U_LO`. A pinned
        foot is released once its true tangency -- where the chemical potential
        it no longer matches meets the line -- lies back inside the reach by the
        wider unpinning margins. One foot always stays free, to carry the line.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Logit coordinates of the three feet at a converged point.
        :type u: NDArray[np.float64]
        :return: The new coordinates if any foot was pinned or released, else
                 None.
        :rtype: Optional[NDArray[np.float64]]
        """
        u = np.array(u, dtype=float)
        line = self._potentials(P, T, u)[self._ref]
        changed = False
        for k, ph in enumerate(self.phases):
            end = self.pins[k]
            if end is None:
                if sum(p is None for p in self.pins) == 1:
                    continue
                if float(expit(-u[k])) < CONTINUATION_PIN_1MX:
                    end = "hi"
                elif u[k] < CONTINUATION_PIN_U_LO:
                    end = "lo"
                else:
                    continue
                self.pins[k], u[k], changed = end, _pin_coordinate(end), True
            else:
                released = _released_foot(ph, end, line, P, T)
                if released is not None:
                    self.pins[k], u[k], changed = None, released, True
        if not changed:
            return None
        self._layout()
        return u

    def record(self, P: num, T: num, u: NDArray[np.float64]) -> tuple[float, float]:
        """Report the shared tangent line at a converged point.

        Read off the reference foot, which is always free, so the line never
        rests on a pinned foot's rounded chemical potential.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Logit coordinates of the three feet.
        :type u: NDArray[np.float64]
        :return: ``(slope, intercept)`` of the line in J/mol, the intercept being
                 its value at ``X = 0``.
        :rtype: tuple[float, float]
        """
        mu1, mu2 = self._potentials(P, T, u)[self._ref]
        return mu1 - mu2, mu2

    # -- internals -------------------------------------------------------
    def _layout(self) -> None:
        """Choose the reference foot and lay out the rows for the current pins."""
        free = [k for k, end in enumerate(self.pins) if end is None]
        self._ref = r = free[0]
        rows: list[tuple[str, int]] = []
        for k in free:
            if k != r:
                rows += [("mu1", k), ("mu2", k)]
        for k, end in enumerate(self.pins):
            if end is not None:
                rows += [("mu1" if end == "hi" else "mu2", k), ("pin", k)]
        self._rows = rows

    def _composition(self, k: int, u: NDArray[np.float64]) -> float:
        """Composition of foot k: its pinned end if pinned, else ``expit(u[k])``."""
        end = self.pins[k]
        return float(expit(u[k] if end is None else _pin_coordinate(end)))

    def _potentials(self, P: num, T: num, u: NDArray[np.float64]
                    ) -> list[tuple[float, float]]:
        """Both chemical potentials at each foot, in J/mol."""
        out = []
        for k, ph in enumerate(self.phases):
            X = self._composition(k, u)
            out.append((float(ph.mu1(X, P, T)), float(ph.mu2(X, P, T))))
        return out


def _three_feet(pair: tuple[common_tangent, common_tangent]
                ) -> Optional[list[tuple[phase, float, pin]]]:
    """Merge two coinciding tangents into the three feet of one line.

    The tangents share a foot on the phase they have in common, to within the
    tolerance the seed was found at; that foot goes in the middle.

    :param pair: Two valid, coinciding tangents.
    :type pair: tuple[common_tangent, common_tangent]
    :return: ``(phase, X, pin)`` for each foot, or None if no foot is shared
             within :data:`config.CONTINUATION_SHARED_FOOT_XTOL`.
    :rtype: Optional[list[tuple[phase, float, pin]]]
    """
    feet = [[(t.ph1, float(t.x1), "lo" if t.pinned == "lo" else None),
             (t.ph2, float(t.x2), "hi" if t.pinned == "hi" else None)]
            for t in pair]
    best = None
    for i, (ph_a, X_a, _) in enumerate(feet[0]):
        for j, (ph_b, X_b, _) in enumerate(feet[1]):
            if ph_a == ph_b and (best is None or abs(X_a - X_b) < best[0]):
                best = (abs(X_a - X_b), i, j)
    if best is None or best[0] > CONTINUATION_SHARED_FOOT_XTOL:
        return None
    _, i, j = best
    ph, X_a, end_a = feet[0][i]
    _, X_b, end_b = feet[1][j]
    end = end_a if end_a is not None else end_b
    shared = (ph, X_a if end is not None else 0.5 * (X_a + X_b), end)
    return [feet[0][1 - i], shared, feet[1][1 - j]]


def _released_foot(ph: phase, end: Literal["hi", "lo"],
                   line: tuple[float, float], P: num, T: num) -> Optional[float]:
    """Locate a pinned foot's true tangency, if it has come back within reach.

    A ``"hi"`` pin matches only ``μ₁``; the true foot is where ``μ₂`` meets the
    line too. On the convex canyon at the end of the axis ``μ₂`` falls with X,
    so the true foot lies beyond the pin while ``μ₂`` at the pin is still at or
    above the line, and inside it once ``μ₂`` there has dropped below. The
    ``"lo"`` case mirrors this with ``μ₁``, which rises with X.

    :param ph: The pinned phase.
    :type ph: phase
    :param end: The end it is pinned to.
    :type end: Literal["hi", "lo"]
    :param line: The line's ``(μ₁, μ₂)`` in J/mol.
    :type line: tuple[float, float]
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: The logit coordinate of the true foot if it lies within reach by
             the unpinning margin, else None.
    :rtype: Optional[float]
    """
    if end == "hi":
        def mismatch(v: float) -> float:
            return float(ph.mu2(float(expit(v)), P, T)) - line[1]
        start, step = SOLVE_U_MAX, -1.0
    else:
        def mismatch(v: float) -> float:
            return float(ph.mu1(float(expit(v)), P, T)) - line[0]
        start, step = SOLVE_U_MIN, 25.0

    if end == "hi" and mismatch(start) >= 0.0:
        return None
    if end == "lo" and mismatch(start) >= 0.0:
        return None
    near = start
    for _ in range(40):
        far = near + step
        if mismatch(far) > 0.0:
            break
        near = far
    else:
        return None
    root = float(brentq(mismatch, min(near, far), max(near, far)))
    if end == "hi":
        return root if float(expit(-root)) > CONTINUATION_UNPIN_1MX else None
    return root if root > CONTINUATION_UNPIN_U_LO else None


def trace_univariant_triple(
    sys: binary_system,
    triple: tuple[phase, phase, phase],
    window: tuple[num, num, num, num],
    resolution: tuple[num, num],
    *,
    tol: num = COINCIDENCE_TOL,
    method: trace_method = "continuation",
    cache: Optional[tangent_cache] = None,
    **tracer_kwargs: Any,
) -> list[Track]:
    """Trace and tag the univariant curves of one phase triple.

    One unit of :func:`trace_univariants`, and of the parallel map trace, which
    calls it per triple so the two cannot drift apart.

    With ``method="continuation"`` the curves are followed by
    :class:`~model.curves.continuation.continuation_tracer` on
    :class:`univariant_equations`, and every point it converged is tagged
    against the exact line it converged on. Points the marching tracer supplied
    instead -- a seed the equations could not be set up at, or a stretch the
    corrector failed on -- are tagged as :func:`_tag_stability` tags them. With
    ``method="march"`` the whole unit runs on the marching
    :class:`~model.curves.curve_tracer.CurveTracer`, the reference
    implementation.

    :param sys: The whole binary system, for stability tagging.
    :type sys: binary_system
    :param triple: The three phases, as :func:`_phase_triples` forms them.
    :type triple: tuple[phase, phase, phase]
    :param window: Search box (P_min, T_min, P_max, T_max) in Pa and K.
    :type window: tuple[num, num, num, num]
    :param resolution: Marching step (pixel_width, pixel_height) in Pa and K.
    :type resolution: tuple[num, num]
    :param tol: Error below which a point counts as on the curve, in J/mol.
    :type tol: num
    :param method: ``"continuation"`` (default) or ``"march"``.
    :type method: trace_method
    :param cache: Pairwise tangents shared with the system's other triples
                  (default: None, no sharing).
    :type cache: Optional[tangent_cache]
    :param tracer_kwargs: Further keyword arguments for the marching tracer.
    :return: The triple's tracks, each tagged with the triple and per-point
             stability.
    :rtype: list[Track]
    :raises ValueError: If ``method`` is not recognised.
    """
    field = univariant(*triple, cache=cache)
    tracks: list[Track] = []
    if method == "march":
        for track in CurveTracer(field, window, resolution, tol=tol,
                                 **tracer_kwargs).trace():
            track.phases = triple
            _tag_stability(track, sys, field, tol)
            tracks.append(track)
        return tracks
    if method != "continuation":
        raise ValueError(f"Unknown tracing method {method!r}; expected "
                         f"'continuation' or 'march'.")

    tracer = continuation_tracer(field, univariant_equations(field), window,
                                 resolution, tol=tol, **tracer_kwargs)
    for track, lines in tracer.trace_records():
        track.phases = triple
        for i, (point, line) in enumerate(zip(track, lines)):
            track.stable[i] = (
                _is_stable_at(sys, field, point.P, point.T, tol) if line is None
                else supports(sys, line[0], line[1], point.P, point.T, tol))
        tracks.append(track)
    return tracks


def trace_univariants(
    sys: binary_system,
    window: tuple[num, num, num, num],
    resolution: tuple[num, num],
    *,
    tol: num = COINCIDENCE_TOL,
    method: trace_method = "continuation",
    **tracer_kwargs: Any,
) -> list[Track]:
    """Trace every univariant curve of a system over a (P, T) window.

    Three families of phase triple are searched (see :func:`_phase_triples`).
    The first two follow the Java reference: each ordered pair (i, j) of
    distinct phases as the triple (i, i, j), which tracks the miscibility gap of
    phase i coinciding with a tangent to phase j, then each combination of three
    distinct phases. The third, (i, i, i), is a three-phase line inside one
    phase with three canyons. Every returned track is tagged with the triple
    that produced it.

    The same curve can be returned under more than one triple: the coincidence
    of one phase's miscibility gap with a tangent to another is found by
    (i, i, j) and by (j, j, i) alike, since both collect the tangent that does
    the coinciding. The tracks are left as they are, tagged with the triple that
    found them, rather than merged -- which of them to draw is a question for the
    stability pass, not for the search.

    The triples share one :class:`tangent_cache`, so the seed scans solve each
    phase pair once per grid point rather than once per triple.

    Each point is then tagged stable or metastable by :func:`_tag_stability`,
    against every phase of ``sys``: a univariant curve runs on through an
    invariant point along its metastable extension, and only the tag says which
    side of that point is part of the equilibrium diagram.

    :param sys: Binary system whose phases are to be searched.
    :type sys: binary_system
    :param window: Search box (P_min, T_min, P_max, T_max) in Pa and K.
    :type window: tuple[num, num, num, num]
    :param resolution: Marching step (pixel_width, pixel_height) in Pa and K.
    :type resolution: tuple[num, num]
    :param tol: Error below which a point counts as on the curve, in J/mol
                (default: :data:`COINCIDENCE_TOL`).
    :type tol: num
    :param method: ``"continuation"`` (default) to follow each curve by
                   predictor-corrector continuation, or ``"march"`` for the
                   marching reference tracer; see
                   :func:`trace_univariant_triple`.
    :type method: trace_method
    :param tracer_kwargs: Further keyword arguments forwarded to
                          :class:`~model.curves.curve_tracer.CurveTracer`.
    :return: Traced univariant curves, each tagged with its phase triple and
             with point-by-point stability.
    :rtype: list[Track]
    :raises ValueError: If ``method`` is not recognised.
    """
    tracks: list[Track] = []
    cache = tangent_cache()
    for triple in _phase_triples(sys):
        tracks += trace_univariant_triple(sys, triple, window, resolution,
                                          tol=tol, method=method, cache=cache,
                                          **tracer_kwargs)
    return tracks


def _phase_triples(
    sys: binary_system,
) -> list[tuple[phase, phase, phase]]:
    """Enumerate the phase triples that can support a univariant curve.

    A univariant curve is a line tangent to the system's Gibbs curves at three
    feet, and nothing limits how many of those feet one phase supplies: one per
    canyon it touches. So every multiset of three phases is searched -- one foot
    on each of three phases (i, j, k), two on one phase's miscibility gap and one
    on another (i, i, j), and all three on one phase (i, i, i). The last is a
    three-phase line inside a single phase with three canyons, such as the
    liquid-liquid-vapour line of a van der Waals one-fluid mixture, whose two
    liquids and vapour are all dips of one stable-root Gibbs curve; for a phase
    with at most two canyons it has no pair of distinct self-tangents to compare,
    and its error field is :data:`NOT_COINCIDENT` everywhere. A line touching a
    phase at more than three feet has more coexisting phases than a binary's
    univariant curve holds -- an invariant point -- and is not traced.

    The (i, i, i) triples come last, so the other two families are searched in
    the order they always were.

    :param sys: Binary system whose phases are to be combined.
    :type sys: binary_system
    :return: Triples of the form (i, i, j) for i != j, followed by (i, j, k)
             for i < j < k, followed by (i, i, i).
    :rtype: list[tuple[phase, phase, phase]]
    """
    n = len(sys)
    triples = [(sys[i], sys[i], sys[j])
               for i in range(n) for j in range(n) if i != j]
    triples += [(sys[i], sys[j], sys[k])
                for i in range(n)
                for j in range(i + 1, n)
                for k in range(j + 1, n)]
    triples += [(sys[i], sys[i], sys[i]) for i in range(n)]
    return triples


if __name__ == "__main__":
    _sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
