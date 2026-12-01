"""Stable sequence along the composition axis at fixed (P, T).

The lower convex hull of a set of Gibbs energy curves is, read left to right, an
alternating sequence of single-phase stretches and two-phase coexistences. This
module records that sequence (:class:`stable_sequence`) and constructs it by a
greedy gift-wrapping walk (:func:`find_stability`), a port of ``Sequence.java``
from the BinaryApplet code.

The walk depends only on the abstract phase/tangent interfaces -- ``G`` and
``intersection_with`` on the phase side, ``slope``, ``mu_2`` and the feet on the
tangent side -- so it is indifferent to the equation of state or solution model
underneath.
"""

from __future__ import annotations

import sys as _sys
from bisect import bisect_right
from typing import Any, Iterator, NamedTuple, Optional, Union

import numpy as np

from config import TOLERANCE
from model.thermo.phase import phase
from model.thermo.system import binary_system

from .common_tangent import common_tangent
from .tangent_list import tangent_list

type num = np.number[Any]

# A stable stretch of the composition axis is held either by a single phase or
# by a two-phase coexistence (a common tangent).
type stable_object = Union[phase, common_tangent]


class segment(NamedTuple):
    """One stable stretch of the composition axis.

    :ivar stable: The phase or coexistence that is stable over the stretch.
    :ivar X: Composition at which this stretch begins (its left endpoint).
    """

    stable: stable_object
    X: num


class stable_sequence:
    """Ordered record of what is stable across composition at fixed (P, T).

    Holds the stable phases and coexistences in the order they are encountered
    walking from X = 0 to X = 1, together with the compositions at which the
    stable assemblage changes. Entries alternate phase, tangent, phase, ...: a
    single-phase field runs until a common tangent takes over at its ``x1``, the
    coexistence spans the tangent, and the phase on the far side takes over at
    ``x2``.

    The first segment always begins at X = 0. The last segment has no recorded
    end: it runs to X = 1, so the final entry of :attr:`X` is a tangency point
    rather than 1.0.

    Instances are normally built by :func:`find_stability` rather than assembled
    by hand.

    :ivar P: Pressure in Pa.
    :ivar T: Temperature in K.
    :ivar segments: Stable stretches in order of increasing composition.
    """

    P: num
    T: num
    segments: list[segment]

    def __init__(self, P: num, T: num):
        """Initialize an empty sequence at a state point.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        """
        self.P = P
        self.T = T
        self.segments = []

    @property
    def stable(self) -> list[stable_object]:
        """Stable phases and coexistences in order of increasing composition.

        :return: The stable object of each segment, ordered left to right.
        :rtype: list[stable_object]
        """
        return [seg.stable for seg in self.segments]

    @property
    def X(self) -> list[num]:
        """Compositions at which the stable assemblage changes.

        Parallel to :attr:`stable`: ``X[i]`` is where ``stable[i]`` takes over.

        :return: Non-decreasing list of compositions, beginning with 0.0.
        :rtype: list[num]
        """
        return [seg.X for seg in self.segments]

    def add(self, stable: stable_object, X: num) -> None:
        """Append a stable stretch beginning at a composition.

        :param stable: Phase or common tangent that becomes stable at X.
        :type stable: stable_object
        :param X: Composition at which the stretch begins, in [0, 1].
        :type X: num
        :raises TypeError: If ``stable`` is neither a phase nor a common tangent.
        :raises ValueError: If X lies outside [0, 1] or precedes the previous
            segment, either of which would mean the walk moved backwards.
        """
        if not isinstance(stable, (phase, common_tangent)):
            raise TypeError(
                "A stable_sequence holds phase and common_tangent "
                f"objects; received {type(stable)}.")
        if not (0.0 <= X <= 1.0):
            raise ValueError(f"Composition out of range: got {X}.")
        if self.segments and X < self.segments[-1].X:
            raise ValueError(
                f"Segments must be ordered by composition: {X} follows "
                f"{self.segments[-1].X}.")
        self.segments.append(segment(stable, X))

    def clear(self) -> None:
        """Discard every segment, leaving the sequence empty."""
        self.segments.clear()

    def bounds(self, i: int) -> tuple[num, num]:
        """Return the composition interval spanned by a segment.

        The last segment runs to X = 1, since the walk records only the
        composition at which each stretch begins.

        :param i: Index of the segment.
        :type i: int
        :return: (X_start, X_end) of the segment.
        :rtype: tuple[num, num]
        :raises IndexError: If i is out of range.
        """
        X_start = self.segments[i].X
        if i in (-1, len(self.segments) - 1):
            return X_start, 1.0
        return X_start, self.segments[i + 1].X

    def at(self, X: num) -> stable_object:
        """Return whatever is stable at a composition.

        A composition sitting exactly on a boundary belongs to the segment it
        opens, so the tangency point ``x1`` reports the coexistence rather than
        the single phase that preceded it.

        :param X: Composition in [0, 1].
        :type X: num
        :return: The phase or coexistence stable at X.
        :rtype: stable_object
        :raises ValueError: If X lies outside [0, 1] or the sequence is empty.
        """
        if not (0.0 <= X <= 1.0):
            raise ValueError(f"Composition out of range: got {X}.")
        if not self.segments:
            raise ValueError("The sequence is empty; nothing is stable in it.")
        return self.segments[bisect_right(self.X, X) - 1].stable

    def tangents(self) -> tangent_list:
        """Return the stable coexistences, in order of increasing composition.

        :return: The common tangents that lie on the lower convex hull.
        :rtype: tangent_list
        """
        return tangent_list(
            seg.stable for seg in self.segments
            if isinstance(seg.stable, common_tangent))

    def phases(self) -> list[phase]:
        """Return the stable single-phase fields, in order of increasing composition.

        A phase appears once per stretch it holds, so a phase stable on both
        sides of a miscibility gap appears twice.

        :return: The phases that lie on the lower convex hull.
        :rtype: list[phase]
        """
        return [seg.stable for seg in self.segments
                if isinstance(seg.stable, phase)]

    def __len__(self) -> int:
        """Return the number of segments.

        :return: Number of stable stretches.
        :rtype: int
        """
        return len(self.segments)

    def __getitem__(self, i: int) -> segment:
        """Get the i-th segment.

        :param i: Index in the segment list.
        :type i: int
        :return: Segment at index i.
        :rtype: segment
        :raises IndexError: If i is out of range.
        """
        return self.segments[i]

    def __iter__(self) -> Iterator[segment]:
        """Iterate over segments from low to high composition.

        :return: Iterator over segments.
        :rtype: Iterator[segment]
        """
        return iter(self.segments)

    def __repr__(self) -> str:
        """Return string representation of the sequence.

        :return: String with the state point and the segment boundaries.
        :rtype: str
        """
        return (f"stable_sequence(P={self.P}, T={self.T}, "
                f"n={len(self.segments)}, X={self.X})")


def find_stability(sys: binary_system, tangents: Optional[tangent_list],
                   P: num, T: num) -> stable_sequence:
    """Construct the stable sequence by greedy gift-wrapping.

    Walks the lower convex hull from the X = 0 edge. The phase with the lowest
    Gibbs energy at that edge opens the sequence; from there each step wraps onto
    the tangent that leaves the currently stable phase with the steepest descent,
    and the phase at the far end of that tangent becomes stable in its turn. The
    walk stops when no tangent leaves the current phase at or beyond the
    composition already reached, which means that phase holds out to X = 1.

    Wrapping onto the most negative slope is what makes the walk greedy and
    correct: among the tangents leaving a stable phase, the one that drops
    fastest is the one no other tangent can pass below.

    Every tangent in ``tangents`` has its ``stable`` flag rewritten -- set on the
    ones selected, cleared on the rest -- so the flags describe this state point
    only and repeated calls do not accumulate.

    Invalid tangents (those whose solve did not converge onto a common tangent)
    are skipped: their compositions are ``NO_COMMON_TANGENT`` and carry no
    geometry to wrap onto.

    :param sys: Binary system supplying the candidate phases.
    :type sys: binary_system
    :param tangents: Candidate common tangents, or None for a system whose
        tangents have not been built.
    :type tangents: Optional[tangent_list]
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: The stable sequence at (P, T).
    :rtype: stable_sequence
    :raises ValueError: If the system holds no phases, or if the walk fails to
        terminate (which would mean a tangent was selected twice).
    """
    if sys is None or len(sys) == 0:
        raise ValueError(
            "Cannot find the stable sequence of a system with no phases.")

    sequence = stable_sequence(P, T)
    for tangent in tangents or ():
        tangent.stable = False

    current_phase = first_stable_phase(sys, P, T)
    sequence.add(current_phase, 0.0)
    if not tangents:
        return sequence

    # Each step consumes a distinct tangent: the walk leaves at x2, and every
    # later step demands a start at or beyond that, which the consumed tangent
    # (starting at x1 < x2) can no longer satisfy. One extra pass confirms
    # exhaustion, so falling out of the loop means that reasoning was violated.
    for _ in range(len(tangents) + 1):
        next_tangent = _next_stable_tangent(
            tangents, current_phase, sequence.X[-1])
        if next_tangent is None:
            return sequence
        next_tangent.stable = True
        sequence.add(next_tangent, next_tangent.x1)
        sequence.add(next_tangent.ph2, next_tangent.x2)
        current_phase = next_tangent.ph2

    raise ValueError(
        f"Gift-wrapping did not terminate after {len(tangents)} steps at "
        f"P={P}, T={T}: a tangent was selected more than once, so the walk is "
        "cycling rather than advancing along the composition axis.")


def first_stable_phase(sys: binary_system, P: num, T: num) -> phase:
    """Find the phase with the lowest Gibbs energy at the X = 0 edge.

    Ties at the edge are broken away from it, since two curves meeting at X = 0
    say nothing there about which is stable just inside. The comparison is made
    halfway to the first intersection of the two curves -- a composition
    guaranteed to lie in the stretch before they cross -- or at X = 0.5 when they
    do not intersect.

    :param sys: Binary system supplying the candidate phases.
    :type sys: binary_system
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: The phase stable at the X = 0 edge.
    :rtype: phase
    :raises ValueError: If the system holds no phases.
    """
    if sys is None or len(sys) == 0:
        raise ValueError(
            "Cannot find the first stable phase of a system with no phases.")

    phases = list(sys)
    first = phases[0]
    for candidate in phases[1:]:
        difference = candidate.G(0.0, P, T) - first.G(0.0, P, T)
        if difference < -TOLERANCE:
            first = candidate
        elif difference <= TOLERANCE:
            X_check = _tie_break_X(candidate, first, P, T)
            if candidate.G(X_check, P, T) < first.G(X_check, P, T):
                first = candidate
    return first


def _next_stable_tangent(tangents: tangent_list, ph: phase,
                         X: num) -> Optional[common_tangent]:
    """Select the tangent to wrap onto from the currently stable phase.

    Considers the valid tangents that begin on ``ph`` at a composition at or
    beyond ``X``, and returns the first one of smallest (most negative) slope.

    Ties in slope are broken on ``mu_2``, the intercept of the tangent line at
    X = 0: two parallel tangents leaving the same phase are ordered by which line
    sits lower, and the lower one is the one on the hull. Tangents tied on both
    are collinear, and the one reaching the larger ``x2`` is selected. Ties are
    resolved within TOLERANCE rather than exactly, so that two tangents that are
    degenerate up to solver noise are not ordered by that noise.

    :param tangents: Candidate common tangents.
    :type tangents: tangent_list
    :param ph: Currently stable phase, which the tangent must begin on.
    :type ph: phase
    :param X: Composition already reached; tangents starting before it are
        behind the walk and are skipped.
    :type X: num
    :return: Tangent to wrap onto, or None if the phase holds out to X = 1.
    :rtype: Optional[common_tangent]
    """
    best: Optional[common_tangent] = None
    for tangent in tangents:
        if not tangent.valid:
            continue
        if tangent.ph1 != ph:
            continue
        if tangent.x1 < X:
            continue
        if best is None or _wraps_tighter(tangent, best):
            best = tangent
    return best


def _wraps_tighter(candidate: common_tangent, best: common_tangent) -> bool:
    """Test whether a tangent supersedes the best one found so far.

    Next to a three-phase reaction, the tangents from one phase to the other two
    lie on one line to within TOLERANCE. Taking the farther foot keeps the walk
    from stopping on the middle phase: when that phase is just off the hull, its
    onward tangent starts behind the walk, and the walk would otherwise skip to
    a tangent far above the true hull.

    :param candidate: Tangent under consideration.
    :type candidate: common_tangent
    :param best: Best tangent found so far in the scan.
    :type best: common_tangent
    :return: True if the candidate descends more steeply, descends equally
        steeply along a strictly lower line, or is collinear with ``best`` and
        reaches farther along the composition axis.
    :rtype: bool
    """
    difference = candidate.slope() - best.slope()
    if difference < -TOLERANCE:
        return True
    if difference > TOLERANCE:
        return False
    difference = candidate.mu_2() - best.mu_2()
    if difference < -TOLERANCE:
        return True
    if difference > TOLERANCE:
        return False
    return bool(candidate.x2 > best.x2)


def _tie_break_X(ph1: phase, ph2: phase,
                 P: num, T: num) -> num:
    """Choose a composition at which to compare two curves that meet at X = 0.

    :param ph1: First phase.
    :type ph1: phase
    :param ph2: Second phase.
    :type ph2: phase
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: Half the first interior intersection of the two curves, or 0.5 if
        they do not intersect strictly inside (0, 1).
    :rtype: num
    """
    intersections = ph1.intersection_with(ph2, P, T)
    if intersections is not None:
        for X in intersections:
            if 0.0 < X < 1.0:
                return 0.5 * X
    return 0.5


if __name__ == "__main__":
    _sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
