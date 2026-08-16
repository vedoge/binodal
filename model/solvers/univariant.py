from __future__ import annotations

# Aliased: ``sys`` is the name this package gives a binary_system argument.
import sys as _sys
from typing import Any

import numpy as np

from model.curves.curve_tracer import CurveTracer
from model.curves.track import Track
from model.thermo import binary_phase, binary_system

from .common_tangent import common_tangent
from .solver import _pairwise_tangents, _self_tangent
from .tangent_list import tangent_list

type num = np.number[Any]

NOT_COINCIDENT = np.inf
"""Error returned when fewer than two distinct tangents exist to compare."""

COINCIDENCE_TOL = 1.0
"""Default coincidence threshold in J/mol.

``config.TOLERANCE`` is not used here. The coincidence error grows steeply away
from the univariant curve -- over a window spanning gigapascals it can move by
hundreds of J/mol within a few kilopascals of pressure -- so a threshold of
1e-3 J/mol describes a channel only tens of pascals wide, narrower than the
1-D minimiser inside :class:`~model.curves.curve_tracer.CurveTracer` resolves,
and the march loses the curve. One J/mol is five orders of magnitude below any
thermodynamically meaningful energy difference and leaves the channel wide
enough to follow.
"""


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
    """

    phases: tuple[binary_phase, binary_phase, binary_phase]

    def __init__(self, ph1: binary_phase, ph2: binary_phase, ph3: binary_phase):
        """Initialize the coincidence field for a phase triple.

        :param ph1: First phase.
        :type ph1: binary_phase
        :param ph2: Second phase (may repeat ph1 or ph3).
        :type ph2: binary_phase
        :param ph3: Third phase.
        :type ph3: binary_phase
        """
        self.phases = (ph1, ph2, ph3)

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
            tangents += _admissible_tangents(ph_a, ph_b, P, T)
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

    def _distinct_pairs(self) -> list[tuple[binary_phase, binary_phase]]:
        """List the distinct unordered phase pairs drawn from the triple.

        :return: One entry per distinct pair; three when all phases differ, two
                 when one phase is repeated.
        :rtype: list[tuple[binary_phase, binary_phase]]
        """
        pairs: list[tuple[binary_phase, binary_phase]] = []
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


def _admissible_tangents(ph1: binary_phase, ph2: binary_phase,
                         P: num, T: num) -> tangent_list:
    """Collect the admissible common tangents connecting two phases.

    A filtered view of the pairwise scan in :mod:`model.solvers.solver`, giving
    the tangents a phase equilibrium could actually be built on rather than every
    tangent the solver can find. Three things separate it from
    :func:`~model.solvers.solver._pairwise_tangents`:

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
    :type ph1: binary_phase
    :param ph2: Second phase, or the same phase for a self-tangent.
    :type ph2: binary_phase
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: Admissible tangents, empty if there are none.
    :rtype: tangent_list
    """
    admissible = tangent_list()
    if ph1 == ph2:
        try:
            candidates = _self_tangent(ph1, P, T)
        except ValueError:
            # _self_tangent reports a gap it cannot bridge, and a direct caller
            # wants to hear about that. Here it is one more (P, T) with nothing
            # to contribute, which is the ordinary case across most of a window.
            return admissible
    else:
        candidates = _pairwise_tangents(ph1, ph2, P, T)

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
    P, T = tangent.P, tangent.T
    slope = tangent.slope()

    # Each phase is tested against the *other* foot, which is the one that has
    # to have reached across its gap.
    sides = ((tangent.ph1, tangent.x2, +1.0), (tangent.ph2, tangent.x1, -1.0))
    for phase, X_far, direction in sides:
        if phase.is_one_canyon(P, T):
            continue
        X_spinodal_1 = phase.inflection_point_1(P, T)
        X_spinodal_2 = phase.inflection_point_2(P, T)
        if not (X_spinodal_1 < X_far < X_spinodal_2):
            continue
        # G(1) - G(0) for this phase: the chord joining its two endmembers.
        chord = phase.component1.mu(P, T) - phase.component2.mu(P, T)
        if direction * (slope - chord) > 0.0:
            return False
    return True


def _min_pair_mismatch(tangents: tangent_list) -> float:
    """Find the smallest disagreement between any two distinct tangents.

    Two tangents are compared by evaluating both lines at the two ends of their
    combined composition span and taking the root of the summed squared gaps.
    Using the span rather than a single point is what makes the measure faithful:
    two lines can agree closely at one composition while diverging badly across
    the range over which they are supposed to describe the same equilibrium.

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
    smallest = NOT_COINCIDENT
    for i in range(len(tangents) - 1):
        t1 = tangents[i]
        for j in range(i + 1, len(tangents)):
            t2 = tangents[j]
            if t1.same_as(t2):
                continue
            X_lo = min(t1.x1, t2.x1)
            X_hi = max(t1.x2, t2.x2)
            mismatch = np.hypot(t1.value_at(X_lo) - t2.value_at(X_lo),
                                t1.value_at(X_hi) - t2.value_at(X_hi))
            smallest = min(smallest, float(mismatch))
    return smallest


def trace_univariants(
    sys: binary_system,
    window: tuple[num, num, num, num],
    resolution: tuple[num, num],
    *,
    tol: num = COINCIDENCE_TOL,
    **tracer_kwargs: Any,
) -> list[Track]:
    """Trace every univariant curve of a system over a (P, T) window.

    Two families of phase triple are searched, following the Java reference.
    First each ordered pair (i, j) of distinct phases as the triple (i, i, j),
    which tracks the miscibility gap of phase i coinciding with a tangent to
    phase j. Then each combination of three distinct phases. Every returned
    track is tagged with the triple that produced it.

    The same curve can be returned under more than one triple: the coincidence
    of one phase's miscibility gap with a tangent to another is found by
    (i, i, j) and by (j, j, i) alike, since both collect the tangent that does
    the coinciding. The tracks are left as they are, tagged with the triple that
    found them, rather than merged -- which of them to draw is a question for the
    stability pass, not for the search.

    :param sys: Binary system whose phases are to be searched.
    :type sys: binary_system
    :param window: Search box (P_min, T_min, P_max, T_max) in Pa and K.
    :type window: tuple[num, num, num, num]
    :param resolution: Marching step (pixel_width, pixel_height) in Pa and K.
    :type resolution: tuple[num, num]
    :param tol: Error below which a point counts as on the curve, in J/mol
                (default: :data:`COINCIDENCE_TOL`).
    :type tol: num
    :param tracer_kwargs: Further keyword arguments forwarded to
                          :class:`~model.curves.curve_tracer.CurveTracer`.
    :return: Traced univariant curves, each tagged with its phase triple.
    :rtype: list[Track]
    """
    tracks: list[Track] = []
    for triple in _phase_triples(sys):
        field = univariant(*triple)
        tracer = CurveTracer(field, window, resolution, tol=tol, **tracer_kwargs)
        for track in tracer.trace():
            track.phases = triple
            tracks.append(track)
    return tracks


def _phase_triples(
    sys: binary_system,
) -> list[tuple[binary_phase, binary_phase, binary_phase]]:
    """Enumerate the phase triples that can support a univariant curve.

    :param sys: Binary system whose phases are to be combined.
    :type sys: binary_system
    :return: Triples of the form (i, i, j) for i != j, followed by (i, j, k)
             for i < j < k.
    :rtype: list[tuple[binary_phase, binary_phase, binary_phase]]
    """
    n = len(sys)
    triples = [(sys[i], sys[i], sys[j])
               for i in range(n) for j in range(n) if i != j]
    triples += [(sys[i], sys[j], sys[k])
                for i in range(n)
                for j in range(i + 1, n)
                for k in range(j + 1, n)]
    return triples


if __name__ == "__main__":
    _sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
