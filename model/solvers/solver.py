from __future__ import annotations

import numpy as np
from typing import Any

from .common_tangent import common_tangent
from .stable_sequence import find_stability, stable_sequence
from .tangent_list import tangent_list
from model.thermo import binary_system, phase

type num = np.number[Any]


def build_tangents(sys: binary_system, P: num, T: num) -> tangent_list:
    """Construct all possible common tangents for a system.

    Finds all pairwise tangents (including self-tangents) between phases in
    the system at fixed (P, T).

    The scan covers the upper triangle of the phase-pair matrix, diagonal
    included: a tangent between two phases is the same tangent whichever way
    round the pair is taken, so visiting both orders would return every tangent
    twice. The diagonal is the self-tangent case, and it is selected by index
    rather than by comparing the phases, since ``phase.__eq__`` compares
    by value -- two distinct but identical phases in the same system are still
    two entries to be paired, not one phase to be tangent to itself.

    What comes back is the raw catch: every tangent the solve produced, invalid
    and metastable ones included. That is deliberate. Deciding which of them are
    globally stable is :func:`convex_hull`'s job, and the hull walk has to see the
    metastable candidates in order to rank them, so filtering here would remove
    the very lines it selects between. Callers wanting a filtered view of a single
    pair -- and one that answers with an empty list rather than an exception --
    want :mod:`model.solvers.univariant` instead, which is where curve tracing
    needs it.

    :param sys: Binary system containing phases to analyze.
    :type sys: binary_system
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: List of common tangent lines.
    :rtype: tangent_list
    """
    tangents = tangent_list(tangents=None)
    for i, phase_i in enumerate(sys):
        for j in range(i, len(sys)):
            if i == j:
                tangents += _self_tangent(phase_i, P, T)
            else:
                tangents += _pairwise_tangents(phase_i, sys[j], P, T)

    return tangents


def _pairwise_tangents(ph1: phase, ph2: phase, P: num, T: num) -> tangent_list:
    """Construct common tangents between two distinct phases.

    :param ph1: First phase.
    :type ph1: phase
    :param ph2: Second phase.
    :type ph2: phase
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: List of common tangent lines.
    :rtype: tangent_list
    """
    tangents = tangent_list()
    # ``intersection_with`` already restricts its roots to the real interval
    # [0, 1], so no further filtering is needed here. What it does not promise is
    # that there are any: the interface allows None, and two curves that never
    # meet return an empty array. Either way there is no crossing to seed a
    # solve at, and the pair contributes nothing.
    intersections = ph1.intersection_with(ph2, P, T)
    if intersections is None or len(intersections) == 0:
        return tangents
    for i in intersections:
        x1 = _get_guess(ph1, ph2, i, P, T)
        x2 = _get_guess(ph2, ph1, i, P, T)
        checkpoint = i
        tangents += common_tangent(ph1, ph2, x1, x2, checkpoint, P, T)
    return tangents


def _get_guess(ph1: phase, ph2: phase, checkpoint: num, P: num, T: num) -> num:
    """Choose a seed composition on ``ph1`` for a tangent solve at a crossing.

    Where ``ph1`` is locally convex the checkpoint is already a usable seed. Where
    it is concave the checkpoint sits inside the unstable interval, and the seed
    has to be moved into one of the two canyons; which one is decided by the
    slopes. The two curves are equal at the crossing, so the phase with the
    greater slope there is the lower one to its left, and its tangent contact
    lies on that side.

    The seed must land *outside* the spinodal interval, since the whole reason
    for moving off the checkpoint is that no tangent foot can rest on a concave
    stretch. That is what fixes the two expressions: the lower canyon is
    (0, IP1) and the upper is (IP2, 1), so the midpoints of those intervals are
    ``0.5 * IP1`` and ``0.5 * (IP2 + 1)``. Halving the *upper* spinodal instead
    lands at ``0.5 * IP2``, which for any gap wider than a third of the axis is
    still inside the unstable interval.

    Concavity anywhere implies W_mix >= 2RT, so both spinodals resolve whenever
    this function needs them.

    :param ph1: Phase to seed a composition on.
    :type ph1: phase
    :param ph2: The phase ``ph1`` crosses at the checkpoint.
    :type ph2: phase
    :param checkpoint: Composition at which the two Gibbs curves cross.
    :type checkpoint: num
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: Seed composition in (0, 1).
    :rtype: num
    """
    # if in canyon: return the checkpoint
    # else: go to the middle of the canyon the contact belongs in
    if ph1.d2G(checkpoint, P, T) > 0:
        return checkpoint

    if ph1.dG(checkpoint, P, T) >= ph2.dG(checkpoint, P, T):
        # ph1 is the lower curve to the left of the crossing, so its contact is
        # on that side: the middle of the lower canyon (0, IP1).
        return 0.5*(ph1.inflection_point_1(P, T))
    else:
        # The mirror of the branch above: the middle of the upper canyon
        # (IP2, 1).
        return 0.5*(1.0 + ph1.inflection_point_2(P, T))


def _self_tangent(ph: phase, P: num, T: num) -> tangent_list:
    """
    Construct common tangent of a phase with itself.

    Self-tangent only exists when the phase has a miscibility gap (two-canyon structure).

    Seeded at the minima of the *mixing* part of the Gibbs energy, not at the
    minima of the curve itself and not at the spinodals.

    The tie line does not move when the two endmembers differ in chemical
    potential. Writing G as a linear term plus a mixing term, the linear part
    contributes equally to both common-tangent conditions -- equal slopes, and a
    chord slope matching them -- so it cancels from each, and the contact
    compositions depend only on the mixing model. ``minima_mixed`` has that same
    invariance, so its entries land on the answer whatever the endmembers do.

    ``minima`` does not. Its entries are stationary points of the tilted curve,
    and a large enough endmember offset pushes the upper one off the composition
    axis entirely, so the array comes back one entry short while the gap it was
    standing in is still there. Reading that as "no gap" drops a real two-phase
    field.

    The spinodals do not work either: they are where d²G vanishes, which is
    exactly where the Jacobian of the equal-chemical-potential system becomes
    singular, and a solve started there converges on the trivial solution
    x1 == x2 rather than on the tie line.

    The outermost two entries seed the solve. For the one-parameter model in use
    that is the whole array, since a gap has exactly two mixing minima; taking
    the ends rather than positions 0 and 1 is what keeps this correct for a
    solution model whose mixing curve has more canyons than two, where the
    widest pair is the tie line the hull walk will care about.

    :param ph: Phase to analyze.
    :type ph: phase
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: The phase's self-tangent, or an empty list if it has no miscibility gap.
    :rtype: tangent_list
    :raises ValueError: If the phase has a gap but no tangent spans it, or if it
                        reports a gap its mixing curve does not corroborate.
    """
    self_tangents = tangent_list()
    if ph.is_one_canyon(P, T):
        return self_tangents  # no miscibility gap exists
    X_mixed = ph.minima_mixed(P, T)
    if len(X_mixed) < 2:
        # A phase past its critical point has already returned above, so a gap
        # with fewer than two mixing minima is a phase disagreeing with itself
        # rather than a state with no tie line. Seeding a solve on one foot
        # would converge on the trivial x1 == x2; say so instead.
        raise ValueError(
            f"Phase reports a miscibility gap at P={P}, T={T} but its mixing "
            f"curve yields {len(X_mixed)} minima, so there are not two feet to "
            f"seed a self-tangent on:\n{str(ph)}")
    x1, x2 = float(X_mixed[0]), float(X_mixed[-1])
    # hardcoded for now - will change later when we have more stuff happening.
    checkpoint = 0.5
    tangent = common_tangent(ph, ph, x1, x2, checkpoint, P, T)
    if tangent.valid:
        self_tangents += tangent
        return self_tangents
    else:
        raise ValueError(
            f"""No common tangent was found\nparameters: x1={x1}, x2={x2}, checkpoint={checkpoint}\nphase parameters:\n{str(ph)}""")


def convex_hull(sys: binary_system, list_tangents: tangent_list, P: num, T: num) -> stable_sequence:
    """Construct convex hull from tangent lines.

    Identifies which tangent lines form the lower convex hull (equilibrium
    envelope) in the Gibbs energy surface. Is greedy.

    Delegates to :func:`model.solvers.stable_sequence.find_stability`, which
    walks the hull from the X = 0 edge and marks the tangents it selects; see
    that function for the walk itself.

    :param sys: Binary system.
    :type sys: binary_system
    :param list_tangents: List of candidate tangent lines.
    :type list_tangents: tangent_list
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: Stable phases and coexistences ordered by composition.
    :rtype: stable_sequence
    :raises ValueError: If the system holds no phases.
    """
    return find_stability(sys, list_tangents, P, T)
