from __future__ import annotations

import numpy as np
from typing import Any

from .slope_tangent import _canyons, _tangents
from .stable_sequence import find_stability, stable_sequence
from .tangent_list import tangent_list
from model.thermo import binary_system

type num = np.number[Any]


def build_tangents(sys: binary_system, P: num, T: num) -> tangent_list:
    """Construct all possible common tangents for a system.

    Finds all pairwise tangents (including self-tangents) between phases in
    the system at fixed (P, T), with the slope-parametrised solver of
    :mod:`model.solvers.slope_tangent`: every pair of canyons -- one from each
    phase, or two distinct canyons of one phase -- is searched, so no tangent
    depends on a seed landing in the right basin.

    The scan covers the upper triangle of the phase-pair matrix, diagonal
    included: a tangent between two phases is the same tangent whichever way
    round the pair is taken, so visiting both orders would return every tangent
    twice. The diagonal is the self-tangent case, and it is selected by index
    rather than by comparing the phases, since ``phase.__eq__`` compares
    by value -- two distinct but identical phases in the same system are still
    two entries to be paired, not one phase to be tangent to itself. Each
    phase's canyons are found once and shared across all its pairs, since for
    a one-fluid phase finding them costs more than every solve on them.

    What comes back is every *distinct* tangent, metastable ones included.
    Keeping the metastable ones is deliberate: deciding which are globally
    stable is :func:`convex_hull`'s job, and the hull walk has to see the
    candidates in order to rank them, so filtering them here would remove the
    very lines it selects between. Callers wanting a filtered view of a single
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
    :raises ArithmeticError: If a canyon cannot be inverted; see
        :class:`model.solvers.slope_tangent._canyon`.
    :raises ValueError: If a phase has more than one canyon but no tangent
        spans any pair of them.
    """
    canyons = [_canyons(ph, P, T) for ph in sys]
    tangents = tangent_list(tangents=None)
    for i in range(len(canyons)):
        for j in range(i, len(canyons)):
            # Self-tangents are collected per entry and appended whole, so two
            # equal phases each keep their own; a pair's tangents are added
            # only if no entry already holds them.
            found = tangent_list() if i == j else tangents
            for a, A in enumerate(canyons[i]):
                for b, B in enumerate(canyons[j]):
                    if i == j and b <= a:
                        continue
                    for tangent in _tangents(A, B, P, T):
                        found.add_unique(tangent)
            if i != j:
                continue
            # A gap always has a tie line across it. Finding none would
            # silently drop a two-phase field, and an empty result is already
            # the answer for a phase with no gap, so it must not stand for both.
            if len(canyons[i]) > 1 and len(found) == 0:
                raise ValueError(
                    f"No common tangent was found across any pair of the "
                    f"{len(canyons[i])} canyons {sys[i].canyons(P, T)} at P={P}, "
                    f"T={T}\nphase parameters:\n{str(sys[i])}")
            tangents += found
    return tangents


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
