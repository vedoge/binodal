from __future__ import annotations

import numpy as np
from typing import Any

from .common_tangent import common_tangent
from .tangent_list import tangent_list
from model.thermo import binary_system, binary_phase

type num = np.number[Any]


def build_tangents(sys: binary_system, P: num, T: num) -> tangent_list:
    """Construct all possible common tangents for a system.

    Finds all pairwise tangents (including self-tangents) between phases in
    the system at fixed (P, T).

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
        for j, phase_j in enumerate(sys, start=i):
            if phase_i == phase_j:
                tangents += _self_tangent(sys, phase_i, P, T)
            else:
                tangents += _pairwise_tangents(sys, phase_i, phase_j, P, T)

    return tangents


def _pairwise_tangents(sys: binary_system, ph1: binary_phase, ph2: binary_phase, P: num, T: num) -> tangent_list:
    """Construct common tangents between two distinct phases.

    :param sys: Binary system containing phases.
    :type sys: binary_system
    :param ph1: First phase.
    :type ph1: binary_phase
    :param ph2: Second phase.
    :type ph2: binary_phase
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: List of common tangent lines.
    :rtype: tangent_list
    """
    tangents = tangent_list()
    intersections = ph1.intersection_with(ph2, P, T)
    intersections = intersections[intersections >= 0.0 & intersections <= 1.0]
    for i in intersections:
        x1 = _get_guess(ph1, ph2, i, P, T)
        x2 = _get_guess(ph2, ph1, i, P, T)
        checkpoint = i
        tangents += common_tangent(ph1, ph2, x1, x2, checkpoint, P, T)
    return tangents


def _get_guess(ph1: binary_phase, ph2: binary_phase, checkpoint: num, P: num, T: num) -> num:
    # if in canyon: return the checkpoint
    # else: go halfway to the end
    if ph1.d2G(checkpoint, P, T) > 0:
        return checkpoint

    if ph1.dG(checkpoint, P, T) >= ph2.dG(checkpoint, P, T):
        return 0.5*(ph1.inflection_point_2(P, T))
    else:
        return  # case 2


def _self_tangent(sys: binary_system, ph: binary_phase, P: num, T: num) -> common_tangent:
    """
    Construct common tangent of a phase with itself.

    Self-tangent only exists when the phase has a miscibility gap (two-canyon structure).

    :param sys: Binary system containing phase.
    :type sys: binary_system
    :param ph: Phase to analyze.
    :type ph: binary_phase
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: Self-tangent line or None if no miscibility gap.
    :rtype: common_tangent or None
    """
    self_tangents = tangent_list()
    if ph.is_one_canyon(P, T):
        return self_tangents  # no miscibility gap exists
    x1 = ph.inflection_point_1(P, T)
    x2 = ph.inflection_point_2(P, T)
    # hardcoded for now - will change later when we have more stuff happening.
    checkpoint = 0.5
    tangent = common_tangent(ph, ph, x1, x2, checkpoint)
    if tangent.stable:
        return tangent
    else:
        raise ValueError(
            f"""No common tangent was found\nparameters: x1={x1}, x2={x2}, checkpoint={checkpoint}\nphase parameters:\n{str(ph)}""")


def convex_hull(sys: binary_system, list_tangents: tangent_list, P: num, T: num):
    """Construct convex hull from tangent lines.

    Identifies which tangent lines form the lower convex hull (equilibrium
    envelope) in the Gibbs energy surface. Is greedy. 

    :param sys: Binary system.
    :type sys: binary_system
    :param list_tangents: List of candidate tangent lines.
    :type list_tangents: tangent_list
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    """
    return NotImplemented
