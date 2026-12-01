"""
Whether a straight line lies on the lower Gibbs-energy envelope of a system.

A line ``G = slope * X + intercept`` on the (X, G) plane is a *supporting line*
of the system at (P, T) when no phase's Gibbs curve dips below it anywhere on
the composition axis. That is the geometric statement of stability shared by
every construction that ends in a line: a two-phase tie line, the line three
phases share along a univariant curve, and the tangent at a phase's critical
composition. Each is part of the equilibrium diagram exactly when it supports
every phase, and metastable -- a genuine solution of its own equations that the
true equilibrium never visits -- as soon as any phase lies below it.

The test is exact rather than sampled. On a convex canyon of a phase, the
difference ``G(X) - line(X)`` is convex, so its minimum over the canyon sits at
the single root of ``dG = slope`` if the canyon holds one, and at a canyon end
otherwise. On the concave stretch between the spinodals the difference is
concave, so its minimum there is at the ends -- the spinodal points, which the
canyon brackets already include. Adding the two endpoints ``X = 0`` and
``X = 1`` covers the whole axis. No grid is involved, which matters: a line
compound's Gibbs curve is a spike a few millionths of the axis wide, and a
sampled test steps straight over it.

Everything here is written against the abstract
:class:`~model.thermo.phase.phase.phase` interface -- ``G``, ``dG``,
``is_one_canyon`` and the spinodals -- so it holds for any solution model.
"""

from __future__ import annotations

# Aliased: ``sys`` is the name this package gives a binary_system argument.
import sys as _sys
from typing import Any

import numpy as np
from scipy.optimize import brentq

from config import ENVELOPE_ROOT_MAXITER as _ROOT_MAXITER
from model.thermo import binary_system, phase

from .common_tangent import _X_HI, _X_LO, _canyon_brackets

type num = np.number[Any]

# _ROOT_MAXITER (envelope Brent root-search iteration cap) is defined in
# :mod:`config`.


def lowest_below(ph: phase, slope: num, intercept: num,
                 P: num, T: num) -> tuple[float, float]:
    """Find how far a phase's Gibbs curve reaches below a straight line.

    :param ph: Phase to test.
    :type ph: phase
    :param slope: Slope of the line, dG/dX, in J/mol.
    :type slope: num
    :param intercept: Value of the line at ``X = 0``, in J/mol.
    :type intercept: num
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: ``(margin, X)``: the minimum of ``G(X) - line(X)`` over the
             composition axis in J/mol, and the composition where it occurs.
             A negative margin means the phase lies below the line there.
    :rtype: tuple[float, float]
    """
    slope, intercept = float(slope), float(intercept)

    def gap(X: float) -> float:
        return float(ph.G(X, P, T)) - (slope * X + intercept)

    def excess(X: float) -> float:
        return float(ph.dG(X, P, T)) - slope

    candidates = [0.0, 1.0]
    for lo, hi in _canyon_brackets(ph, P, T):
        f_lo, f_hi = excess(lo), excess(hi)
        if np.isfinite(f_lo) and np.isfinite(f_hi) and f_lo * f_hi < 0.0:
            candidates.append(brentq(excess, lo, hi, xtol=_X_LO,
                                     rtol=8.9e-16, maxiter=_ROOT_MAXITER))
        else:
            # dG - slope keeps its sign across a convex canyon, so the
            # difference is monotone there and bottoms out at an end.
            candidates.extend((lo, hi))
    return min((gap(X), X) for X in candidates)


def undercut(sys: binary_system, slope: num, intercept: num,
             P: num, T: num) -> tuple[float, phase, float]:
    """Find the phase that reaches furthest below a straight line.

    :param sys: Binary system whose phases are tested.
    :type sys: binary_system
    :param slope: Slope of the line, dG/dX, in J/mol.
    :type slope: num
    :param intercept: Value of the line at ``X = 0``, in J/mol.
    :type intercept: num
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: ``(margin, ph, X)``: the smallest ``G - line`` over every phase
             and composition, the phase it belongs to, and where. Negative
             when the line is undercut.
    :rtype: tuple[float, phase, float]
    :raises ValueError: If the system holds no phases.
    """
    if sys is None or len(sys) == 0:
        raise ValueError("Cannot test a line against a system with no phases.")
    deepest = None
    for ph in sys:
        margin, X = lowest_below(ph, slope, intercept, P, T)
        if deepest is None or margin < deepest[0]:
            deepest = (margin, ph, X)
    return deepest


def supports(sys: binary_system, slope: num, intercept: num,
             P: num, T: num, tol: num) -> bool:
    """Check whether a straight line lies on the system's lower envelope.

    :param sys: Binary system whose phases are tested.
    :type sys: binary_system
    :param slope: Slope of the line, dG/dX, in J/mol.
    :type slope: num
    :param intercept: Value of the line at ``X = 0``, in J/mol.
    :type intercept: num
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :param tol: Depth in J/mol a phase may reach below the line before the line
                counts as undercut. The lines this is asked about come from
                solves that satisfy their own equations only to a tolerance,
                so the phases that define a line touch it only to that same
                tolerance.
    :type tol: num
    :return: True if no phase lies more than ``tol`` below the line anywhere.
    :rtype: bool
    """
    return undercut(sys, slope, intercept, P, T)[0] >= -tol


if __name__ == "__main__":
    _sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
