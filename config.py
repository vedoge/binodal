#!/usr/bin/env python3.12

"""Configuration constants for numerical solvers and EOS methods."""

TOLERANCE = 1e-3
"""Default absolute tolerance for root-finding and equilibrium solvers."""

_IMAG_TOL = 1e-8
"""Imaginary part tolerance for identifying real roots in polynomial solvers."""

_EPS_CLAMP = 1.0e-10
"""Composition clamp to keep values strictly inside (0, 1) and avoid singularities."""

_X_TOL = 1.0e-8
"""Composition separation below which two compositions are the same point.

TOLERANCE is an energy in J/mol and is the wrong scale for comparing mole
fractions, which are O(1). This sits far above the ~1e-15 spread a converged
fsolve leaves between two ends that have actually collapsed onto each other, and
far below the width of any miscibility gap that is physically resolvable: a gap
this narrow is within ~1e-16 relative of its critical temperature.
"""
