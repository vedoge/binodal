#!/usr/bin/env python3.12

"""Configuration constants for numerical solvers and EOS methods."""

TOLERANCE = 1e-3
"""Default absolute tolerance for root-finding and equilibrium solvers."""

_IMAG_TOL = 1e-8
"""Imaginary part tolerance for identifying real roots in polynomial solvers."""

_EPS_CLAMP = 1.0e-10
"""Composition clamp to keep values strictly inside (0, 1) and avoid singularities."""
