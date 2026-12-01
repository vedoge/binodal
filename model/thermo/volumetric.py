"""
Volumetric route to the Helmholtz energy, valid below the critical temperature.

:meth:`~model.thermo.phase.phase.phase.F` reaches ``F(T, V, X)`` by inverting
``V`` for a pressure and evaluating ``G`` there. That is exact wherever the
phase has one volume per pressure, but below a fluid's critical temperature
``G`` itself is the difficulty: it is assembled from
:meth:`~model.thermo.component.endmember.mu`, whose pressure integral
``eos.VdPint`` runs from a fixed reference pressure along whichever volume root
the equation of state reports, with no way to say which branch the path should
follow. The pressure can then be correct and the Gibbs energy evaluated at it
still wrong, and ``F`` comes out non-monotonic in ``V`` where it should be
convex.

This module takes the other route. At fixed temperature and composition
``dF = -P dV``, so

.. math::
    F(T, V, X) - F(T, V_{ref}, X) = -\\int_{V_{ref}}^{V} P \\, dV'

which never touches ``G``, ``mu`` or ``VdPint``. Because volume mixes ideally --
``V = X V_1(P) + (1 - X) V_2(P)``, at the single pressure both endmembers share
-- the integral splits across the endmembers,

.. math::
    \\int P \\, dV = X \\int P \\, dV_1 + (1 - X) \\int P \\, dV_2

and each term is that endmember's own
:meth:`~model.thermo.eos.eos.eos.PdVint`. The step that makes this an identity
rather than an approximation is that along the path traced, ``P`` *is*
endmember *i*'s own pressure at ``V_i``: ``V_i`` is by definition the volume
that endmember takes at pressure ``P``, so integrating the mixture's pressure
over ``dV_i`` integrates that endmember's own ``P(T, V_i)`` over its own
volume. Every equation of state in the project integrates ``P dV`` in closed
form, so the result is exact wherever the endmember integrals are.

What comes back is a *difference* from a reference volume, not an absolute
Helmholtz energy. The reference term is a function of ``T`` and ``X`` alone and
cancels out of every convexity, spinodal and tangency construction these
functions exist to support. The decision rule is therefore: ``phase.F`` for
absolute values on a window where the phase has one volume per pressure, and
this module for shape, or for anything below the critical temperature.
"""

from __future__ import annotations

import sys
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray
from scipy.constants import R
from scipy.optimize import brentq

from model.thermo.phase.phase import branch, phase

type num = np.number[Any]

_MAXWELL_SCAN_POINTS = 600
"""Log-spaced pressures :func:`maxwell_pressure` samples across the loop.

The equal-area residual is evaluated only where both branches exist, and the
coexistence pressure is refined between the adjacent samples that straddle
zero. Scanning rather than bracketing the endpoints directly is what keeps the
search clear of the spinodes, where the liquid root merges with one end of the
loop and the vapour root with the other and neither branch is evaluable.
"""

_MAXWELL_SCAN_MARGIN = 1.0e-4
"""Factor by which :func:`maxwell_pressure` widens the low end of its scan.

The scan window is anchored on the ideal-gas pressures of the bracket volumes,
which overestimate the real ones -- by about a factor of three at a critical
point, and by far more on a liquid branch, where the fluid is orders of
magnitude denser than the ideal gas law allows for. Widening downwards by four
decades covers that gap. It costs only samples that fail to evaluate and are
skipped, whereas a window that fell short of the loop would report no
coexistence at all.
"""


def _endmember_volumes(ph: phase, P: num, T: num,
                       branch: branch) -> tuple[num, num]:
    """Return both endmember molar volumes at a shared pressure.

    :param ph: Phase whose endmembers are evaluated.
    :type ph: phase
    :param P: Pressure in Pa, shared by both endmembers.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :param branch: Volume root to take on each endmember.
    :type branch: branch
    :return: The two molar volumes in m³/mol, component 1 first.
    :rtype: tuple[num, num]
    """
    return (ph.component1.equation_of_state.V(P, T, branch=branch),
            ph.component2.equation_of_state.V(P, T, branch=branch))


def _PdV(ph: phase, T: num, X: num, start: tuple[num, num],
         end: tuple[num, num]) -> num:
    """Integrate the mixture pressure over the mixture volume.

    Evaluates ``X ∫P dV_1 + (1 - X) ∫P dV_2`` between two states given by
    their endmember volumes, which is ``∫P dV`` for the ideally-mixed phase
    -- see the module docstring for why the two are the same integral.

    A zero-weight endmember is skipped rather than multiplied out, so a pure
    composition does not have to evaluate the absent endmember's integral at
    volumes that may not exist.

    :param ph: Phase being integrated.
    :type ph: phase
    :param T: Temperature in K.
    :type T: num
    :param X: Mole fraction of component 1 in [0, 1].
    :type X: num
    :param start: Endmember volumes at the lower limit, in m³/mol.
    :type start: tuple[num, num]
    :param end: Endmember volumes at the upper limit, in m³/mol.
    :type end: tuple[num, num]
    :return: The integral in J/mol.
    :rtype: num
    """
    total = 0.0
    weights = (X, 1.0 - X)
    equations = (ph.component1.equation_of_state,
                 ph.component2.equation_of_state)
    for weight, equation, V0, Vf in zip(weights, equations, start, end):
        if weight == 0.0:
            continue
        total += weight * float(equation.PdVint(T, V0, Vf))
    return total


def helmholtz_volumetric(ph: phase, T: num, V: num, X: num, *,
                         V_ref: Optional[num] = None,
                         branch: branch = "vapour") -> NDArray[num]:
    """Compute the Helmholtz energy relative to a reference volume.

    Returns ``F(T, V, X) - F(T, V_ref, X)``, evaluated as ``-∫P dV`` through
    the endmember pressure integrals rather than through ``G``; see the module
    docstring for the derivation and for when to prefer this over
    :meth:`~model.thermo.phase.phase.phase.F`.

    The requested ``branch`` is held for both the target and the reference, so
    the integral follows one continuous branch end to end. That is the whole
    point: an integral that changed branch partway along would be measuring a
    path the phase cannot take.

    :param ph: Phase to evaluate.
    :type ph: phase
    :param T: Temperature in K.
    :type T: num
    :param V: Molar volume in m³/mol; may be an array, in which case every
        entry is measured from the same reference.
    :type V: num
    :param X: Mole fraction of component 1 in [0, 1].
    :type X: num
    :param V_ref: Reference molar volume in m³/mol. Defaults to the volume the
        phase takes at component 1's own reference pressure, which is a state
        the model is parameterised at and so is always meaningful; pass an
        explicit value where the requested branch does not reach it.
    :type V_ref: Optional[num]
    :param branch: Volume root to follow; see
        :data:`model.thermo.phase.phase.branch`. Sub-critical callers should
        name one explicitly -- the "vapour" default exists for consistency
        with the rest of the project, not because it is the right choice
        inside a two-phase loop.
    :type branch: branch
    :return: ``F(T, V, X) - F(T, V_ref, X)`` in J/mol, shaped like ``V``.
    :rtype: NDArray[num]
    :raises ValueError: If any volume is not positive, if X is outside [0, 1],
        or if the requested branch does not exist at the reference or at a
        requested volume.
    """
    if not (0.0 <= X <= 1.0):
        raise ValueError(f"X out of range: got {X}")

    volumes = np.atleast_1d(np.asarray(V, dtype=float))
    if np.any(volumes <= 0.0):
        raise ValueError(
            f"Molar volumes must be positive; got V={V}")

    if V_ref is None:
        P_ref = ph.component1.P0
        reference = _endmember_volumes(ph, P_ref, T, branch)
    else:
        if V_ref <= 0.0:
            raise ValueError(
                f"Reference molar volume must be positive; got V_ref={V_ref}")
        P_ref = ph.P_at_V(X, V_ref, T, branch=branch)
        reference = _endmember_volumes(ph, P_ref, T, branch)

    out = np.empty(volumes.shape, dtype=float)
    for i, V_target in np.ndenumerate(volumes):
        P = ph.P_at_V(X, float(V_target), T, branch=branch)
        out[i] = -_PdV(ph, T, X, reference,
                       _endmember_volumes(ph, P, T, branch))
    return out


def maxwell_pressure(ph: phase, T: num, X: num,
                     V_bracket: tuple[num, num]) -> Optional[num]:
    """Find the equal-area coexistence pressure at fixed composition.

    Two states of one phase coexist when they share a pressure and have equal
    Gibbs energy. At a shared pressure that second condition is the equal-area
    rule,

    .. math::
        \\int_{V_{liq}}^{V_{vap}} P \\, dV = P \\, (V_{vap} - V_{liq}),

    which is the liquid-vapour twin of the common tangent this project builds
    on ``G(X)``: it is the double tangent to ``F(V)``.

    **This is the fixed-composition construction.** Holding ``X`` the same in
    both coexisting states is exact for a pure endmember, and at an azeotropic
    point, but in a binary the two phases in genuine equilibrium generally
    differ in composition. What this returns is therefore a *constrained*
    equilibrium, and any figure drawn from it has to be labelled as such. The
    unconstrained binary equilibrium is the common tangent construction in
    :mod:`model.solvers`, not this.

    The pressure axis is scanned rather than bracketed at its ends, because at
    the ends themselves one branch or the other has merged into a spinode and
    is not evaluable; samples where either branch is missing are skipped and
    the root is refined between the adjacent samples that straddle zero.

    :param ph: Phase to evaluate.
    :type ph: phase
    :param T: Temperature in K.
    :type T: num
    :param X: Mole fraction of component 1 in [0, 1].
    :type X: num
    :param V_bracket: Two ascending molar volumes in m³/mol, straddling the
        loop. They set the *scale* of the pressures scanned, through the
        ideal-gas relation ``P ~ RT/V`` widened by
        :data:`_MAXWELL_SCAN_MARGIN` -- not the pressures themselves, which
        would need an inversion this function deliberately avoids. Only
        pressures at which both branches exist are evaluated, so the window
        may be generous without costing correctness.
    :type V_bracket: tuple[num, num]
    :return: Coexistence pressure in Pa, or None where there is no loop to
        construct one on -- at or above the critical temperature, or where the
        scan finds no sign change.
    :rtype: Optional[num]
    :raises ValueError: If X is outside [0, 1], or if the bracket is not two
        ascending positive volumes.
    """
    if not (0.0 <= X <= 1.0):
        raise ValueError(f"X out of range: got {X}")
    V_lo, V_hi = (float(v) for v in V_bracket)
    if not 0.0 < V_lo < V_hi:
        raise ValueError(
            f"Volume bracket must be two ascending positive volumes; "
            f"got {V_bracket}.")

    P_lower = R * T / V_hi * _MAXWELL_SCAN_MARGIN
    P_upper = R * T / V_lo

    def residual(P: float) -> float:
        """Equal-area mismatch: zero exactly at coexistence."""
        liquid = _endmember_volumes(ph, P, T, "liquid")
        vapour = _endmember_volumes(ph, P, T, "vapour")
        V_liq = X * liquid[0] + (1.0 - X) * liquid[1]
        V_vap = X * vapour[0] + (1.0 - X) * vapour[1]
        return _PdV(ph, T, X, liquid, vapour) - P * (V_vap - V_liq)

    grid = np.geomspace(P_lower, P_upper, _MAXWELL_SCAN_POINTS)
    values = np.full(grid.shape, np.nan)
    for i, P in enumerate(grid):
        try:
            values[i] = residual(float(P))
        except (ArithmeticError, ValueError):
            continue

    valid = np.flatnonzero(~np.isnan(values))
    for a, b in zip(valid[:-1], valid[1:]):
        if b != a + 1:
            continue
        if values[a] == 0.0:
            return float(grid[a])
        if values[a] * values[b] < 0.0:
            return float(brentq(residual, grid[a], grid[b]))
    return None


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
