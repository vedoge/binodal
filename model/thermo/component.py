from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray

from config import (COMPONENT_EQ_RTOL as _EQ_RTOL,
                    COMPONENT_EQ_ATOL as _EQ_ATOL, MU_CACHE_P_RTOL,
                    MU_CACHE_P_ATOL, MU_CACHE_T_RTOL, MU_CACHE_T_ATOL)
from model.thermo.eos import eos
from model.thermo.heat_capacity import Cp

type num = np.number[Any]


def _isclose(a: num, b: num, rtol: float, atol: float) -> bool:
    """Scalar equivalent of ``np.isclose`` for the :meth:`endmember.mu` cache check.

    Uses the same asymmetric criterion, ``|a - b| <= atol + rtol * |b|``, so the
    cache hits in exactly the states it did before. It exists because the cache
    check runs in the innermost loop of every tangent solve, and ``np.isclose``
    costs about 10 µs a call in array machinery that a scalar comparison does
    not need -- enough that a cache hit cost as much as recomputing ``mu``.

    The ``a == b`` short circuit keeps the common exact hit cheap, and is also
    the only way two infinities match, as in ``np.isclose``. The tolerance
    branch requires a finite ``b``: with ``b`` infinite the bound
    ``rtol * |b|`` is infinite too, and any ``a`` at all would pass it. A NaN
    on either side fails both branches and is a miss.

    :param a: Value being looked up.
    :type a: num
    :param b: Value stored in the cache.
    :type b: num
    :param rtol: Relative tolerance, scaled by ``|b|``.
    :type rtol: float
    :param atol: Absolute tolerance.
    :type atol: float
    :return: True if ``a`` is within tolerance of ``b``.
    :rtype: bool
    """
    return bool(a == b
                or (math.isfinite(b) and abs(a - b) <= atol + rtol * abs(b)))


_SCALAR_TYPES = (int, float, np.floating, np.integer)
"""Python and NumPy scalar types :meth:`endmember.mu` may cache on.

Used by :func:`_is_cacheable`, a cheap stand-in for ``np.ndim(x) == 0``.
"""


def _is_cacheable(x: object) -> bool:
    """Report whether ``x`` is a scalar :meth:`endmember.mu` may cache on.

    Equivalent to ``np.ndim(x) == 0`` -- true for Python and NumPy scalars and
    for 0-d arrays, false for any array with a dimension -- but without routing
    the common scalar argument through ``np.asarray``. ``np.ndim`` cost about
    half of ``mu`` on a cache hit, and ``mu`` runs some 13 million times in one
    P-T curve trace, so the distinction is drawn by type instead.

    :param x: The argument to classify.
    :type x: object
    :return: True if ``x`` is a scalar or 0-d array.
    :rtype: bool
    """
    return (isinstance(x, _SCALAR_TYPES)
            or (isinstance(x, np.ndarray) and x.ndim == 0))

# _EQ_RTOL and _EQ_ATOL (reference-state equality tolerances used by
# endmember.__eq__) are defined in :mod:`config`.


class endmember:
    """Single chemical component with thermodynamic properties.

    Combines an equation of state, heat capacity model, and reference-state
    thermodynamic data to compute standard-state chemical potential at arbitrary
    (P, T) conditions. Implements result memoization for efficiency.

    :ivar H0: Reference-state enthalpy in J/mol.
    :ivar P0: Reference pressure in Pa.
    :ivar T0: Reference temperature in K.
    :ivar S0: Reference-state entropy in J/(mol·K).
    :ivar Cp_model: Heat capacity model.
    :ivar equation_of_state: Equation of state.
    """

    H0: np.number[Any]
    P0: np.number[Any]
    T0: np.number[Any]
    S0: np.number[Any]
    Cp_model: Cp
    equation_of_state: eos

    # Chemical-potential cache tolerances; defined in :mod:`config`.
    P_rtol: float = MU_CACHE_P_RTOL
    P_atol: float = MU_CACHE_P_ATOL
    T_rtol: float = MU_CACHE_T_RTOL
    T_atol: float = MU_CACHE_T_ATOL

    _mu_cache: tuple[num, num, num] | None

    def __init__(self, eos_model: eos, Cp_model: Cp, reference_state: NDArray[num]):
        """Initialize an endmember component.

        :param eos_model: Equation of state implementation.
        :type eos_model: eos
        :param Cp_model: Heat capacity model implementation.
        :type Cp_model: Cp
        :param reference_state: Array [P0, T0, H0, S0] with reference-state data.
        :type reference_state: NDArray[num]
        """
        assert reference_state.size == 4
        self.equation_of_state = eos_model
        self.Cp_model = Cp_model
        self.P0 = reference_state[0]
        self.T0 = reference_state[1]
        self.H0 = reference_state[2]
        self.S0 = reference_state[3]
        self._mu_cache = None

    def mu(self, P: num, T: num) -> num:
        """Compute standard-state chemical potential.

        Assembles μ° = H₀ + ∫ᵀ₀ᵀ Cp dT - T(S₀ + ∫ᵀ₀ᵀ Cp/T dT) + ∫ᴾ⁰ᴾ V dP
        from reference state, heat capacity, and equation of state.

        Results are memoized with relative tolerance P_rtol and T_rtol (defaults:
        1e-12) and absolute tolerances P_atol=1e-6 Pa and T_atol=1e-9 K.

        :param P: Pressure in Pa (must be scalar for caching).
        :type P: num
        :param T: Temperature in K (must be scalar for caching).
        :type T: num
        :return: Standard-state chemical potential in J/mol.
        :rtype: num
        """
        # Identity fast path. One tangent solve threads the very same P and T
        # objects -- the ``self.P``/``self.T`` of a common_tangent -- through
        # every residual and Jacobian evaluation, and each phase method hands
        # them on to its endmembers unchanged, so the same object is presented
        # here millions of times over a curve trace. A pointer comparison
        # settles those without the type checks or the tolerance arithmetic
        # below. It is a strict subset of the value match that follows (the same
        # object has the same value), so it only reorders work, never its
        # result.
        cache = self._mu_cache
        if cache is not None and cache[0] is P and cache[1] is T:
            return cache[2]

        # Array arguments are passed straight through: a single stored value
        # cannot represent them, and comparing them would yield an array of
        # flags rather than a single decision. :func:`_is_cacheable` stands in
        # for ``np.ndim(x) == 0`` and is far cheaper on the hit path.
        cacheable = _is_cacheable(P) and _is_cacheable(T)

        if cacheable and cache is not None:
            P_old, T_old, mu_old = cache
            # An exact match is the overwhelmingly common hit -- a nearby state
            # reached through a fresh P or T object -- so it short circuits
            # ahead of the tolerance test, which then only runs for a genuinely
            # nearby but non-identical value and keeps the cache's original
            # reach.
            if ((P == P_old or _isclose(P, P_old, self.P_rtol, self.P_atol))
                    and (T == T_old
                         or _isclose(T, T_old, self.T_rtol, self.T_atol))):
                return mu_old

        mu = (self.H0 + self.Cp_model.cp_int(self.T0, T)
              - T * (self.S0 + self.Cp_model.ent_int(self.T0, T))
              + self.equation_of_state.VdPint(T, self.P0, P))

        if cacheable:
            self._mu_cache = (P, T, mu)
        return mu

    def __eq__(self, other: object) -> bool:
        """Compare two endmembers for equality.

        Two endmembers are equal if their EOS, Cp model, and reference state
        agree. EOS and Cp implementations use object identity, so separate
        numerically-identical models compare unequal.

        :param other: Object to compare against.
        :type other: object
        :return: True if both endmembers describe same standard state. Returns
                 NotImplemented for non-endmembers.
        :rtype: bool
        """
        if not isinstance(other, endmember):
            return NotImplemented
        eos_equal = self.equation_of_state == other.equation_of_state
        heat_equal = self.Cp_model == other.Cp_model
        # np.isclose's default tolerances, through the scalar comparison: phases
        # compare their endmembers on every evaluation of a curve-tracing error
        # field, and np.isclose was a third of the cost of a P-T trace.
        ref_pt_equal = all(
            _isclose(mine, theirs, _EQ_RTOL, _EQ_ATOL)
            for mine, theirs in ((self.P0, other.P0), (self.T0, other.T0),
                                 (self.H0, other.H0), (self.S0, other.S0)))
        return bool(eos_equal and heat_equal and ref_pt_equal)


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
# to fully define a component, you need:
# its entropy and enthalpy at a reference (P, T) state
# its heat capacity at constant pressure
# and its equation of state
# hence, you can find its \mu^\circ potential at the point you need.
# the next step is to use the expression you derived earlier to create the function G(X1, X2, ..., Xn) for all the phases
# draw common tangent hyperplanes
# then graph them
# return self.H0 + self.Cp.cp_int(self.T0, T) - T * (self.S0 + self.Cp.ent_int(self.T0, T)) + self.equation_of_state.VdPint(T, self.P0, P)
