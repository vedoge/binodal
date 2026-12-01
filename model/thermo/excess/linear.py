from __future__ import annotations

import sys
from typing import Any

import numpy as np

from config import EXCESS_SLOPE_ATOL, EXCESS_SLOPE_RTOL, TOLERANCE
from model.thermo.excess.excess_model import excess_model

type num = np.number[Any]


class LinearExcess(excess_model):
    """Symmetric interaction parameter, linear in pressure.

    Implements ``W(P) = W0 + dW_dP * (P - P0)``. Setting ``dW_dP = 0``
    reproduces the pressure-independent regular solution this project has
    always used, so it is also the reference implementation to build any
    other ``excess_model`` against.

    :ivar W0: Interaction parameter at the reference pressure, in J/mol.
    :ivar slope: Pressure derivative ``dW/dP``, in m^3/mol.
    :ivar P0: Reference pressure in Pa.
    """

    W0: num
    slope: num
    P0: num

    def __init__(self, W0: num, dW_dP: num, P0: num):
        """Initialize a linear excess model.

        :param W0: Interaction parameter at ``P0``, in J/mol.
        :type W0: num
        :param dW_dP: Pressure derivative ``dW/dP``, in m^3/mol. ``0.0``
            reproduces a pressure-independent regular solution.
        :type dW_dP: num
        :param P0: Reference pressure in Pa. Required, with no default, so
            that a nonzero ``dW_dP`` always has an explicit anchor -- matching
            how every other reference state in this project states its
            reference pressure and temperature alongside it.
        :type P0: num
        """
        self.W0 = W0
        self.slope = dW_dP
        self.P0 = P0

    def W(self, P: num) -> num:
        """Compute the interaction parameter at a pressure.

        :param P: Pressure in Pa.
        :type P: num
        :return: ``W0 + dW_dP * (P - P0)`` in J/mol.
        :rtype: num
        """
        return self.W0 + self.slope * (P - self.P0)

    def dW_dP(self, P: num) -> num:
        """Compute the pressure derivative of the interaction parameter.

        Constant by construction: the model is linear in P.

        :param P: Pressure in Pa (unused; retained for signature consistency
            with :meth:`~model.thermo.excess.excess_model.excess_model.dW_dP`).
        :type P: num
        :return: ``dW/dP`` in m^3/mol.
        :rtype: num
        """
        return self.slope

    def __eq__(self, other: object) -> bool:
        """Compare two linear excess models by value.

        Two affine functions of P agree everywhere exactly when they agree at
        one point and share a slope, so the intercept is compared at this
        model's own reference pressure rather than requiring the two models to
        share a ``P0``. The intercept is an energy and is compared against
        ``TOLERANCE``, as the old scalar ``mixing_parameter`` was; the slope
        is a volume and is compared on an absolute-plus-relative tolerance
        instead -- see :data:`config.EXCESS_SLOPE_ATOL` and
        :data:`config.EXCESS_SLOPE_RTOL`. The relative term alone is
        unsatisfiable for two models that both carry a (nominally) zero slope,
        since there is then no scale to be relative to; the absolute floor is
        what lets ``constant_excess(W)``-style models compare equal to each
        other and to a slope that is merely float noise away from zero.

        :param other: The object to compare against.
        :type other: object
        :return: True when both models describe the same ``W(P)`` to within
            tolerance. ``NotImplemented`` for non-``LinearExcess`` objects, so
            Python falls back to identity comparison.
        :rtype: bool
        """
        if not isinstance(other, LinearExcess):
            return NotImplemented
        intercepts_agree = abs(self.W(self.P0) - other.W(self.P0)) <= TOLERANCE
        slopes_agree = (abs(self.slope - other.slope)
                        <= EXCESS_SLOPE_ATOL + EXCESS_SLOPE_RTOL * abs(other.slope))
        return bool(intercepts_agree and slopes_agree)

    def __repr__(self) -> str:
        return f"LinearExcess(W0={self.W0}, dW_dP={self.slope}, P0={self.P0})"


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
