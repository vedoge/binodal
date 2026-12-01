from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

type num = np.number[Any]


class excess_model(ABC):
    """Abstract base class for the symmetric regular-solution interaction parameter.

    ``binary_phase`` builds its excess Gibbs energy as ``W(P) * X * (1 - X)``;
    an ``excess_model`` supplies that ``W`` and lets it depend on pressure
    without ``binary_phase`` knowing how. Concrete implementations should
    contain only the interaction-parameter relationship itself -- exactly as
    :class:`~model.thermo.eos.eos.eos` and
    :class:`~model.thermo.heat_capacity.heat_capacity.Cp` contain only their
    own model-specific relationships.

    Because the excess Gibbs energy is quadratic in ``X`` regardless of the
    concrete model, ``W`` and its pressure derivative are the only quantities
    a caller ever needs: the composition derivatives of the excess term
    (:meth:`~model.thermo.phase.binary_phase.binary_phase.dG`,
    :meth:`~model.thermo.phase.binary_phase.binary_phase.d2G`, ...) are formed
    from them algebraically, and the third and fourth composition derivatives
    of ``G`` never see the excess term at all. Equality is by value rather
    than identity, unlike ``eos``/``Cp``: a ``binary_phase`` is rebuilt from
    its parameters across a tangent solve
    (:meth:`~model.solvers.tangent_list.tangent_list.between` looks phases up
    by ``==``), where an ``eos`` or ``Cp`` instead stays shared by reference
    through the ``endmember`` that owns it.
    """

    @abstractmethod
    def W(self, P: num) -> num:
        """Compute the symmetric interaction parameter at a pressure.

        :param P: Pressure in Pa.
        :type P: num
        :return: Interaction parameter in J/mol.
        :rtype: num
        """
        ...

    @abstractmethod
    def dW_dP(self, P: num) -> num:
        """Compute the pressure derivative of the interaction parameter.

        This is the excess molar volume of mixing per ``X * (1 - X)``:
        ``binary_phase.V`` must add ``dW_dP(P) * X * (1 - X)`` to its ideal
        volume whenever this is nonzero, or ``V`` stops being ``∂G/∂P`` and
        every quantity built from that identity --
        :meth:`~model.thermo.phase.phase.phase.dmu_dP`,
        :meth:`~model.thermo.phase.phase.phase.P_at_V`, the Legendre
        transforms :meth:`~model.thermo.phase.phase.phase.F` and
        :meth:`~model.thermo.phase.phase.phase.U` -- goes silently wrong.

        :param P: Pressure in Pa.
        :type P: num
        :return: ``dW/dP`` in m^3/mol.
        :rtype: num
        """
        ...

    @abstractmethod
    def __eq__(self, other: object) -> bool:
        """Compare two excess models by value.

        :param other: The object to compare against.
        :type other: object
        :return: True when the two models describe the same ``W(P)``.
            ``NotImplemented`` for objects this model does not recognise, so
            Python falls back to identity comparison.
        :rtype: bool
        """
        ...

    @abstractmethod
    def __repr__(self) -> str:
        """Return a representation naming the model and its parameters.

        :return: Human-readable description of the excess model.
        :rtype: str
        """
        ...


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
