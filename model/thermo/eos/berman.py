from __future__ import annotations

import sys
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.constants import R, bar

from model.thermo.eos.eos import eos

type num = np.number[Any]


class BermanVolume(eos):
    """Berman (1988) polynomial expansion of the molar volume of a solid.

    Implements: V(P, T) = V₀·[1 + v₁·(P-P₀) + v₂·(P-P₀)² + v₃·(T-T₀) + v₄·(T-T₀)²]

    The model is a truncated Taylor expansion about the reference state rather
    than a finite-strain equation of state, so it carries no bulk modulus and
    is only meaningful while the bracket stays close to unity. Its virtue is
    that ∫V dP is a cubic polynomial, which is what makes the Berman-style
    mineral databases (and the Java BinaryApplet this port follows) closed form
    end to end.

    Unlike :class:`BirchMurnaghan3rd`, V is not monotone in P: with v₂ ≠ 0 the
    parabola turns over at P - P₀ = -v₁/(2·v₂). Only the branch through the
    reference pressure is physical, and :meth:`P` refuses to leave it.

    :param V0: Molar volume at the reference state in m³/mol.
    :type V0: num
    :param v1: Linear pressure coefficient in Pa⁻¹ (negative for a compressible solid).
    :type v1: num
    :param v2: Quadratic pressure coefficient in Pa⁻².
    :type v2: num
    :param v3: Linear temperature coefficient in K⁻¹.
    :type v3: num
    :param v4: Quadratic temperature coefficient in K⁻².
    :type v4: num
    :param P0: Reference pressure in Pa (default: 1 bar).
    :type P0: num
    :param T0: Reference temperature in K (default: 298.15).
    :type T0: num
    :raises ValueError: If V0 ≤ 0 or T0 ≤ 0.
    """

    V0: num
    v1: num
    v2: num
    v3: num
    v4: num
    P0: num
    T0: num

    def __init__(self, V0: num, v1: num, v2: num, v3: num, v4: num,
                 P0: num = 1.0e5, T0: num = 298.15):
        """Initialize a Berman volume model with parameters in SI units.

        :param V0: Molar volume at the reference state in m³/mol.
        :type V0: num
        :param v1: Linear pressure coefficient in Pa⁻¹.
        :type v1: num
        :param v2: Quadratic pressure coefficient in Pa⁻².
        :type v2: num
        :param v3: Linear temperature coefficient in K⁻¹.
        :type v3: num
        :param v4: Quadratic temperature coefficient in K⁻².
        :type v4: num
        :param P0: Reference pressure in Pa (default: 1 bar).
        :type P0: num
        :param T0: Reference temperature in K (default: 298.15).
        :type T0: num
        :raises ValueError: If V0 ≤ 0 or T0 ≤ 0.
        """
        if V0 <= 0 or T0 <= 0:
            raise ValueError(f"Invalid Berman parameters: V0={V0}, T0={T0}")
        self.V0 = V0
        self.v1 = v1
        self.v2 = v2
        self.v3 = v3
        self.v4 = v4
        self.P0 = P0
        self.T0 = T0

    @classmethod
    def from_berman_units(cls, V0: num, v1: num, v2: num, v3: num, v4: num,
                          P0: num = 1.0, T0: num = 298.15) -> BermanVolume:
        """Build the model from parameters tabulated in Berman's own units.

        The published coefficients — and the ``v[0..4]`` arrays of the Java
        BinaryApplet — measure volume in J/bar and pressure in bar. One J/bar is
        10⁻⁵ m³, so V₀ and v₁ each scale by 10⁻⁵ and v₂ by 10⁻¹⁰; v₃ and v₄ are
        per K and per K² and do not scale.

        :param V0: Molar volume at the reference state in J/bar.
        :type V0: num
        :param v1: Linear pressure coefficient in bar⁻¹.
        :type v1: num
        :param v2: Quadratic pressure coefficient in bar⁻².
        :type v2: num
        :param v3: Linear temperature coefficient in K⁻¹.
        :type v3: num
        :param v4: Quadratic temperature coefficient in K⁻².
        :type v4: num
        :param P0: Reference pressure in bar (default: 1).
        :type P0: num
        :param T0: Reference temperature in K (default: 298.15).
        :type T0: num
        :return: The equivalent model with SI parameters.
        :rtype: BermanVolume
        """
        return cls(V0 / bar, v1 / bar, v2 / bar**2, v3, v4, P0 * bar, T0)

    def _thermal(self, T: num) -> num:
        """Return the temperature-dependent part of the volume bracket.

        This is 1 + v₃·(T-T₀) + v₄·(T-T₀)², the value the bracket takes at the
        reference pressure.

        :param T: Temperature in K.
        :type T: num
        :return: Bracket value at P = P₀ (dimensionless).
        :rtype: num
        """
        dT = T - self.T0
        return 1.0 + self.v3 * dT + self.v4 * dT**2

    def volume_roots(self, P: num, T: num) -> NDArray[num]:
        """Return the molar volume at (P, T).

        Direct polynomial evaluation, not a root-find: this model gives
        volume explicitly as a function of pressure, so it has exactly one
        value and no liquid-vapour loop to select a branch from.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: The single molar volume root, in m³/mol.
        :rtype: NDArray[num]
        """
        dP = float(P) - self.P0
        V = self.V0 * (self._thermal(T) + self.v1 * dP + self.v2 * dP**2)
        return np.array([V])

    def P(self, T: num, V: num) -> ArrayLike:
        """Compute pressure from temperature and molar volume.

        Inverts the volume polynomial in closed form. With v₂ ≠ 0 the inversion
        is a quadratic with two roots, one on each side of the turning point at
        P - P₀ = -v₁/(2·v₂); only the branch that contains the reference
        pressure is physical, and it is the one selected here.

        :param T: Temperature in K.
        :type T: num
        :param V: Molar volume in m³/mol.
        :type V: num
        :return: Pressure in Pa.
        :rtype: ArrayLike
        :raises ValueError: If V ≤ 0, if the model has no pressure dependence
                            or is stationary in pressure at the reference
                            state, or if V lies off the physical branch.
        """
        if np.any(np.asarray(V, dtype=float) <= 0):
            raise ValueError(f"Molar volume must be positive; got V={V}")

        # The bracket the pressure terms have to supply to reach V.
        target = float(V) / self.V0 - self._thermal(T)

        if self.v1 == 0.0:
            if self.v2 == 0.0:
                raise ValueError(
                    "Volume is independent of pressure (v1 = v2 = 0); P(T, V) is undefined")
            # The turning point sits at the reference pressure itself, so the
            # two branches meet there and V maps to a pressure either side.
            raise ValueError(
                "Volume is stationary in pressure at the reference state (v1 = 0); "
                "P(T, V) is not single-valued")

        if self.v2 == 0.0:
            return self.P0 + target / self.v1

        disc = self.v1**2 + 4.0 * self.v2 * target
        if disc < 0.0:
            raise ValueError(
                f"No pressure reproduces V={V} at T={T}: the volume polynomial does not reach it")

        s = np.sqrt(disc)
        roots = ((-self.v1 - s) / (2.0 * self.v2), (-self.v1 + s) / (2.0 * self.v2))

        # dV/dP is V0*(v1 + 2*v2*dP); staying on the reference branch means
        # keeping the sign it has at dP = 0, which is the sign of v1. The two
        # roots straddle the turning point, so exactly one qualifies -- unless
        # the volume sits exactly on the turning point, where they coincide and
        # neither does.
        on_branch = [dP for dP in roots if self.v1 * (self.v1 + 2.0 * self.v2 * dP) > 0.0]
        if not on_branch:
            raise ValueError(
                f"V={V} at T={T} is the turning point of the volume polynomial, "
                f"where the two pressure branches meet")

        return self.P0 + min(on_branch, key=abs)

    def Z(self, T: num, V: num) -> ArrayLike:
        """Compute compressibility factor Z = PV/(RT).

        Reported for interface completeness. A Berman solid is nowhere near the
        ideal gas, so Z is far from 1 and carries no useful meaning here.

        :param T: Temperature in K.
        :type T: num
        :param V: Molar volume in m³/mol.
        :type V: num
        :return: Compressibility factor (dimensionless).
        :rtype: ArrayLike
        """
        return self.P(T, V) * V / (R * T)

    def VdPint(self, T: num, P0: num, Pf: num) -> num:
        """Compute integral ∫V dP from P0 to Pf at constant temperature.

        The volume is a polynomial in P, so the integral is the cubic

            V₀·[a·(P-P₀) + v₁·(P-P₀)²/2 + v₂·(P-P₀)³/3],  a = 1 + v₃ΔT + v₄ΔT²

        evaluated between the limits. This is the term the standard-state
        chemical potential is built from, and it is exact — no quadrature.

        :param T: Temperature in K.
        :type T: num
        :param P0: Initial pressure in Pa.
        :type P0: num
        :param Pf: Final pressure in Pa.
        :type Pf: num
        :return: Integral value in J/mol.
        :rtype: num
        """
        a = self._thermal(T)

        def antiderivative(P: num) -> num:
            dP = P - self.P0
            return self.V0 * (a * dP + 0.5 * self.v1 * dP**2 + self.v2 * dP**3 / 3.0)

        return antiderivative(Pf) - antiderivative(P0)

    def dVdPint_dT(self, T: num, P0: num, Pf: num) -> num:
        """Compute the temperature derivative of :meth:`VdPint` in closed form.

        Only the thermal bracket ``a = 1 + v₃ΔT + v₄ΔT²`` in :meth:`VdPint`
        depends on temperature, and it multiplies the pressure difference alone,
        so

            ∂/∂T ∫V dP = V₀·(v₃ + 2·v₄·(T-T₀))·(Pf - P0)

        which is ``(∂V/∂T)_P`` integrated over a range it does not vary across.
        This is the ``-v0*(v3 + 2*v4*(T-Tr))*(P-Pr)`` term of the Java applet's
        entropy.

        :param T: Temperature in K.
        :type T: num
        :param P0: Lower pressure limit of the integral in Pa.
        :type P0: num
        :param Pf: Upper pressure limit of the integral in Pa.
        :type Pf: num
        :return: Derivative in J/(mol·K).
        :rtype: num
        :raises ValueError: If T is not positive.
        """
        if T <= 0:
            raise ValueError(f"Temperature must be positive; got T={T}")
        return self.V0 * (self.v3 + 2.0 * self.v4 * (T - self.T0)) * (Pf - P0)

    def PdVint(self, T: num, V0: num, Vf: num) -> num:
        """Compute integral ∫P dV from V0 to Vf at constant temperature.

        Uses integration by parts to stay consistent with :meth:`VdPint`:
        ∫P dV = [PV] - ∫V dP, with the pressure limits taken from :meth:`P`.

        :param T: Temperature in K.
        :type T: num
        :param V0: Initial molar volume in m³/mol.
        :type V0: num
        :param Vf: Final molar volume in m³/mol.
        :type Vf: num
        :return: Integral value in J/mol.
        :rtype: num
        :raises ValueError: If either volume is off the physical branch.
        """
        P_initial = float(self.P(T, V0))
        P_final = float(self.P(T, Vf))
        return (P_final * Vf - P_initial * V0) - self.VdPint(T, P_initial, P_final)


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
