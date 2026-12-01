from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.constants import R
from scipy.differentiate import derivative
from scipy.optimize import brentq

type num = np.number[Any]
type branch = Literal["vapour", "liquid", "unstable", "stable"]
"""Which volume root :meth:`eos.V` should report when more than one exists.

``"vapour"`` and ``"liquid"`` are the two mechanically stable roots of a
sub-critical isotherm (``dP/dV < 0``), ``"unstable"`` is the root between them
where ``dP/dV > 0`` and which is never physically realised, and ``"stable"``
is whichever of the vapour and liquid roots has the lower Gibbs energy at
this (P, T). Every equation of state has a vapour branch; only a sub-critical
cubic has the other three, and asking for one that does not exist raises.
"""

_SCAN_RATIO = (1.0e-6, 1.0e6)
"""Multiplicative window, about the ideal-gas volume RT/P, that the default
:meth:`eos.volume_roots` scans for sign changes of ``P(T, V) - P``.

Wide enough to bracket both a tightly-packed condensed branch and a dilute
gas branch for any equation of state built from physically reasonable
parameters, without a caller having to say in advance how wide "wide" is.
"""

_SCAN_POINTS = 4000
"""Number of log-spaced volumes the default :meth:`eos.volume_roots` samples.

Coarse enough to evaluate quickly, fine enough that the three roots of a
sub-critical cubic isotherm do not fall inside the same scan interval and
get merged into one bracket.
"""

# Convergence targets for the default :meth:`eos.dVdPint_dT`. The absolute target
# is what makes the estimate converge at all for an EOS whose volume does not
# depend on temperature -- a Birch-Murnaghan solid, say -- where the derivative
# is identically zero and a relative target is unsatisfiable. 1e-8 J/(mol·K) is
# far below any entropy difference of physical interest and comfortably above
# the ~1e-10 noise the underlying root-finding leaves behind.
_dVdPint_dT_RTOL = 1.0e-10
_dVdPint_dT_ATOL = 1.0e-8


class eos(ABC):
    """Abstract base class for equations of state.

    Defines the interface that all EOS implementations must provide. Two
    methods are implemented here rather than declared, because they follow
    from :meth:`P` alone and so work for every model without being
    overridden: the default :meth:`volume_roots` (a bracket-and-scan search),
    and :meth:`V` itself, which is nothing but a choice among the roots
    :meth:`volume_roots` reports. A concrete EOS earns fast, exact volumes by
    overriding :meth:`volume_roots` with an analytical root finder --
    :class:`~model.thermo.eos.van_der_waals.VanDerWaals` and
    :class:`~model.thermo.eos.redlich_kwong.RedlichKwong` both do, since
    their pressure equation clears to a cubic -- but a new EOS that does not
    bother still gets branch-aware volumes for free.
    """

    def V(self, P: num, T: num, branch: branch = "vapour") -> num:
        """Compute molar volume from pressure and temperature.

        Below the critical temperature an equation of state may have more
        than one physically real volume at the same (P, T); ``branch``
        selects among them -- see :data:`branch` for what each option means.
        Written in terms of :meth:`_volume_roots_scalar` alone, so it is the
        same for every equation of state and is not overridden by
        implementations.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param branch: Which volume root to report. Defaults to "vapour",
            which is the single root every equation of state has always
            reported, so existing callers see no change.
        :type branch: branch
        :return: Molar volume in m³/mol.
        :rtype: num
        :raises ValueError: If ``branch`` names a root that does not exist at
                            this (P, T), or if no volume root exists at all.
        """
        n, V_lo, V_mid, V_hi = self._volume_roots_scalar(P, T)
        return _select_branch_scalar(n, V_lo, V_mid, V_hi, branch, self, P, T)

    def _volume_roots_scalar(self, P: num, T: num) -> tuple[int, float, float, float]:
        """Report the volume roots at (P, T) as the scalars :meth:`V` selects among.

        :meth:`V` wants one volume, and the only roots it can ever return are
        the lowest, the middle and the highest of them (see
        :func:`_select_branch_scalar`). This reports exactly those, as plain
        floats, so that an equation of state with a closed-form root finder
        can answer :meth:`V` without allocating an array per call -- which on
        the one-fluid mixtures is a few hundred thousand allocations a section
        sweep, to return one float each time.

        The default implementation reads them off :meth:`volume_roots`, so an
        equation of state need only implement whichever shape is natural to it
        and gets the other for free: the generic scan here is naturally an
        array, while :class:`~model.thermo.eos.van_der_waals.VanDerWaals` and
        the other cubics are naturally scalars and override this instead,
        deriving their :meth:`volume_roots` from it.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: ``(n, V_lo, V_mid, V_hi)``: how many real volume roots exist
            at (P, T), then the lowest, the ``n // 2``-th and the highest of
            them, in m³/mol. For a single root all three are that root.
        :rtype: tuple[int, float, float, float]
        :raises ValueError: If no volume root exists at all.
        """
        roots = self.volume_roots(P, T)
        n = roots.size
        return n, float(roots[0]), float(roots[n // 2]), float(roots[-1])

    def volume_roots(self, P: num, T: num) -> NDArray[num]:
        """Find every physically real molar volume at (P, T).

        Scans ``P(T, V) - P`` for sign changes over a log-spaced window about
        the ideal-gas volume ``RT/P`` and refines each crossing with Brent's
        method. Written in terms of :meth:`P` alone, so it holds for any
        equation of state and gives a new one branch-aware volumes without
        further code; override it where an analytical root finder exists.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Every real molar volume solving ``P(T, V) = P``, ascending,
                 in m³/mol.
        :rtype: NDArray[num]
        :raises ValueError: If P is not positive, or if the scan finds no
                            root at all.
        """
        if P <= 0:
            raise ValueError(f"Pressure must be positive; got P={P}")

        V_ideal = R * T / P
        grid = np.geomspace(
            V_ideal * _SCAN_RATIO[0], V_ideal * _SCAN_RATIO[1], _SCAN_POINTS)

        residual = np.full(grid.shape, np.nan)
        for i, V in enumerate(grid):
            try:
                residual[i] = float(self.P(T, float(V))) - P
            except (ArithmeticError, ValueError):
                continue

        roots: list[float] = []
        valid = np.flatnonzero(~np.isnan(residual))
        for a, b in zip(valid[:-1], valid[1:]):
            if b != a + 1:
                continue
            f_a, f_b = residual[a], residual[b]
            if f_a == 0.0:
                roots.append(float(grid[a]))
            elif f_a * f_b < 0.0:
                roots.append(brentq(
                    lambda V: float(self.P(T, float(V))) - P,
                    grid[a], grid[b]))
        if valid.size and residual[valid[-1]] == 0.0:
            roots.append(float(grid[valid[-1]]))

        if not roots:
            raise ValueError(
                f"No volume root found for P={P}, T={T}: the pressure "
                "residual did not change sign anywhere in "
                f"[{grid[0]:.3g}, {grid[-1]:.3g}] m³/mol.")
        return np.array(sorted(roots))

    @abstractmethod
    def P(self, T, V) -> np.typing.ArrayLike:
        """Compute pressure from temperature and molar volume.

        :param T: Temperature in K.
        :type T: float or np.ndarray
        :param V: Molar volume in m³/mol.
        :type V: float or np.ndarray
        :return: Pressure in Pa.
        :rtype: np.typing.ArrayLike
        """
        ...

    @abstractmethod
    def Z(self, T, V) -> np.typing.ArrayLike:
        """Compute compressibility factor from temperature and molar volume.

        :param T: Temperature in K.
        :type T: float or np.ndarray
        :param V: Molar volume in m³/mol.
        :type V: float or np.ndarray
        :return: Compressibility factor (dimensionless).
        :rtype: np.typing.ArrayLike
        """
        ...

    @abstractmethod
    def PdVint(self, T, V0, Vf):
        """Compute the integral ∫P dV from V0 to Vf at constant temperature.

        :param T: Temperature in K.
        :type T: float or np.ndarray
        :param V0: Initial molar volume in m³/mol.
        :type V0: float or np.ndarray
        :param Vf: Final molar volume in m³/mol.
        :type Vf: float or np.ndarray
        :return: Integral value in J/mol.
        :rtype: np.typing.ArrayLike
        """
        ...

    @abstractmethod
    def VdPint(self, T, P0, Pf):
        """Compute the integral ∫V dP from P0 to Pf at constant temperature.

        :param T: Temperature in K.
        :type T: float or np.ndarray
        :param P0: Initial pressure in Pa.
        :type P0: float or np.ndarray
        :param Pf: Final pressure in Pa.
        :type Pf: float or np.ndarray
        :return: Integral value in J/mol.
        :rtype: np.typing.ArrayLike
        """
        ...

    def dVdPint_dT(self, T: num, P0: num, Pf: num) -> num:
        """Compute the temperature derivative of :meth:`VdPint`.

        Returns ``(∂/∂T) ∫ V dP`` from P0 to Pf, equivalently
        ``∫ (∂V/∂T)_P dP`` over the same interval. This is the equation-of-state
        term in the standard-state entropy, ``S° = S₀ + ∫ Cp/T dT - dVdPint_dT``.

        The default differentiates :meth:`VdPint` numerically, so every
        equation of state has the method without further code. An
        implementation with a closed form should override it: the numerical
        estimate costs a dozen or more calls to :meth:`VdPint`, each of which
        may itself solve for a volume.

        :param T: Temperature in K at which the derivative is taken.
        :type T: num
        :param P0: Lower pressure limit of the integral in Pa.
        :type P0: num
        :param Pf: Upper pressure limit of the integral in Pa.
        :type Pf: num
        :return: Derivative in J/(mol·K).
        :rtype: num
        :raises ValueError: If T is not positive, or if the numerical estimate
                            fails to converge.
        """
        if T <= 0:
            raise ValueError(f"Temperature must be positive; got T={T}")
        if P0 == Pf:
            return 0.0

        def VdPint(T_trial: NDArray[np.float64]) -> NDArray[np.float64]:
            # The equations of state solve a cubic or run a bracketed search per
            # call and are scalar-only, so the elementwise loop SciPy expects here
            # has to be written out.
            trials = np.asarray(T_trial, dtype=float)
            values = [float(self.VdPint(float(t), P0, Pf)) for t in trials.ravel()]
            return np.array(values).reshape(trials.shape)

        result = derivative(VdPint, float(T), initial_step=1.0e-3 * float(T),
                            tolerances={"rtol": _dVdPint_dT_RTOL,
                                        "atol": _dVdPint_dT_ATOL})
        if not result.success:
            raise ValueError(
                f"Temperature derivative of the pressure integral did not converge "
                f"at P0={P0}, Pf={Pf}, T={T} (status={result.status}).")
        return float(result.df)


def _select_branch_scalar(n: int, V_lo: num, V_mid: num, V_hi: num,
                          branch: branch, eos_obj: eos, P: num, T: num) -> num:
    """Pick one volume from :meth:`eos._volume_roots_scalar` according to ``branch``.

    Takes the roots as the three scalars it can return rather than as the
    array they came from, because every ``branch`` reduces to one of those
    three positions and nothing here has to index the rest: "vapour" is the
    highest root, "liquid" the lowest, "unstable" the middle one, and "stable"
    is whichever of the lowest and highest has the lower Gibbs energy.

    :param n: Number of real volume roots at (P, T).
    :type n: int
    :param V_lo: Lowest root, in m³/mol.
    :type V_lo: num
    :param V_mid: The ``n // 2``-th root, in m³/mol -- the mechanically
        unstable branch of a sub-critical cubic.
    :type V_mid: num
    :param V_hi: Highest root, in m³/mol.
    :type V_hi: num
    :param branch: Which root to select; see :data:`branch`.
    :type branch: branch
    :param eos_obj: The equation of state the roots belong to, needed for the
        "stable" comparison, which reaches back into :meth:`eos.PdVint`.
    :type eos_obj: eos
    :param P: Pressure in Pa, the state the roots share.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: The selected molar volume in m³/mol.
    :rtype: num
    :raises ValueError: If ``branch`` is unrecognised, or names a root that
                        does not exist at this (P, T).
    """
    if branch == "vapour":
        return V_hi
    if branch == "liquid":
        if n < 3:
            raise ValueError(
                f"No liquid branch at P={P}, T={T}: only {n} volume "
                "root(s) exist there, so the state is supercritical or the "
                "equation of state has no liquid-vapour loop.")
        return V_lo
    if branch == "unstable":
        if n < 3:
            raise ValueError(
                f"No unstable branch at P={P}, T={T}: only {n} volume "
                "root(s) exist there, so there is no mechanically unstable "
                "interval between a liquid and a vapour root.")
        return V_mid
    if branch == "stable":
        if n == 1:
            return V_lo
        # F_vap - F_liq = -PdVint(V_liq -> V_vap), since dF = -P dV at fixed
        # T; G = F + P V at the pressure the two roots share, so the two
        # combine to the Gibbs energy difference below. Negative favours the
        # vapour branch.
        dG = -eos_obj.PdVint(T, V_lo, V_hi) + P * (V_hi - V_lo)
        return V_hi if dG < 0.0 else V_lo
    raise ValueError(
        f"Unknown branch {branch!r}; expected 'vapour', 'liquid', "
        "'unstable' or 'stable'.")


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
