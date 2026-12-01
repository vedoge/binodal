"""Common tangents found with their slope, not their feet, as the unknown.

The obvious formulation treats both feet as unknowns and asks a two-dimensional
root-finder to match both chemical potentials at once. This project used to, with
``fsolve``. Where one phase is far stiffer than the other -- a line compound
against a solution -- the linear model of that system is good only over a tiny
step, and the root-finder routinely threw the softer phase's foot out of the
representable range.

This module splits the problem along the Legendre transform instead. Fix the
tangent's slope ``s`` (the exchange potential ``mu1 - mu2``). Within one canyon
of a phase, ``dG`` is monotone, so the foot ``X(s)`` solving ``dG(X) = s`` is
unique and can be bracketed. Its intercept with ``X = 0``,
``mu2(s) = G(X(s)) - X(s) s``, is then a function of ``s`` alone, and two
phases share a tangent where their intercepts agree::

    F(s) = mu2_A(s) - mu2_B(s) = 0,        F'(s) = X_B(s) - X_A(s)

Every step is a bracketed one-dimensional search, so each phase is handled at
its own scale and no step can leave the domain. The near-critical degeneracy
``X_A = X_B`` is still there -- it is ``F' = 0`` -- because it is physical, but
it now shows up as a double root of a scalar function rather than a singular
Jacobian.

A foot beyond float64 reach falls out of the same construction. Towards an end
of the composition axis ``dG`` diverges, so every slope has a foot in a canyon
reaching that end, but past ``dG(_X_HI)`` (or below ``dG(_X_LO)``) the foot is
not representable. It is then held at the end of the axis, and the tangent is
reported as pinned (see :attr:`common_tangent.pinned`).
"""
from __future__ import annotations

from typing import Any, Callable, Literal, Optional

import numpy as np
from scipy.optimize import brentq
from scipy.special import logit

from config import (PIN_MAXITER as _MAXITER, SLOPE_EDGE_STEP as _EDGE_STEP, _X_TOL,
                    SLOPE_GRID_POINTS as _GRID, SOLVE_TOL as _SOLVE_TOL)
from model.thermo import phase

from .common_tangent import _X_HI, _X_LO, _composition, common_tangent
from .tangent_list import tangent_list

type num = np.number[Any]

type _foot = tuple[float, Optional[Literal["hi", "lo"]]]
"""A tangency foot and, if it is held at an end of the axis, which end."""


def _safe_newton(f: Callable[[float], tuple[float, float]], a: float, b: float,
                 f_a: float, f_b: float, x0: float) -> float:
    """Find a bracketed root by Newton's method, falling back to bisection.

    Newton steps are taken while they stay strictly inside the current
    bracket and at least halve it; otherwise the bracket is bisected. The root
    is therefore never lost, and convergence is quadratic once Newton takes
    over. Every search in this module has an analytic derivative to hand --
    ``G''`` for a foot, ``X_B - X_A`` for the intercept mismatch -- so this
    takes a handful of evaluations where Brent's method, which ignores it,
    takes around ten.

    :param f: Function returning ``(value, derivative)``.
    :type f: Callable[[float], tuple[float, float]]
    :param a: One end of the bracket.
    :type a: float
    :param b: The other end.
    :type b: float
    :param f_a: ``f`` at ``a``.
    :type f_a: float
    :param f_b: ``f`` at ``b``; of opposite sign to ``f_a``, or either zero.
    :type f_b: float
    :param x0: Starting point, inside the bracket.
    :type x0: float
    :return: The root, to :data:`config.SOLVE_TOL` plus four ulps of itself.
    :rtype: float
    :raises ValueError: If the end values do not bracket a root.
    :raises ArithmeticError: If the search does not converge within
        :data:`config.PIN_MAXITER` steps.
    """
    if f_a == 0.0:
        return a
    if f_b == 0.0:
        return b
    if f_a * f_b > 0.0:
        raise ValueError(f"f({a}) = {f_a} and f({b}) = {f_b} do not bracket a root.")
    lo, hi = (a, b) if f_a < 0.0 else (b, a)
    x = x0 if min(a, b) < x0 < max(a, b) else 0.5 * (a + b)
    width = abs(b - a)
    for _ in range(_MAXITER):
        value, slope = f(x)
        if value == 0.0:
            return x
        if value < 0.0:
            lo = x
        else:
            hi = x
        step = value / slope if slope != 0.0 and np.isfinite(slope) else np.inf
        x_new = x - step
        if not (min(lo, hi) < x_new < max(lo, hi)) or abs(step) > 0.5 * width:
            x_new = 0.5 * (lo + hi)
        width = abs(x_new - x)
        if width <= _SOLVE_TOL + 4.0 * np.finfo(float).eps * abs(x_new):
            return x_new
        x = x_new
    raise ArithmeticError(f"No convergence in {_MAXITER} steps on [{a}, {b}].")


class _canyon:
    """One convex stretch of a phase's Gibbs curve, inverted for its tangency foot.

    :ivar ph: The phase.
    :ivar open_lo: True if the canyon reaches ``X = 0``, so a slope below its
        representable range still has a (pinned) foot.
    :ivar open_hi: True if the canyon reaches ``X = 1``, likewise above.
    :ivar s_lo: ``dG`` at the canyon's lower representable end.
    :ivar s_hi: ``dG`` at the canyon's upper representable end.
    :ivar samples: ``dG`` at :data:`config.SLOPE_GRID_POINTS` logit-spaced
        points across the canyon, ascending.
    """

    ph: phase
    open_lo: bool
    open_hi: bool
    s_lo: float
    s_hi: float
    samples: np.ndarray

    def __init__(self, ph: phase, lo: float, hi: float, P: num, T: num):
        """Sample a canyon's slope range.

        :param ph: Phase the canyon belongs to.
        :type ph: phase
        :param lo: Lower composition bound, as :meth:`phase.canyons` gives it.
        :type lo: float
        :param hi: Upper composition bound, likewise.
        :type hi: float
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :raises ArithmeticError: If ``dG`` is not finite across the canyon or
            fails to increase across it, either of which breaks the monotone
            inversion every search here relies on.
        """
        self.ph, self._P, self._T = ph, P, T
        self.open_lo, self.open_hi = lo <= 0.0, hi >= 1.0
        self._u_lo = float(logit(max(float(lo), _X_LO)))
        self._u_hi = float(logit(min(float(hi), _X_HI)))
        # An end inside the axis may be a corner, where dG belongs to the
        # neighbouring canyon's branch; see config.SLOPE_EDGE_STEP.
        if not self.open_lo:
            self._u_lo += _EDGE_STEP * max(1.0, abs(self._u_lo))
        if not self.open_hi:
            self._u_hi -= _EDGE_STEP * max(1.0, abs(self._u_hi))
        self._u = np.linspace(self._u_lo, self._u_hi, _GRID)
        self.samples = np.array([self._dG(v) for v in self._u])
        if not np.all(np.isfinite(self.samples)):
            raise ArithmeticError(
                f"dG is not finite across canyon ({lo}, {hi}) of {ph} at P={P}, T={T}.")
        if not np.all(np.diff(self.samples) >= 0.0):
            raise ArithmeticError(
                f"dG does not increase across canyon ({lo}, {hi}) of {ph} at "
                f"P={P}, T={T}; the canyon is not convex.")
        self.s_lo, self.s_hi = float(self.samples[0]), float(self.samples[-1])

    def _dG(self, u: float) -> float:
        """Evaluate ``dG`` at a logit coordinate.

        :param u: Logit coordinate.
        :type u: float
        :return: ``dG`` in J/mol.
        :rtype: float
        """
        return float(self.ph.dG(_composition(u), self._P, self._T))

    def _dG_and_curvature(self, u: float) -> tuple[float, float]:
        """Evaluate ``dG`` and its derivative with respect to the logit coordinate.

        :param u: Logit coordinate.
        :type u: float
        :return: ``(dG, G'' X (1 - X))`` in J/mol. The second entry may be
            non-finite where ``G''`` overflows at the ends of the axis, and
            :func:`_safe_newton` bisects there.
        :rtype: tuple[float, float]
        """
        X = _composition(u)
        return (float(self.ph.dG(X, self._P, self._T)),
                float(self.ph.d2G(X, self._P, self._T)) * X * (1.0 - X))

    def foot(self, s: float) -> Optional[_foot]:
        """Find the foot of a tangent of slope ``s`` in this canyon.

        The search is confined to the cell of the sample grid whose ``dG``
        values bracket ``s`` -- known from construction, at no further cost --
        and started from linear interpolation across it.

        :param s: Tangent slope in J/mol.
        :type s: float
        :return: The foot, pinned at the axis end it lies beyond if it is not
            representable; None if the canyon holds no foot of that slope
            (``s`` outside its range at an end bounded by a spinodal or corner).
        :rtype: Optional[_foot]
        """
        if s < self.s_lo:
            return (_X_LO, "lo") if self.open_lo else None
        if s > self.s_hi:
            return (_X_HI, "hi") if self.open_hi else None
        k = min(max(int(np.searchsorted(self.samples, s)) - 1, 0), _GRID - 2)
        u_a, u_b = float(self._u[k]), float(self._u[k + 1])
        f_a, f_b = float(self.samples[k]) - s, float(self.samples[k + 1]) - s
        u_0 = u_a + (u_b - u_a) * f_a / (f_a - f_b) if f_a != f_b else 0.5 * (u_a + u_b)

        def mismatch(u: float) -> tuple[float, float]:
            dG, curvature = self._dG_and_curvature(u)
            return dG - s, curvature

        return _composition(_safe_newton(mismatch, u_a, u_b, f_a, f_b, u_0)), None

    def intercept(self, s: float) -> Optional[tuple[float, _foot]]:
        """Intercept with ``X = 0`` of this canyon's tangent of slope ``s``.

        The intercept is ``mu2`` on the tangent line. For a pinned foot it is
        the line of slope ``s`` through the curve at the pin.

        :param s: Tangent slope in J/mol.
        :type s: float
        :return: ``(mu2, foot)``, or None if the canyon has no foot of that slope.
        :rtype: Optional[tuple[float, _foot]]
        """
        foot = self.foot(s)
        if foot is None:
            return None
        X = foot[0]
        return float(self.ph.G(X, self._P, self._T)) - X * s, foot


def _slope_window(A: _canyon, B: _canyon) -> Optional[tuple[float, float]]:
    """Range of slopes over which both canyons have a foot and a root can lie.

    A canyon bounded by a spinodal or corner limits the slope to its own range
    on that side. One reaching an end of the axis does not, since its foot is
    pinned there instead. Where *both* reach the same end, the window stops at
    the larger of their representable bounds: beyond it both feet are pinned to
    the same composition, ``F`` is constant, and there is no root.

    :param A: First canyon.
    :type A: _canyon
    :param B: Second canyon.
    :type B: _canyon
    :return: ``(s_lo, s_hi)``, or None if the window is empty.
    :rtype: Optional[tuple[float, float]]
    """
    if A.open_lo and B.open_lo:
        lo = min(A.s_lo, B.s_lo)
    else:
        lo = max(-np.inf if A.open_lo else A.s_lo, -np.inf if B.open_lo else B.s_lo)
    if A.open_hi and B.open_hi:
        hi = max(A.s_hi, B.s_hi)
    else:
        hi = min(np.inf if A.open_hi else A.s_hi, np.inf if B.open_hi else B.s_hi)
    return (lo, hi) if lo < hi else None


def _pair_roots(A: _canyon, B: _canyon) -> list[tuple[_foot, _foot]]:
    """Find every common tangent between two canyons.

    Scans the intercept mismatch ``F(s)`` across the slope window on the
    canyons' own sample grids, splits the window at every turn of ``F``, and
    refines each sign change with :func:`_safe_newton`. A sign change can only
    be a simple root, so a root where
    ``F' = X_B - X_A`` vanishes -- the feet coinciding, which is no tie line --
    is never reported.

    :param A: First canyon.
    :type A: _canyon
    :param B: Second canyon.
    :type B: _canyon
    :return: ``(foot_A, foot_B)`` for each tangent, in ascending slope.
    :rtype: list[tuple[_foot, _foot]]
    """
    window = _slope_window(A, B)
    if window is None:
        return []
    lo, hi = window
    grid = np.concatenate([[lo, hi], A.samples, B.samples])
    grid = np.unique(grid[(grid >= lo) & (grid <= hi)])

    def evaluate(s: float) -> tuple[float, float]:
        (mu2_A, (X_A, _)), (mu2_B, (X_B, _)) = A.intercept(s), B.intercept(s)
        return mu2_A - mu2_B, X_B - X_A

    def dF(s: float) -> float:
        return evaluate(s)[1]

    # F turns only where the feet cross (F' = X_B - X_A = 0). Locating those
    # crossings first splits the window into stretches on which F is monotone,
    # so each stretch holds at most one root and its end values bracket it.
    # Without this, two roots either side of a narrow turn -- a solution's tie
    # lines to both flanks of a line compound -- share one grid cell and the
    # scan sees no sign change at all.
    values = {float(s): evaluate(s) for s in grid}
    points = sorted(values)
    turns = [brentq(dF, s0, s1, xtol=_SOLVE_TOL, maxiter=_MAXITER)
             for s0, s1 in zip(points[:-1], points[1:])
             if values[s0][1] * values[s1][1] < 0.0]
    values.update({s: evaluate(s) for s in turns})
    points = sorted(values)
    slopes = [s for s in points if values[s][0] == 0.0]
    for s0, s1 in zip(points[:-1], points[1:]):
        f0, f1 = values[s0][0], values[s1][0]
        if f0 * f1 < 0.0:
            # Within a stretch free of turns F is monotone, so the secant
            # through the ends is a safe start for Newton with F' = X_B - X_A.
            slopes.append(_safe_newton(evaluate, s0, s1, f0, f1,
                                       s0 + (s1 - s0) * f0 / (f0 - f1)))
    feet = [(A.foot(s), B.foot(s)) for s in sorted(slopes)]
    # Both feet pinned can only happen at the window's edge, where they sit on
    # the same composition: no tie line.
    return [(a, b) for a, b in feet if not (a[1] and b[1])]


def _canyons(ph: phase, P: num, T: num) -> list[_canyon]:
    """Wrap each canyon of a phase for inversion.

    :param ph: Phase.
    :type ph: phase
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: One :class:`_canyon` per entry of :meth:`phase.canyons`.
    :rtype: list[_canyon]
    """
    return [_canyon(ph, lo, hi, P, T) for lo, hi in ph.canyons(P, T)]


def _tangents(A: _canyon, B: _canyon, P: num, T: num) -> list[common_tangent]:
    """Build the tangents between two canyons as :class:`common_tangent` objects.

    :param A: First canyon.
    :type A: _canyon
    :param B: Second canyon.
    :type B: _canyon
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    A foot can be representable and still too close to an end of the axis for
    the tangent conditions to be checked there: at ``1 - X`` of order 1e-13 the
    spacing of float64 near 1 leaves ``(1 - X) G'`` -- and with it ``mu1`` --
    uncertain by more than :data:`config.TOLERANCE`. Example 10's Quartz meets
    Cristobalite's tie line there at 1200 K. Such a root is retried with that
    foot pinned at the end of the axis, and accepted if the pin is faithful,
    as for a foot beyond reach (see :attr:`common_tangent.pinned`).

    :return: Each root of :func:`_pair_roots`, judged by
        :meth:`common_tangent.is_common_tangent`; invalid ones included, with
        ``valid`` False.
    :rtype: list[common_tangent]
    """
    tangents = []
    for (X_A, pin_A), (X_B, pin_B) in _pair_roots(A, B):
        tangent = common_tangent(A.ph, B.ph, X_A, X_B, P, T, pinned=pin_A or pin_B)
        # Feet that coincide are no tie line, and pinning one of them would
        # manufacture one: two identical curves have F = 0 at every slope.
        if not tangent.valid and not (pin_A or pin_B) and abs(X_A - X_B) > _X_TOL:
            (X_l, C_l), (X_r, C_r) = sorted(((X_A, A), (X_B, B)), key=lambda f: f[0])
            if C_r.open_hi:
                tangent = common_tangent(C_l.ph, C_r.ph, X_l, _X_HI, P, T, pinned="hi")
            if not tangent.valid and C_l.open_lo:
                tangent = common_tangent(C_l.ph, C_r.ph, _X_LO, X_r, P, T, pinned="lo")
        tangents.append(tangent)
    return tangents


def slope_tangents(ph1: phase, ph2: phase, P: num, T: num) -> tangent_list:
    """Find every common tangent between two phases, or of one phase with itself.

    Every pair of canyons is searched -- one from each phase, or two distinct
    canyons of the same phase when ``ph1 is ph2`` -- so no tangent depends on a
    seed landing in the right basin. Metastable tangents are returned along
    with stable ones; choosing between them is the hull walk's job.

    :param ph1: First phase.
    :type ph1: phase
    :param ph2: Second phase, or ``ph1`` itself for its self-tangents.
    :type ph2: phase
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: The distinct valid tangents.
    :rtype: tangent_list
    :raises ArithmeticError: If a canyon cannot be inverted; see :class:`_canyon`.
    """
    tangents = tangent_list()
    C1 = _canyons(ph1, P, T)
    C2 = C1 if ph2 is ph1 else _canyons(ph2, P, T)
    for i, A in enumerate(C1):
        for j, B in enumerate(C2):
            if ph2 is ph1 and j <= i:
                continue
            for tangent in _tangents(A, B, P, T):
                tangents.add_unique(tangent)
    return tangents
