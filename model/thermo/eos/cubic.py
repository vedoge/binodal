"""Closed-form real roots of a monic cubic, for the cubic equations of state.

:func:`numpy.roots` finds a cubic's roots as the eigenvalues of its companion
matrix: accurate, but about 20 µs a call, and the van der Waals volume solve is
called millions of times in one phase-diagram trace (every Gibbs energy of a
one-fluid mixture needs one). This is the textbook closed form -- Viète's
trigonometric solution when all three roots are real, Cardano's otherwise --
followed by Newton polishing on the original cubic, at a small fraction of the
cost.

Two shapes of the same answer are offered. :func:`real_cubic_roots_scalar` is
the worker and returns plain floats; :func:`real_cubic_roots` packs them into
an array for callers that want one. The scalar form exists because the hot
path through :meth:`~model.thermo.eos.eos.eos.V` wants a single volume out of
this: it asks for the roots, discards those below an excluded volume and keeps
one of what remains. Routed through arrays that is three allocations and a
boolean mask per call to produce one float, which at a few hundred thousand
calls a section sweep costs more than the root-finding itself.
:func:`roots_above` therefore does the discarding on the scalars directly,
reporting only the three positions -- lowest, middle and highest --
:func:`~model.thermo.eos.eos._select_branch_scalar` can actually select among.
"""
from __future__ import annotations

import math
import sys

import numpy as np
from numpy.typing import NDArray

_NEWTON_STEPS = 2
"""Most Newton steps polishing each root. The closed form starts within about
1e-9 relative even where the shift cancels worst, so one quadratically
convergent step reaches rounding; the second is taken only if it still helps."""


def real_cubic_roots_scalar(c2: float, c1: float, c0: float,
                            imag_tol: float) -> tuple[int, float, float, float]:
    """Find the real roots of ``x^3 + c2 x^2 + c1 x + c0`` as scalars.

    Substituting ``x = t - c2/3`` removes the quadratic term, leaving
    ``t^3 + p t + q`` with discriminant sign set by
    ``D = (q/2)^2 + (p/3)^3``:

    * ``D < 0``: three distinct real roots,
      ``t_k = 2 sqrt(-p/3) cos(theta/3 - 2 pi k/3)``,
      ``cos(theta) = (3q / 2p) sqrt(-3/p)``.
    * ``D >= 0``: one real root ``t = u - p/(3u)`` with
      ``u^3 = -q/2 - sign(q) sqrt(D)`` -- the sign chosen so that nothing
      cancels -- and a complex pair ``-t/2 ± i (sqrt 3 / 2) |u + p/(3u)|``.

    A complex pair whose imaginary part is below ``imag_tol`` is returned as a
    repeated real root, the same test the callers applied to
    :func:`numpy.roots`, so a state within rounding of a double root (a
    spinodal or critical point) keeps both of its coincident branches.

    The three-real-root case comes out ascending without being sorted:
    ``theta`` lies in ``[0, pi]``, so ``(theta - 2 pi k)/3`` for ``k = 2, 1,
    0`` sweeps ``[-4pi/3, pi/3]``, on which the cosine is increasing, and the
    prefactor ``2 sqrt(-p/3)`` is positive.

    The shift by ``c2/3`` cancels against a root much smaller than it -- a
    liquid volume beside ``RT/P`` at low pressure -- costing digits in
    proportion to their ratio, so every root is then polished by Newton's
    method on the original cubic. A step is taken only while it shrinks the
    residual and stays within half the distance to the nearest *distinct*
    other root, so polishing cannot carry one root onto its neighbour, and the
    ascending order survives it.

    :param c2: Coefficient of ``x^2``.
    :type c2: float
    :param c1: Coefficient of ``x``.
    :type c1: float
    :param c0: Constant term.
    :type c0: float
    :param imag_tol: Largest imaginary part of a complex pair still counted as
        a (double) real root, in the units of ``x``.
    :type imag_tol: float
    :return: ``(n, r0, r1, r2)``: the number of real roots, one or three,
        followed by the roots ascending, with multiplicity for a near-double
        root. Slots past ``n`` repeat the last real root rather than carrying
        a sentinel, so a caller that ignores ``n`` still sees a real number.
    :rtype: tuple[int, float, float, float]
    """
    s = c2 / 3.0
    p = c1 - c2 * s
    q = c0 - s * c1 + 2.0 * s**3
    D = (0.5 * q)**2 + (p / 3.0)**3

    if D < 0.0:
        # p < 0 here, since D < 0 needs (p/3)^3 < 0.
        m = 2.0 * math.sqrt(-p / 3.0)
        theta = math.acos(max(-1.0, min(1.0, 3.0 * q / (p * m))))
        r0 = m * math.cos((theta - 4.0 * math.pi) / 3.0) - s
        r1 = m * math.cos((theta - 2.0 * math.pi) / 3.0) - s
        r2 = m * math.cos(theta / 3.0) - s
        return (3,
                _polish_one(r0, _reach(r0, math.inf, r1), c2, c1, c0),
                _polish_one(r1, _reach(r1, r0, r2), c2, c1, c0),
                _polish_one(r2, _reach(r2, r1, math.inf), c2, c1, c0))

    u = -math.cbrt(0.5 * q + math.copysign(math.sqrt(D), q))
    v = -p / (3.0 * u) if u != 0.0 else 0.0
    single = u + v - s
    if 0.5 * math.sqrt(3.0) * abs(u - v) >= imag_tol:
        root = _polish_one(single, math.inf, c2, c1, c0)
        return 1, root, root, root

    double = -0.5 * (u + v) - s
    # The double root is the repeated one, so it has no distinct neighbour on
    # its own side and is bounded only by the single root on the other.
    reach = math.inf if double == single else 0.5 * abs(single - double)
    lo = _polish_one(double, reach, c2, c1, c0)
    hi = _polish_one(single, reach, c2, c1, c0)
    if double > single:
        lo, hi = hi, lo
        return 3, lo, hi, hi
    return 3, lo, lo, hi


def real_cubic_roots(c2: float, c1: float, c0: float,
                     imag_tol: float) -> NDArray[np.float64]:
    """Find the real roots of ``x^3 + c2 x^2 + c1 x + c0``, as an array.

    The array shape of :func:`real_cubic_roots_scalar`, for callers that want
    to index or count the roots rather than select one of them.

    :param c2: Coefficient of ``x^2``.
    :type c2: float
    :param c1: Coefficient of ``x``.
    :type c1: float
    :param c0: Constant term.
    :type c0: float
    :param imag_tol: Largest imaginary part of a complex pair still counted as
        a (double) real root, in the units of ``x``.
    :type imag_tol: float
    :return: The real roots, ascending, with multiplicity for a near-double root.
    :rtype: NDArray[np.float64]
    """
    n, r0, r1, r2 = real_cubic_roots_scalar(c2, c1, c0, imag_tol)
    return np.array((r0, r1, r2)[:n])


def roots_above(n: int, r0: float, r1: float, r2: float,
                lower: float) -> tuple[int, float, float, float]:
    """Discard the roots at or below ``lower`` and report what branch selection needs.

    The roots arrive ascending, so those that survive are a suffix of them and
    no comparison has to be repeated. Only three positions of that suffix are
    ever selected among -- its lowest, its middle and its highest, which is
    exactly what :func:`~model.thermo.eos.eos._select_branch_scalar` asks for
    -- so those are what this returns, in place of the surviving roots
    themselves.

    :param n: Number of real roots in ``r0, r1, r2``, from
        :func:`real_cubic_roots_scalar`.
    :type n: int
    :param r0: Lowest root.
    :type r0: float
    :param r1: Middle root, meaningful only if ``n == 3``.
    :type r1: float
    :param r2: Highest root, meaningful only if ``n == 3``.
    :type r2: float
    :param lower: Exclusive lower bound a root must exceed to survive, in the
        units of ``x``.
    :type lower: float
    :return: ``(m, lo, mid, hi)``: how many roots exceed ``lower``, then the
        lowest, the ``m // 2``-th and the highest of them. All three are
        ``nan`` when ``m`` is zero.
    :rtype: tuple[int, float, float, float]
    """
    if n == 1:
        return (1, r0, r0, r0) if r0 > lower else (0, math.nan, math.nan, math.nan)
    if r0 > lower:
        return 3, r0, r1, r2
    if r1 > lower:
        return 2, r1, r2, r2
    if r2 > lower:
        return 1, r2, r2, r2
    return 0, math.nan, math.nan, math.nan


def roots_array(n: int, lo: float, mid: float, hi: float) -> NDArray[np.float64]:
    """Repack a ``(count, lo, mid, hi)`` triple as the ascending roots themselves.

    The inverse of :func:`roots_above`'s packing, for the array-shaped
    :meth:`~model.thermo.eos.eos.eos.volume_roots`. Exact only for ``n <= 3``,
    which is all a cubic can have: a longer root list cannot be recovered from
    three of its entries.

    :param n: Number of roots, at most three.
    :type n: int
    :param lo: Lowest root.
    :type lo: float
    :param mid: Middle root, meaningful only if ``n == 3``.
    :type mid: float
    :param hi: Highest root.
    :type hi: float
    :return: The ``n`` roots, ascending.
    :rtype: NDArray[np.float64]
    :raises ValueError: If ``n`` exceeds three.
    """
    if n == 1:
        return np.array((lo,))
    if n == 2:
        return np.array((lo, hi))
    if n == 3:
        return np.array((lo, mid, hi))
    raise ValueError(f"A cubic has at most three real roots; got n={n}.")


def real_cubic_roots_vec(c2: NDArray[np.float64], c1: NDArray[np.float64],
                         c0: NDArray[np.float64], imag_tol: float
                         ) -> tuple[NDArray[np.int_], NDArray[np.float64],
                                    NDArray[np.float64], NDArray[np.float64]]:
    """Find the real roots of many cubics ``x^3 + c2 x^2 + c1 x + c0`` at once.

    The array twin of :func:`real_cubic_roots_scalar`, for callers that solve
    one cubic per point of a grid -- a composition scan of a one-fluid
    mixture -- where the scalar worker's per-call overhead dominates. Every
    branch of the scalar worker is evaluated on every element and the right
    one picked by mask, so each element gets the same closed form, the same
    near-double-root test and the same guarded Newton polish as the scalar
    path. Elements outside a branch compute throwaway values there, so
    floating-point warnings are suppressed internally.

    :param c2: Coefficients of ``x^2``.
    :type c2: NDArray[np.float64]
    :param c1: Coefficients of ``x``, broadcastable with ``c2``.
    :type c1: NDArray[np.float64]
    :param c0: Constant terms, broadcastable with ``c2``.
    :type c0: NDArray[np.float64]
    :param imag_tol: Largest imaginary part of a complex pair still counted as
        a (double) real root, in the units of ``x``.
    :type imag_tol: float
    :return: ``(n, r0, r1, r2)`` elementwise, with the meaning
        :func:`real_cubic_roots_scalar` gives the scalars.
    :rtype: tuple[NDArray[np.int_], NDArray[np.float64], NDArray[np.float64],
        NDArray[np.float64]]
    """
    c2, c1, c0 = np.broadcast_arrays(*(np.asarray(c, dtype=float) for c in (c2, c1, c0)))
    with np.errstate(all="ignore"):
        s = c2 / 3.0
        p = c1 - c2 * s
        q = c0 - s * c1 + 2.0 * s**3
        D = (0.5 * q)**2 + (p / 3.0)**3
        three_distinct = D < 0.0

        # Three distinct real roots (Viete).
        m = 2.0 * np.sqrt(-p / 3.0)
        theta = np.arccos(np.clip(3.0 * q / (p * m), -1.0, 1.0))
        t0 = m * np.cos((theta - 4.0 * np.pi) / 3.0) - s
        t1 = m * np.cos((theta - 2.0 * np.pi) / 3.0) - s
        t2 = m * np.cos(theta / 3.0) - s
        t0p = _polish_vec(t0, _reach_vec(t0, np.inf, t1), c2, c1, c0)
        t1p = _polish_vec(t1, _reach_vec(t1, t0, t2), c2, c1, c0)
        t2p = _polish_vec(t2, _reach_vec(t2, t1, np.inf), c2, c1, c0)

        # One real root and a complex pair, possibly a near-double root (Cardano).
        u = -np.cbrt(0.5 * q + np.copysign(np.sqrt(D), q))
        v = np.where(u != 0.0, -p / (3.0 * u), 0.0)
        single = u + v - s
        complex_pair = 0.5 * np.sqrt(3.0) * np.abs(u - v) >= imag_tol
        double = -0.5 * (u + v) - s
        reach = np.where(double == single, np.inf, 0.5 * np.abs(single - double))
        lone = _polish_vec(single, np.inf, c2, c1, c0)
        d_lo = _polish_vec(double, reach, c2, c1, c0)
        d_hi = _polish_vec(single, reach, c2, c1, c0)
        flip = double > single
        d_lo, d_hi = np.where(flip, d_hi, d_lo), np.where(flip, d_lo, d_hi)
        d_mid = np.where(flip, d_hi, d_lo)

    one = ~three_distinct & complex_pair
    n = np.where(one, 1, 3)
    r0 = np.select([three_distinct, one], [t0p, lone], d_lo)
    r1 = np.select([three_distinct, one], [t1p, lone], d_mid)
    r2 = np.select([three_distinct, one], [t2p, lone], d_hi)
    return n, r0, r1, r2


def roots_above_vec(n: NDArray[np.int_], r0: NDArray[np.float64],
                    r1: NDArray[np.float64], r2: NDArray[np.float64],
                    lower: NDArray[np.float64]
                    ) -> tuple[NDArray[np.int_], NDArray[np.float64],
                               NDArray[np.float64], NDArray[np.float64]]:
    """Discard the roots at or below ``lower``, elementwise.

    The array twin of :func:`roots_above`, applied to the output of
    :func:`real_cubic_roots_vec`.

    :param n: Number of real roots per element, one or three.
    :type n: NDArray[np.int_]
    :param r0: Lowest roots.
    :type r0: NDArray[np.float64]
    :param r1: Middle roots, meaningful only where ``n == 3``.
    :type r1: NDArray[np.float64]
    :param r2: Highest roots, meaningful only where ``n == 3``.
    :type r2: NDArray[np.float64]
    :param lower: Exclusive lower bound a root must exceed to survive.
    :type lower: NDArray[np.float64]
    :return: ``(m, lo, mid, hi)`` elementwise, with the meaning
        :func:`roots_above` gives the scalars; ``nan`` where ``m`` is zero.
    :rtype: tuple[NDArray[np.int_], NDArray[np.float64], NDArray[np.float64],
        NDArray[np.float64]]
    """
    nan = np.full(np.shape(r0), np.nan)
    cubic = n == 3
    keep3 = cubic & (r0 > lower)
    keep2 = cubic & ~keep3 & (r1 > lower)
    top = np.where(cubic, r2, r0)
    keep1 = ~keep3 & ~keep2 & (top > lower)
    m = np.select([keep3, keep2, keep1], [3, 2, 1], 0)
    lo = np.select([keep3, keep2, keep1], [r0, r1, top], nan)
    mid = np.select([keep3, keep2, keep1], [r1, r2, top], nan)
    hi = np.select([keep3, keep2, keep1], [r2, r2, top], nan)
    return m, lo, mid, hi


def _reach_vec(start: NDArray[np.float64], below: NDArray[np.float64] | float,
               above: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """Elementwise :func:`_reach`.

    :param start: The roots being bounded.
    :type start: NDArray[np.float64]
    :param below: The roots just below them, or ``inf``.
    :type below: NDArray[np.float64] | float
    :param above: The roots just above them, or ``inf``.
    :type above: NDArray[np.float64] | float
    :return: The permitted displacements, possibly ``inf``.
    :rtype: NDArray[np.float64]
    """
    reach = np.full(np.shape(start), np.inf)
    reach = np.where(below != start, np.minimum(reach, 0.5 * np.abs(below - start)), reach)
    return np.where(above != start, np.minimum(reach, 0.5 * np.abs(above - start)), reach)


def _polish_vec(start: NDArray[np.float64], reach: NDArray[np.float64] | float,
                c2: NDArray[np.float64], c1: NDArray[np.float64],
                c0: NDArray[np.float64]) -> NDArray[np.float64]:
    """Elementwise :func:`_polish_one`: an element stops at its first rejected step.

    :param start: Approximate roots from the closed form.
    :type start: NDArray[np.float64]
    :param reach: Largest displacement from ``start`` each result may take.
    :type reach: NDArray[np.float64] | float
    :param c2: Coefficients of ``x^2``.
    :type c2: NDArray[np.float64]
    :param c1: Coefficients of ``x``.
    :type c1: NDArray[np.float64]
    :param c0: Constant terms.
    :type c0: NDArray[np.float64]
    :return: The refined roots.
    :rtype: NDArray[np.float64]
    """
    x = start
    fx = ((x + c2) * x + c1) * x + c0
    active = np.ones(np.shape(x), dtype=bool)
    for _ in range(_NEWTON_STEPS):
        slope = (3.0 * x + 2.0 * c2) * x + c1
        active &= (fx != 0.0) & (slope != 0.0)
        x_new = x - fx / np.where(active, slope, 1.0)
        f_new = ((x_new + c2) * x_new + c1) * x_new + c0
        active &= (np.abs(x_new - start) <= reach) & (np.abs(f_new) < np.abs(fx))
        x = np.where(active, x_new, x)
        fx = np.where(active, f_new, fx)
    return x


def _reach(start: float, below: float, above: float) -> float:
    """Half the distance from a root to its nearest *distinct* neighbour.

    How far :func:`_polish_one` may move the root before it risks landing on
    the one next to it. A neighbour equal to ``start`` is a repeated root
    rather than a distinct one and imposes no bound; an absent neighbour is
    passed as an infinity.

    :param start: The root being bounded.
    :type start: float
    :param below: The root just below it, or ``inf`` if there is none.
    :type below: float
    :param above: The root just above it, or ``inf`` if there is none.
    :type above: float
    :return: The permitted displacement, possibly ``inf``.
    :rtype: float
    """
    reach = math.inf
    if below != start:
        reach = min(reach, 0.5 * abs(below - start))
    if above != start:
        reach = min(reach, 0.5 * abs(above - start))
    return reach


def _polish_one(start: float, reach: float, c2: float, c1: float,
                c0: float) -> float:
    """Refine one root by guarded Newton steps on the original cubic.

    A step is kept only if it lowers the residual and moves the root less than
    ``reach``, which is what keeps the roots in order.

    :param start: Approximate root from the closed form.
    :type start: float
    :param reach: Largest displacement from ``start`` the result may take; see
        :func:`_reach`.
    :type reach: float
    :param c2: Coefficient of ``x^2``.
    :type c2: float
    :param c1: Coefficient of ``x``.
    :type c1: float
    :param c0: Constant term.
    :type c0: float
    :return: The refined root.
    :rtype: float
    """
    x = start
    fx = ((x + c2) * x + c1) * x + c0
    for _ in range(_NEWTON_STEPS):
        slope = (3.0 * x + 2.0 * c2) * x + c1
        if fx == 0.0 or slope == 0.0:
            break
        x_new = x - fx / slope
        f_new = ((x_new + c2) * x_new + c1) * x_new + c0
        if abs(x_new - start) > reach or abs(f_new) >= abs(fx):
            break
        x, fx = x_new, f_new
    return x


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
