from __future__ import annotations

import sys
from typing import Any, Callable, Optional

import numpy as np
from scipy.optimize import minimize_scalar

from config import TOLERANCE
from model.curves.track import Track

type num = np.number[Any]

# A type annotation indicating a loss function that is strictly positive, has a minimum E = 0 on the desired line.
type ErrorField = Callable[[float, float], float]


class CurveTracer:
    """Traces zero-contours of a scalar error field over a (P, T) region.

    Given an error function error(P, T) that returns 0 on a curve and is positive
    elsewhere, traces all curve branches that cross the window boundaries.
    Uses scipy.optimize.minimize_scalar (bounded Brent) to efficiently locate
    zero-crossings in 1-D segments, avoiding hand-coded root-finding.

    :ivar error: Error field callable error(P, T) (non-negative, 0 on curve).
    :ivar P_min, T_min, P_max, T_max: Window bounds in Pa and K.
    :ivar pixel_width, pixel_height: Marching step size in P and T.
    :ivar tol: Error threshold for "on the curve" detection.
    :ivar edge_divisions: Sub-intervals per edge for seed scanning.
    :ivar max_track_points: Safety cap on track length.
    """

    def __init__(
        self,
        error: ErrorField,
        window: tuple[num, num, num, num],
        resolution: tuple[num, num],
        *,
        tol: num = TOLERANCE,
        edge_divisions: int = 20,
        max_track_points: int = 1200,
    ):
        """Initialize curve tracer with error field and window.

        :param error: Callable error(P, T) returning non-negative values (0 on curve).
        :type error: ErrorField
        :param window: Search box (P_min, T_min, P_max, T_max) in Pa and K.
        :type window: tuple[num, num, num, num]
        :param resolution: Marching step (pixel_width, pixel_height) in P and T.
        :type resolution: tuple[num, num]
        :param tol: Error threshold for curve detection (default: TOLERANCE).
        :type tol: num
        :param edge_divisions: Edge sub-intervals for seed scanning (default: 20).
        :type edge_divisions: int
        :param max_track_points: Maximum points per track (default: 1200).
        :type max_track_points: int
        """
        self.error = error
        self.P_min, self.T_min, self.P_max, self.T_max = window
        self.pixel_width, self.pixel_height = resolution
        self.tol = tol
        self.edge_divisions = edge_divisions
        self.max_track_points = max_track_points

    def trace(self) -> list[Track]:
        """Trace all curve branches that cross the window boundary.

        Scans edges for zero-crossings, marches along curves from each crossing,
        and deduplicates branches (curve reachable from both ends is traced once).
        Ignores 2-point stubs (seed with adjacent edge crossing at corner).

        :return: List of traced curve branches.
        :rtype: list[Track]

        Note: Curves entirely inside the window are not found; only edges are seeded.
        """
        tracks: list[Track] = []
        for seed in self._scan_edges():
            if self._already_traced(seed, tracks):
                continue
            track = self._follow(seed)
            if len(track) > 2:
                tracks.append(track)
        return tracks

    def _scan_edges(self) -> list[tuple[float, float]]:
        """Find zero-crossings on all four window edges.

        Scans west/east (P=const, sweep T) and south/north (T=const, sweep P)
        edges for points where error < tol.

        :return: List of (P, T) seed points on boundary.
        :rtype: list[tuple[float, float]]
        """
        seeds: list[tuple[float, float]] = []

        for P in (self.P_min, self.P_max):
            for T in self._scan_line(lambda T, P=P: self.error(P, T),
                                     self.T_min, self.T_max):
                seeds.append((P, T))

        for T in (self.T_min, self.T_max):
            for P in self._scan_line(lambda P, T=T: self.error(P, T),
                                     self.P_min, self.P_max):
                seeds.append((P, T))

        return seeds

    def _scan_line(self, f: Callable[[float], float], lo: num, hi: num) -> list[float]:
        """Find coordinates on a 1-D segment where error < tol.

        Splits [lo, hi] into edge_divisions sub-intervals, minimizes f on each,
        and deduplicates near-duplicate hits (within one step).

        :param f: 1-D error function.
        :type f: Callable[[float], float]
        :param lo: Lower bound of segment.
        :type lo: num
        :param hi: Upper bound of segment.
        :type hi: num
        :return: Sorted list of coordinates where f < tol.
        :rtype: list[float]
        """
        step = (hi - lo) / self.edge_divisions
        hits: list[float] = []
        a = lo
        while a < hi - _COORD_TOL:
            b = min(a + step, hi)
            x = self._minimum_below_tol(f, a, b)
            if x is not None and not _close(x, hits, step):
                hits.append(x)
            a = b
        return hits

    # ------------------------------------------------------------------ #
    # Marching: follow a curve from a seed
    # ------------------------------------------------------------------ #
    def _follow(self, seed: tuple[float, float]) -> Track:
        """March along curve from seed until leaving window.

        Repeatedly queries _next_point to find adjacent curve vertices,
        stopping when: no next point found, a point reaches window border,
        or safety cap (max_track_points) is hit.

        :param seed: Starting (P, T) point on curve boundary.
        :type seed: tuple[float, float]
        :return: Traced track from seed to window exit.
        :rtype: Track
        """
        track = Track()
        prev: Optional[tuple[float, float]] = None
        curr: Optional[tuple[float, float]] = seed
        track.add(seed[0], seed[1])

        while curr is not None:
            nxt = self._next_point(prev, curr)
            if nxt is None:
                break
            track.add(nxt[0], nxt[1])
            if len(track) >= self.max_track_points or self._on_border(nxt):
                break
            prev, curr = curr, nxt

        return track

    def _next_point(
        self,
        prev: Optional[tuple[float, float]],
        curr: tuple[float, float],
    ) -> Optional[tuple[float, float]]:
        """Find next curve vertex adjacent to current point.

        Probes eight segments of the pixel-cell centered on curr (four sides, each
        halved), skipping the segment containing prev (to avoid reversing).
        Returns the first segment with error < tol, or None if none found.

        :param prev: Previous vertex (or None if seed).
        :type prev: Optional[tuple[float, float]]
        :param curr: Current (P, T) position.
        :type curr: tuple[float, float]
        :return: Next (P, T) on curve or None.
        :rtype: Optional[tuple[float, float]]
        """
        cx, cy = curr
        pw, ph = self.pixel_width, self.pixel_height

        left = max(self.P_min, cx - pw)
        right = min(self.P_max, cx + pw)
        bottom = max(self.T_min, cy - ph)
        top = min(self.T_max, cy + ph)

        # Eight segments around the cell boundary:
        # (orientation, fixed_coord, var_lo, var_hi)
        # orientation 'H' -> horizontal segment at fixed T, sweep P
        # orientation 'V' -> vertical   segment at fixed P, sweep T
        segments = [
            ("H", bottom, left, cx),    # case 1: bottom edge, left half
            ("H", bottom, cx, right),   # case 2: bottom edge, right half
            ("V", right, bottom, cy),   # case 3: right edge, bottom half
            ("V", right, cy, top),      # case 4: right edge, top half
            ("H", top, cx, right),      # case 5: top edge, right half
            ("H", top, left, cx),       # case 6: top edge, left half
            ("V", left, cy, top),       # case 7: left edge, top half
            ("V", left, bottom, cy),    # case 8: left edge, bottom half
        ]

        for orient, fixed, v_lo, v_hi in segments:
            if v_hi - v_lo < _COORD_TOL:
                continue  # degenerate segment clamped away at the window edge
            # Skip a probe that has collapsed onto curr's own row/column: at a
            # window border, clamping can pull a segment's fixed coordinate onto
            # curr, and searching it would just re-find curr (Java's
            # ``curr.y != P1.y`` / ``curr.x != P1.x`` guards).
            if orient == "H" and abs(fixed - cy) < _COORD_TOL:
                continue
            if orient == "V" and abs(fixed - cx) < _COORD_TOL:
                continue
            if _prev_on_segment(prev, orient, fixed, v_lo, v_hi):
                continue  # would double back toward where we came from

            if orient == "H":
                x = self._minimum_below_tol(
                    lambda P, T=fixed: self.error(P, T), v_lo, v_hi)
                candidate = None if x is None else (x, fixed)
            else:  # "V"
                y = self._minimum_below_tol(
                    lambda T, P=fixed: self.error(P, T), v_lo, v_hi)
                candidate = None if y is None else (fixed, y)

            if candidate is not None and not self._near_prev(candidate, prev):
                return candidate

        return None

    def _near_prev(
        self,
        candidate: tuple[float, float],
        prev: Optional[tuple[float, float]],
    ) -> bool:
        """Check if candidate is essentially the previous point (double-back check).

        Segment-based reversion guards snap to exact geometry, but 1-D minimizer
        returns coordinates only to its tolerance, so reversals can drift off-segment
        and slip through. This is a drift-tolerant backstop: rejects candidates
        within half a pixel-step (normalized) of prev.

        :param candidate: Proposed next point.
        :type candidate: tuple[float, float]
        :param prev: Previous point (or None if seed).
        :type prev: Optional[tuple[float, float]]
        :return: True if candidate is too close to prev.
        :rtype: bool
        """
        if prev is None:
            return False
        dP = (candidate[0] - prev[0]) / self.pixel_width
        dT = (candidate[1] - prev[1]) / self.pixel_height
        return np.hypot(dP, dT) < 0.5

    # ------------------------------------------------------------------ #
    # 1-D primitive: least error on a segment, if it reaches the curve
    # ------------------------------------------------------------------ #
    def _minimum_below_tol(
        self, f: Callable[[float], float], lo: num, hi: num
    ) -> Optional[float]:
        """Find point on [lo, hi] where error < tol using 1-D minimization.

        Minimizes f on [lo, hi] using Brent's method, penalizing non-finite values.
        Returns minimizer location if it achieves f < tol, else None.
        Tolerance is scaled to segment size to maintain marching precision.

        :param f: 1-D error function.
        :type f: Callable[[float], float]
        :param lo: Segment lower bound.
        :type lo: num
        :param hi: Segment upper bound.
        :type hi: num
        :return: Point where error < tol or None.
        :rtype: Optional[float]
        """
        if hi - lo < _COORD_TOL:
            return None

        def objective(x: float) -> float:
            val = f(x)
            return val if np.isfinite(val) else _PENALTY

        xatol = max((hi - lo) * 1.0e-6, 1.0e-9)
        result = minimize_scalar(
            objective, bounds=(lo, hi), method="bounded",
            options={"xatol": xatol})
        if not result.success:
            return None

        x = float(result.x)
        val = f(x)
        if np.isfinite(val) and val < self.tol:
            return x
        return None

    # ------------------------------------------------------------------ #
    # Small geometric helpers
    # ------------------------------------------------------------------ #
    def _on_border(self, point: tuple[float, float]) -> bool:
        """Check if point lies on window edge.

        :param point: (P, T) coordinates.
        :type point: tuple[float, float]
        :return: True if point is near window boundary.
        :rtype: bool
        """
        P, T = point
        return (
            abs(P - self.P_min) < _COORD_TOL or abs(P - self.P_max) < _COORD_TOL
            or abs(T - self.T_min) < _COORD_TOL or abs(T - self.T_max) < _COORD_TOL
        )

    def _already_traced(
        self, seed: tuple[float, float], tracks: list[Track]
    ) -> bool:
        """Check if seed already lies on a previously traced track.

        :param seed: Candidate seed (P, T).
        :type seed: tuple[float, float]
        :param tracks: List of previously traced tracks.
        :type tracks: list[Track]
        :return: True if seed is near any existing track.
        :rtype: bool
        """
        for track in tracks:
            if track.contains(seed[0], seed[1],
                              3 * self.pixel_width, 3 * self.pixel_height):
                return True
        return False


_COORD_TOL = 1.0e-12
"""Tolerance for exact coordinate comparisons (accounting for floating-point error)."""

_PENALTY = 1.0e30
"""Penalty value returned by the objective function for non-finite error values.

Large enough that a penalised point never wins a minimisation against a real
one, but small enough to survive Brent's parabolic step: that step forms
products of coordinate differences with function differences, and coordinates
here are pressures of order 1e9 Pa. A penalty near the top of the double range
overflows those products as soon as one sample is penalised and another is not,
which is the common case at the edge of a region where the error is undefined.
"""


def _close(x: float, existing: list[float], span: num) -> bool:
    """Check if x is within span of any value in existing list.

    :param x: Test value.
    :type x: float
    :param existing: List of existing values.
    :type existing: list[float]
    :param span: Tolerance distance.
    :type span: num
    :return: True if x is within span of any existing value.
    :rtype: bool
    """
    return any(abs(x - e) < span for e in existing)


def _prev_on_segment(
    prev: Optional[tuple[float, float]],
    orient: str,
    fixed: num,
    v_lo: num,
    v_hi: num,
) -> bool:
    """Check if prev lies on axis-aligned segment.

    Used to skip the segment just traversed. Orient "H" = horizontal (fixed T,
    sweep P); "V" = vertical (fixed P, sweep T).

    :param prev: Previous point or None.
    :type prev: Optional[tuple[float, float]]
    :param orient: Segment orientation ("H" or "V").
    :type orient: str
    :param fixed: Fixed coordinate value (T for "H", P for "V").
    :type fixed: num
    :param v_lo: Variable coordinate lower bound.
    :type v_lo: num
    :param v_hi: Variable coordinate upper bound.
    :type v_hi: num
    :return: True if prev lies on segment.
    :rtype: bool
    """
    if prev is None:
        return False
    px, py = prev
    if orient == "H":
        return abs(py - fixed) < _COORD_TOL and (v_lo - _COORD_TOL <= px <= v_hi + _COORD_TOL)
    return abs(px - fixed) < _COORD_TOL and (v_lo - _COORD_TOL <= py <= v_hi + _COORD_TOL)


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
