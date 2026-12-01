from __future__ import annotations

import sys
from typing import Any, Callable, NamedTuple, Optional

import numpy as np
from scipy.optimize import minimize_scalar

from config import (TOLERANCE, TRACER_COORD_TOL as _COORD_TOL,
                    TRACER_PENALTY as _PENALTY, TRACER_EDGE_DIVISIONS,
                    TRACER_EDGE_SAMPLES, TRACER_INTERIOR_DIVISIONS,
                    TRACER_MAX_TRACK_POINTS, TRACER_MINIMIZER_XATOL_REL,
                    TRACER_MINIMIZER_XATOL_FLOOR)
from model.curves.track import Track

type num = np.number[Any]

# A type annotation indicating a loss function that is strictly positive, has a minimum E = 0 on the desired line.
type ErrorField = Callable[[float, float], float]


class seed_point(NamedTuple):
    """A point of a curve found by the seed scan, where tracing starts.

    Indexes like the bare ``(P, T)`` tuple it replaces: ``seed[0]`` and
    ``seed[1]`` are the pressure and temperature.

    :ivar P: Pressure in Pa.
    :ivar T: Temperature in K.
    :ivar fixed: The coordinate the scan line holds: 0 for an isobar (P fixed,
        T swept), 1 for an isotherm (T fixed, P swept).
    :ivar on_border: True if the scan line is a window edge, so the curve is
        followed inward only; False for an interior line, where it is followed
        both ways.
    """

    P: float
    T: float
    fixed: int
    on_border: bool


class _scan_line_spec(NamedTuple):
    """One line of the seed scan.

    :ivar fixed: The coordinate the line holds: 0 for P, 1 for T.
    :ivar value: The value it is held at, in Pa or K.
    :ivar on_border: True for a window edge.
    """

    fixed: int
    value: float
    on_border: bool


class CurveTracer:
    """Traces zero-contours of a scalar error field over a (P, T) region.

    Given an error function error(P, T) that returns 0 on a curve and is positive
    elsewhere, traces the curve branches the seed scan finds. The scan samples
    the four window edges and ``interior_divisions - 1`` interior isobars and
    isotherms, which cut the window into ``interior_divisions**2`` cells: any
    connected curve whose P-extent or T-extent exceeds one cell's crosses a scan
    line and is traced, whether or not it reaches the window boundary. A curve
    that fits wholly inside one cell is not found.

    Uses scipy.optimize.minimize_scalar (bounded Brent) to efficiently locate
    zero-crossings in 1-D segments, avoiding hand-coded root-finding.

    :ivar error: Error field callable error(P, T) (non-negative, 0 on curve).
    :ivar P_min, T_min, P_max, T_max: Window bounds in Pa and K.
    :ivar pixel_width, pixel_height: Marching step size in P and T.
    :ivar tol: Error threshold for "on the curve" detection.
    :ivar edge_divisions: Sub-intervals per edge for seed scanning.
    :ivar interior_divisions: Parts each axis is cut into by the interior scan
        lines; 1 scans the edges alone.
    :ivar max_track_points: Safety cap on track length.
    """

    def __init__(
        self,
        error: ErrorField,
        window: tuple[num, num, num, num],
        resolution: tuple[num, num],
        *,
        tol: num = TOLERANCE,
        edge_divisions: int = TRACER_EDGE_DIVISIONS,
        interior_divisions: int = TRACER_INTERIOR_DIVISIONS,
        max_track_points: int = TRACER_MAX_TRACK_POINTS,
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
        :param interior_divisions: Parts each axis is cut into by interior scan
            lines (default: :data:`config.TRACER_INTERIOR_DIVISIONS`); 1 scans
            the window edges alone.
        :type interior_divisions: int
        :param max_track_points: Maximum points per track (default: 1200).
        :type max_track_points: int
        :raises ValueError: If ``interior_divisions`` is less than 1.
        """
        if interior_divisions < 1:
            raise ValueError(f"interior_divisions must be at least 1, got "
                             f"{interior_divisions}.")
        self.error = error
        self.P_min, self.T_min, self.P_max, self.T_max = window
        self.pixel_width, self.pixel_height = resolution
        self.tol = tol
        self.edge_divisions = edge_divisions
        self.interior_divisions = interior_divisions
        self.max_track_points = max_track_points

    def trace(self) -> list[Track]:
        """Trace every curve branch the seed scan finds.

        Scans the window edges and interior lines for zero-crossings (see
        :meth:`seeds`), marches along the curve from each crossing -- inward
        from an edge, both ways from an interior line -- and deduplicates
        branches (a curve reached from several seeds is traced once). Ignores
        2-point stubs (seed with adjacent edge crossing at corner).

        :return: List of traced curve branches.
        :rtype: list[Track]
        """
        tracks: list[Track] = []
        for seed in self.seeds():
            if self._already_traced(seed, tracks):
                continue
            track = self._follow(seed)
            if len(track) > 2:
                tracks.append(track)
        return tracks

    def seeds(self) -> list[seed_point]:
        """Find zero-crossings on every scan line: the edges, then the interior.

        The edge seeds come first and in the order :meth:`_scan_edges` gives
        them, so a curve that crosses the window boundary is traced from its
        edge crossing exactly as by an edge-only scan, and the interior seeds
        lying on it are then skipped as already traced.

        :return: Seed points, edges first.
        :rtype: list[seed_point]
        """
        return self._scan(self._scan_lines())

    def _scan_edges(self) -> list[seed_point]:
        """Find zero-crossings on all four window edges.

        Scans west/east (P=const, sweep T) and south/north (T=const, sweep P)
        edges for points where error < tol.

        :return: Seed points on the boundary.
        :rtype: list[seed_point]
        """
        return self._scan([line for line in self._scan_lines() if line.on_border])

    def _scan_lines(self) -> list[_scan_line_spec]:
        """List the seed scan's lines: four edges, then the interior lines.

        The edges are west, east, south and north, as :meth:`edge_grid` lists
        them. The interior lines follow: the isobars at ``P_min + k ΔP / n``,
        then the isotherms at ``T_min + k ΔT / n``, for ``k = 1 .. n - 1`` with
        ``n = interior_divisions``.

        :return: The lines, in scan order.
        :rtype: list[_scan_line_spec]
        """
        lines = [_scan_line_spec(0, self.P_min, True),
                 _scan_line_spec(0, self.P_max, True),
                 _scan_line_spec(1, self.T_min, True),
                 _scan_line_spec(1, self.T_max, True)]
        n = self.interior_divisions
        lines += [_scan_line_spec(0, float(self.P_min + k * (self.P_max - self.P_min) / n),
                                  False) for k in range(1, n)]
        lines += [_scan_line_spec(1, float(self.T_min + k * (self.T_max - self.T_min) / n),
                                  False) for k in range(1, n)]
        return lines

    def _scan(self, lines: list[_scan_line_spec]) -> list[seed_point]:
        """Find the zero-crossings on the given scan lines, line by line.

        :param lines: Lines to scan.
        :type lines: list[_scan_line_spec]
        :return: Seed points, in line order and, along each line, in the order
                 of their grid samples.
        :rtype: list[seed_point]
        """
        seeds: list[seed_point] = []
        for line in lines:
            if line.fixed == 0:
                P = line.value
                for T in self._scan_line(lambda T, P=P: self.error(P, T),
                                         self.T_min, self.T_max):
                    seeds.append(seed_point(P, T, 0, line.on_border))
            else:
                T = line.value
                for P in self._scan_line(lambda P, T=T: self.error(P, T),
                                         self.P_min, self.P_max):
                    seeds.append(seed_point(P, T, 1, line.on_border))
        return seeds

    def scan_grid(self) -> list[list[tuple[float, float]]]:
        """List the (P, T) points the seed scan samples, line by line.

        The same points :meth:`seeds` evaluates the error field at before
        refining, in the same order and bit for bit, so work done at them ahead
        of the scan (the parallel map trace's pairwise tangent solves) is found
        again by an exact-key lookup.

        :return: One list per line of :meth:`_scan_lines`: the west, east,
                 south and north edges, then the interior isobars and isotherms.
        :rtype: list[list[tuple[float, float]]]
        """
        grid: list[list[tuple[float, float]]] = []
        for line in self._scan_lines():
            if line.fixed == 0:
                grid.append([(line.value, float(T))
                             for T in self._edge_samples(self.T_min, self.T_max)])
            else:
                grid.append([(float(P), line.value)
                             for P in self._edge_samples(self.P_min, self.P_max)])
        return grid

    def edge_grid(self) -> list[list[tuple[float, float]]]:
        """List the (P, T) points the edge scan samples, edge by edge.

        The first four lines of :meth:`scan_grid`.

        :return: Four lists, for the west, east, south and north edges.
        :rtype: list[list[tuple[float, float]]]
        """
        return self.scan_grid()[:4]

    def _edge_samples(self, lo: num, hi: num) -> np.ndarray:
        """Return the scan grid on one edge segment.

        :param lo: Lower bound of segment.
        :type lo: num
        :param hi: Upper bound of segment.
        :type hi: num
        :return: ``edge_divisions * TRACER_EDGE_SAMPLES + 1`` equally spaced
                 coordinates from ``lo`` to ``hi`` inclusive.
        :rtype: np.ndarray
        """
        return np.linspace(lo, hi, self.edge_divisions * TRACER_EDGE_SAMPLES + 1)

    def _scan_line(self, f: Callable[[float], float], lo: num, hi: num) -> list[float]:
        """Find coordinates on a 1-D segment where error < tol.

        Samples f on a uniform grid of ``edge_divisions * TRACER_EDGE_SAMPLES``
        intervals, then minimizes f over the two grid intervals around each
        candidate sample, keeping minimizers below ``tol`` and dropping any
        within one grid step of a hit already kept.

        A curve crossing the segment is a V-shaped zero of f, so the sample
        nearest it is a local minimum of the samples unless another crossing
        lies within one grid step. More than that: the neighbour on the far
        side of that sample from the zero lies on the same arm of the V, at
        least twice as high, and the same holds for a quadratic zero, where
        the curve touches the edge. A local minimum ``v`` is therefore a
        candidate only if ``2 v`` does not exceed its higher neighbour, or if it
        is already below ``tol``. That passes over a plateau, where f does not
        vary along the edge and rounding alone makes local minima, without
        passing over any zero. Non-finite samples count as larger than any
        finite one, so a zero at the edge of the region where f is defined
        still leaves a candidate. Fixed sample points, rather than a
        minimizer's data-dependent probes, also let fields that share work
        between them (:class:`model.solvers.univariant.tangent_cache`) reuse
        it.

        :param f: 1-D error function.
        :type f: Callable[[float], float]
        :param lo: Lower bound of segment.
        :type lo: num
        :param hi: Upper bound of segment.
        :type hi: num
        :return: Coordinates where f < tol, in order of their grid samples.
        :rtype: list[float]
        """
        xs = self._edge_samples(lo, hi)
        n = len(xs) - 1
        values = np.array([f(float(x)) for x in xs], dtype=float)
        values[~np.isfinite(values)] = np.inf
        # Pad with +inf so the two ends are compared like interior samples.
        padded = np.concatenate(([np.inf], values, [np.inf]))
        step = (hi - lo) / n
        hits: list[float] = []
        for i in range(n + 1):
            v, left, right = padded[i + 1], padded[i], padded[i + 2]
            if not np.isfinite(v) or v > left or v > right:
                continue
            if v >= self.tol and 2.0 * v > max(left, right):
                continue
            x = self._minimum_below_tol(
                f, xs[max(i - 1, 0)], xs[min(i + 1, n)])
            if x is not None and not _close(x, hits, step):
                hits.append(x)
        return hits

    # ------------------------------------------------------------------ #
    # Marching: follow a curve from a seed
    # ------------------------------------------------------------------ #
    def _follow(self, seed: seed_point | tuple[float, float]) -> Track:
        """March along curve from seed until leaving window.

        From an edge seed the curve is marched inward. From an interior seed it
        is marched one way until it leaves the window, ends, or closes back on
        the seed; unless it closed, it is then marched the other way from the
        seed, and the two legs are joined into one track running from the end
        of the second leg, through the seed, to the end of the first.

        :param seed: Starting point. A bare ``(P, T)`` is taken to be an edge
                     seed.
        :type seed: seed_point | tuple[float, float]
        :return: Traced track through the seed.
        :rtype: Track
        """
        start = (seed[0], seed[1])
        interior = isinstance(seed, seed_point) and not seed.on_border
        first, closed = self._march(start, None, closable=interior)
        if not interior or closed or len(first) < 2:
            return first
        # Leaving the seed across the segment the first leg left through is
        # ruled out by passing that leg's first step as the previous vertex.
        second, _ = self._march(start, tuple(first.point(1)), closable=True)
        track = second.reversed()
        track.extend(Track(first.points[1:], first.stable[1:]))
        return track

    def _march(self, start: tuple[float, float],
               prev: Optional[tuple[float, float]], *,
               closable: bool) -> tuple[Track, bool]:
        """March one leg of a curve from a point.

        Repeatedly queries _next_point to find adjacent curve vertices,
        stopping when: no next point found, a point reaches window border,
        safety cap (max_track_points) is hit, or -- if ``closable`` -- the leg
        closes back on its start (see :func:`_closes_loop`), in which case the
        start is appended again to close the track.

        :param start: Point (P, T) of the curve the leg starts from.
        :type start: tuple[float, float]
        :param prev: A vertex the leg must not step back toward, or None.
        :type prev: Optional[tuple[float, float]]
        :param closable: Whether the leg may close as a loop.
        :type closable: bool
        :return: The leg, starting at ``start``, and whether it closed.
        :rtype: tuple[Track, bool]
        """
        track = Track()
        curr: Optional[tuple[float, float]] = start
        track.add(start[0], start[1])
        farthest = 0.0

        while curr is not None:
            nxt = self._next_point(prev, curr)
            if nxt is None:
                break
            track.add(nxt[0], nxt[1])
            if len(track) >= self.max_track_points or self._on_border(nxt):
                break
            if closable:
                distance = float(np.hypot((nxt[0] - start[0]) / self.pixel_width,
                                          (nxt[1] - start[1]) / self.pixel_height))
                if _closes_loop(distance, farthest):
                    track.add(start[0], start[1])
                    return track, True
                farthest = max(farthest, distance)
            prev, curr = curr, nxt

        return track, False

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

        xatol = max((hi - lo) * TRACER_MINIMIZER_XATOL_REL,
                    TRACER_MINIMIZER_XATOL_FLOOR)
        result = minimize_scalar(
            objective, bounds=(lo, hi), method="bounded",
            options={"xatol": xatol})
        if not result.success:
            return None

        # ``result.fun`` is ``objective(result.x)``, the error field's own value
        # at the minimiser (or ``_PENALTY`` where it was non-finite), so it
        # already holds what a second ``f(result.x)`` would recompute. Reading it
        # back rather than re-evaluating saves one error-field call per
        # minimisation -- and the error field is by far the most expensive thing
        # this tracer touches. A penalised minimum comes back as ``_PENALTY``,
        # far above any ``tol``, so the threshold test rejects it exactly as the
        # old non-finite guard did.
        x = float(result.x)
        val = float(result.fun)
        if val < self.tol:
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


# _COORD_TOL (exact-coordinate comparison tolerance) and _PENALTY (objective
# penalty for non-finite error values) are defined in :mod:`config`.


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


def _closes_loop(distance: float, farthest: float) -> bool:
    """Decide whether a leg traced from an interior seed has come back to it.

    Called once per new vertex of a leg that may close -- by both
    :meth:`CurveTracer._march` and
    :meth:`~model.curves.continuation.continuation_tracer._leg` -- after the
    vertex is appended; when it returns True the leg appends its start again
    and stops, as a closed loop. Both distances are in pixels of the tracer's
    resolution, the unit its steps are measured in: a marching step moves at
    most one pixel along each axis, a continuation step at most
    :data:`config.CONTINUATION_STEP_PX` (one pixel), so a loop's vertices pass
    the seed at up to about half a step to either side.

    :param distance: Distance from the seed to the new vertex, in pixels.
    :type distance: float
    :param farthest: Greatest distance from the seed any earlier vertex of the
                     leg reached, in pixels; 0 before the first step.
    :type farthest: float
    :return: True if the new vertex closes the loop.
    :rtype: bool
    """
    return farthest > 2.0 and distance < 1.0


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
