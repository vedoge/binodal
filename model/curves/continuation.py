"""Predictor-corrector continuation of curves over the (P, T) plane.

A curve of the phase diagram is the solution set of ``n`` equations in ``n + 1``
unknowns: pressure, temperature and ``m = n - 1`` composition coordinates. Where
the Jacobian ``J`` of those equations has full rank ``n``, the solutions form a
smooth curve, and the SVD ``J = U Σ Vᵀ`` gives everything needed to follow it:

* the tangent is the null vector of ``J``, the last right singular vector;
* the Moore-Penrose corrector ``y ← y - J⁺F``, with ``J⁺ = V Σ⁺ Uᵀ``, is the
  minimum-norm Newton step, orthogonal to the curve, so it pulls a predicted
  point back onto the curve without sliding along it, and converges
  quadratically;
* the smallest singular value measures how far the curve is from a singular
  point -- a critical endpoint, where the tangent stops being defined.

Nothing here knows about phases: the equations come from a
:class:`curve_equations` object, which each curve family supplies. Seeding and
de-duplication are delegated to :class:`~model.curves.curve_tracer.CurveTracer`,
which also takes over wherever the equations cannot be set up or stop
converging, so a curve the marching tracer would find is never lost.
"""

from __future__ import annotations

import sys
from typing import Any, Literal, NamedTuple, Optional, Protocol

import numpy as np
from numpy.typing import NDArray

from config import (CONTINUATION_CONTRACTION, CONTINUATION_MAX_CORRECTION,
                    CONTINUATION_MAX_NEWTON, CONTINUATION_MAX_TURN,
                    CONTINUATION_MIN_STEP_PX, CONTINUATION_RESIDUAL_TOL,
                    CONTINUATION_SINGULAR_RTOL, CONTINUATION_STEP_PX,
                    CONTINUATION_STEP_TOL, CONTINUATION_STEP_U, TOLERANCE)
from model.curves.curve_tracer import (CurveTracer, ErrorField, _closes_loop,
                                       seed_point)
from model.curves.track import Track

type num = np.number[Any]

_HANDOFF_RECENT = 3
"""Most recent track vertices a handed-off march may pass near without being
judged to have turned back: the march leaves from them, so its first cells lie
within a pixel of them by construction."""

type trace_method = Literal["continuation", "march"]
"""How a curve family is traced: ``"continuation"`` by this module's
predictor-corrector, or ``"march"`` by the marching
:class:`~model.curves.curve_tracer.CurveTracer`, kept as the reference."""


class curve_equations(Protocol):
    """The equations of one curve, in the form the continuation tracer drives.

    The unknowns are pressure, temperature and ``m`` composition coordinates
    ``u`` (a family chooses what they mean; the logit of a composition is the
    usual choice); the residual has ``m + 1`` components, so its solutions form
    a curve. An object may carry state that changes along a track -- which feet
    are pinned, say -- and is reset by :meth:`seed`.

    :ivar energy_scale: J/mol represented by one unit of an energy row of the
        residual (see :meth:`energy_rows`), used to judge convergence against
        an energy tolerance. Set by :meth:`seed`.
    """

    energy_scale: float

    def seed(self, P: num, T: num) -> Optional[NDArray[np.float64]]:
        """Set up the equations at a point of the curve.

        :param P: Pressure in Pa of a point on (or within tolerance of) the curve.
        :param T: Temperature in K.
        :return: The composition coordinates there, or None if the equations
            cannot be set up at this point.
        """
        ...

    def F(self, P: num, T: num, u: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate the dimensionless residual, zero on the curve.

        :param P: Pressure in Pa.
        :param T: Temperature in K.
        :param u: Composition coordinates.
        :return: Residual with ``len(u) + 1`` components.
        """
        ...

    def jacobian(self, P: num, T: num, u: NDArray[np.float64]
                 ) -> tuple[NDArray[np.float64], NDArray[np.float64],
                            NDArray[np.float64]]:
        """Differentiate the residual.

        :param P: Pressure in Pa.
        :param T: Temperature in K.
        :param u: Composition coordinates.
        :return: ``(dF/dP, dF/dT, dF/du)``: two vectors, per Pa and per K, and
            an ``(m + 1) x m`` matrix.
        """
        ...

    def energy_rows(self) -> NDArray[np.bool_]:
        """Mark which rows of the residual are energies over :attr:`energy_scale`.

        The other rows are constraints on the composition coordinates -- a
        pinned foot's ``u - u_pin``, say -- measured in the coordinates' own
        units, and are judged against the step tolerance instead of the energy
        one. The layout may change wherever :meth:`seed` or :meth:`update` does.

        :return: One flag per residual row, True for an energy row.
        """
        ...

    def stop_reason(self, P: num, T: num, u: NDArray[np.float64]) -> Optional[str]:
        """Report whether the curve has physically ended at a converged point.

        :param P: Pressure in Pa.
        :param T: Temperature in K.
        :param u: Composition coordinates.
        :return: Why the curve ends here, or None if it continues.
        """
        ...

    def update(self, P: num, T: num, u: NDArray[np.float64]
               ) -> Optional[NDArray[np.float64]]:
        """Adapt the equations at a converged point, e.g. pin a foot.

        :param P: Pressure in Pa.
        :param T: Temperature in K.
        :param u: Composition coordinates.
        :return: New composition coordinates if the equations changed, so the
            point must be corrected again under them; None otherwise.
        """
        ...

    def record(self, P: num, T: num, u: NDArray[np.float64]) -> Any:
        """Summarise a converged point for the family's own later use.

        :param P: Pressure in Pa.
        :param T: Temperature in K.
        :param u: Composition coordinates.
        :return: Whatever the family needs, e.g. the shared tangent line.
        """
        ...


class traced(NamedTuple):
    """A traced curve and what its equations recorded at each point.

    :ivar track: The traced curve.
    :ivar records: One entry per point of ``track``: the equations'
        :meth:`curve_equations.record` there, or None for a point the marching
        tracer supplied instead.
    """

    track: Track
    records: list[Any]


class _corrected(NamedTuple):
    """A point the corrector has converged onto the curve.

    :ivar y: Scaled coordinates of the point.
    :ivar t: Unit tangent there, in scaled coordinates, up to sign.
    :ivar iterations: Corrector iterations taken.
    """

    y: NDArray[np.float64]
    t: NDArray[np.float64]
    iterations: int


class continuation_tracer:
    """Follows curves over a (P, T) window by Moore-Penrose continuation.

    Works in scaled coordinates ``y = (p, t, u)``: pressure and temperature in
    pixels of the marching resolution, measured from the window's low corner, so
    arc length is screen distance and one step of
    :data:`config.CONTINUATION_STEP_PX` samples a curve as densely as the
    marching tracer does.

    Seeds are the crossings of the error field with the window edges and the
    interior scan lines that the marching tracer finds (see
    :meth:`~model.curves.curve_tracer.CurveTracer.seeds`), so a curve lying
    inside the window is found as long as it crosses an interior line. From
    each, the curve is followed step by step -- inward from an edge seed, both
    ways from an interior one: predict along the tangent, correct back onto the
    curve, then check whether it has left the window, ended physically, or
    closed back on its seed. A seed whose equations cannot be set up is
    handed to the marching tracer whole, and a curve along which the corrector
    fails is handed over from its last converged point; the marching tracer
    judges where either ends.

    :ivar equations: The curve's equations.
    :ivar marcher: The marching tracer used for seeds, de-duplication and
        fallback.
    :ivar stats: Counters of the work done: accepted steps, corrector
        iterations, rejected steps, whole-seed fallbacks and mid-track handoffs.
    """

    def __init__(self, error: ErrorField, equations: curve_equations,
                 window: tuple[num, num, num, num],
                 resolution: tuple[num, num], *, tol: num = TOLERANCE,
                 **tracer_kwargs: Any):
        """Set up the tracer.

        :param error: The error field of the same curve, for seeding and for the
            marching fallback.
        :type error: ErrorField
        :param equations: The curve's equations.
        :type equations: curve_equations
        :param window: Search box (P_min, T_min, P_max, T_max) in Pa and K.
        :type window: tuple[num, num, num, num]
        :param resolution: Pixel size (dP, dT) in Pa and K.
        :type resolution: tuple[num, num]
        :param tol: Error-field threshold for the seeding scan and the fallback.
        :type tol: num
        :param tracer_kwargs: Further keyword arguments for the marching
            :class:`~model.curves.curve_tracer.CurveTracer`.
        """
        self.equations = equations
        self.marcher = CurveTracer(error, window, resolution, tol=tol,
                                   **tracer_kwargs)
        self._origin = np.array([window[0], window[1]], dtype=float)
        self._pixel = np.array(resolution, dtype=float)
        self._extent = (np.array([window[2], window[3]], dtype=float)
                        - self._origin) / self._pixel
        self.stats = {"steps": 0, "newton": 0, "rejects": 0, "fallbacks": 0,
                      "handoffs": 0}

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #
    def trace(self) -> list[Track]:
        """Trace every curve the seed scan finds.

        :return: The traced curves.
        :rtype: list[Track]
        """
        return [result.track for result in self.trace_records()]

    def trace_records(self) -> list[traced]:
        """Trace every curve the seed scan finds, with records.

        Mirrors :meth:`CurveTracer.trace`: one curve per seed -- edge seeds
        first, then interior ones (see :meth:`CurveTracer.seeds`) -- not already
        on a traced curve, and curves of two points or fewer dropped.

        :return: The traced curves, each with its per-point records.
        :rtype: list[traced]
        """
        results: list[traced] = []
        for seed in self.marcher.seeds():
            if self.marcher._already_traced(seed, [r.track for r in results]):
                continue
            result = self._follow(seed)
            if result is None:
                self.stats["fallbacks"] += 1
                track = self.marcher._follow(seed)
                result = traced(track, [None] * len(track))
            if len(result.track) > 2:
                results.append(result)
        return results

    # ------------------------------------------------------------------ #
    # Following one curve
    # ------------------------------------------------------------------ #
    def _follow(self, seed: seed_point | tuple[float, float]) -> Optional[traced]:
        """Follow the curve through a seed across the window.

        An edge seed is pinned to its edge and followed inward. An interior
        seed is pinned to its scan line and followed one way until the curve
        leaves the window, ends, or closes back on the seed; unless it closed,
        it is then followed the other way from the seed, and the two legs are
        joined into one track running from the end of the second leg, through
        the seed, to the end of the first.

        :param seed: A point where the error field vanishes. A bare ``(P, T)``
                     is taken to be an edge seed.
        :type seed: seed_point | tuple[float, float]
        :return: The traced curve, or None if the equations cannot be set up
            here, leaving the seed to the marching tracer.
        :rtype: Optional[traced]
        """
        u = self.equations.seed(seed[0], seed[1])
        if u is None:
            return None
        y = np.concatenate([self._scaled(seed[0], seed[1]), u])
        interior = isinstance(seed, seed_point) and not seed.on_border

        # Pin the seed to the line it lies on, so the track passes exactly
        # through it: an edge's coordinate is judged as it always has been, so
        # an edge seed at a window corner is pinned exactly as before.
        start = self._correct(y, fixed=seed.fixed if interior
                              else self._edge_coordinate(y))
        if start is None:
            return None
        start = self._adapt(start)
        if start is None or (interior and not self._inside(start.y)):
            return None

        if not interior:
            track, records, _ = self._leg(start.y, self._inward(start.y, start.t),
                                          closable=False)
            return traced(track, records)
        track, records, closed = self._leg(start.y, start.t, closable=True)
        if closed:
            return traced(track, records)
        back, back_records, _ = self._leg(start.y, -start.t, closable=True)
        joined = back.reversed()
        joined.extend(Track(track.points[1:], track.stable[1:]))
        return traced(joined, back_records[::-1] + records[1:])

    def _leg(self, y: NDArray[np.float64], t: NDArray[np.float64], *,
             closable: bool) -> tuple[Track, list[Any], bool]:
        """Follow the curve one way from a converged point.

        Steps along the tangent until the curve leaves the window (ending on
        its border point), ends physically, or the corrector gives out (and
        the marching tracer takes over), or -- if ``closable`` -- the leg
        closes back on its start (see
        :func:`~model.curves.curve_tracer._closes_loop`), in which case the
        start is appended again to close the track.

        :param y: The starting point, scaled coordinates, on the curve.
        :type y: NDArray[np.float64]
        :param t: Unit tangent there, oriented in the direction to follow.
        :type t: NDArray[np.float64]
        :param closable: Whether the leg may close as a loop.
        :type closable: bool
        :return: The leg, starting at ``y``, its records, and whether it closed.
        :rtype: tuple[Track, list[Any], bool]
        """
        origin = y.copy()
        track, records = Track(), []
        self._add(track, records, y)
        farthest = 0.0
        h = CONTINUATION_STEP_PX
        while len(track) < self.marcher.max_track_points:
            step = self._step(y, t, h)
            if step is None:
                self.stats["rejects"] += 1
                h *= 0.5
                if h < CONTINUATION_MIN_STEP_PX:
                    self._hand_off(track, records)
                    break
                continue
            self.stats["steps"] += 1

            if not self._inside(step.y):
                border = self._border_point(y, step.y)
                if border is not None:
                    self._add(track, records, border)
                break
            P, T = self._physical(step.y)
            if self.equations.stop_reason(P, T, step.y[2:]) is not None:
                break
            adapted = self._adapt(step)
            if adapted is None:
                self._hand_off(track, records)
                break

            y, t = adapted.y, self._orient(adapted.t, t)
            self._add(track, records, y)
            if closable:
                distance = float(np.hypot(*(y[:2] - origin[:2])))
                if _closes_loop(distance, farthest):
                    self._add(track, records, origin)
                    return track, records, True
                farthest = max(farthest, distance)
            if step.iterations <= 3:
                h = min(CONTINUATION_STEP_PX, 2.0 * h)
        return track, records, False

    def _step(self, y: NDArray[np.float64], t: NDArray[np.float64],
              h: float) -> Optional[_corrected]:
        """Predict one step along the tangent and correct it onto the curve.

        The step moves neither P nor T by more than ``h`` pixels -- the marching
        tracer's cell, so a curve is sampled exactly as densely as it samples
        it -- and is shortened if it would move any composition coordinate by
        more than :data:`config.CONTINUATION_STEP_U`.

        :param y: Current point, scaled coordinates.
        :type y: NDArray[np.float64]
        :param t: Unit tangent at ``y``, oriented in the direction of travel.
        :type t: NDArray[np.float64]
        :param h: Largest move of P or T, in pixels.
        :type h: float
        :return: The corrected point, with its tangent oriented like ``t``, or
            None if the corrector failed or the tangent turned too sharply.
        :rtype: Optional[_corrected]
        """
        along_PT = float(max(abs(t[0]), abs(t[1])))
        along_u = float(np.max(np.abs(t[2:]))) if len(t) > 2 else 0.0
        length = min(h / max(along_PT, 1e-300),
                     CONTINUATION_STEP_U / max(along_u, 1e-300))
        result = self._correct(y + length * t)
        if result is None:
            return None
        t_new = self._orient(result.t, t)
        if float(t_new @ t) < np.cos(CONTINUATION_MAX_TURN):
            return None
        return _corrected(result.y, t_new, result.iterations)

    def _correct(self, y: NDArray[np.float64],
                 fixed: Optional[int] = None) -> Optional[_corrected]:
        """Converge a point onto the curve by Newton's method.

        With ``fixed`` None the step is the Moore-Penrose one, ``-J⁺F``, the
        smallest correction that satisfies the linearised equations: it is
        orthogonal to the curve, so the point is pulled straight back onto it.
        With ``fixed`` set, that coordinate is held and the remaining square
        system is solved instead, which lands the point where the curve crosses
        a given line -- a window edge.

        Converged when a step falls below :data:`config.CONTINUATION_STEP_TOL`,
        or when the steps stop contracting with the residual already below
        :data:`config.CONTINUATION_RESIDUAL_TOL`: the rounding floor of the
        chemical potentials, reached before the step tolerance near a
        composition bound.

        :param y: Starting point, scaled coordinates.
        :type y: NDArray[np.float64]
        :param fixed: Index of a coordinate to hold, or None.
        :type fixed: Optional[int]
        :return: The converged point, or None if the iteration diverged, stalled
            above tolerance, hit a non-finite value or a singular Jacobian.
        :rtype: Optional[_corrected]
        """
        previous: Optional[float] = None
        for iteration in range(1, CONTINUATION_MAX_NEWTON + 1):
            self.stats["newton"] += 1
            F, J = self._evaluate(y)
            if not (np.all(np.isfinite(F)) and np.all(np.isfinite(J))):
                return None
            U, sigma, Vt = np.linalg.svd(J)
            if sigma[-1] < CONTINUATION_SINGULAR_RTOL * sigma[0]:
                return None
            t = Vt[-1]
            if fixed is None:
                dy = -Vt[:len(F)].T @ ((U.T @ F) / sigma)
            else:
                free = [i for i in range(len(y)) if i != fixed]
                dy = np.zeros_like(y)
                try:
                    dy[free] = np.linalg.solve(J[:, free], -F)
                except np.linalg.LinAlgError:
                    return None  # the curve runs along the held coordinate

            size = float(np.max(np.abs(dy)))
            within_tol = self._within_tol(F)
            if size > CONTINUATION_MAX_CORRECTION:
                return None
            if previous is not None and size > CONTINUATION_CONTRACTION * previous:
                return _corrected(y, t, iteration) if within_tol else None
            y = y + dy
            if size < CONTINUATION_STEP_TOL:
                return _corrected(y, t, iteration)
            previous = size
        return None

    def _within_tol(self, F: NDArray[np.float64]) -> bool:
        """Check whether a residual is small enough to accept a stalled corrector.

        Energy rows, scaled back to J/mol, must lie below
        :data:`config.CONTINUATION_RESIDUAL_TOL`; coordinate-constraint rows,
        already in the units of the coordinates, below
        :data:`config.CONTINUATION_STEP_TOL`.

        :param F: The residual.
        :type F: NDArray[np.float64]
        :return: True if every row is within its tolerance.
        :rtype: bool
        """
        energy = np.asarray(self.equations.energy_rows(), dtype=bool)
        mismatch = float(np.max(np.abs(F[energy]), initial=0.0))
        constraint = float(np.max(np.abs(F[~energy]), initial=0.0))
        return (mismatch * self.equations.energy_scale < CONTINUATION_RESIDUAL_TOL
                and constraint < CONTINUATION_STEP_TOL)

    def _adapt(self, point: _corrected) -> Optional[_corrected]:
        """Let the equations adapt at a converged point, re-correcting if they do.

        :param point: A converged point.
        :type point: _corrected
        :return: The point, corrected again under the adapted equations if they
            changed, or None if that correction failed.
        :rtype: Optional[_corrected]
        """
        P, T = self._physical(point.y)
        u = self.equations.update(P, T, point.y[2:])
        if u is None:
            return point
        again = self._correct(np.concatenate([point.y[:2], u]))
        if again is None:
            return None
        return _corrected(again.y, self._orient(again.t, point.t),
                          point.iterations)

    def _hand_off(self, track: Track, records: list[Any]) -> None:
        """Continue a track with the marching tracer from its last point.

        The march is driven a cell at a time rather than through
        :meth:`CurveTracer._follow`, so that it can be stopped the moment it
        turns back onto the track already traced. The marching tracer's own
        guard against reversing only rejects a candidate within half a pixel of
        its previous vertex; continuation vertices are a whole step apart, and
        at a critical endpoint -- where the corrector gives out and hands over
        -- the march otherwise walks the entire curve back to the edge it
        started from.

        :param track: The track so far; extended in place.
        :type track: Track
        :param records: Its records; extended in place with None per point added.
        :type records: list[Any]
        """
        self.stats["handoffs"] += 1
        prev = tuple(track.point(-2)) if len(track) > 1 else None
        curr = tuple(track.point(-1))
        while len(track) < self.marcher.max_track_points:
            nxt = self.marcher._next_point(prev, curr)
            if nxt is None or self._retraces(track, nxt):
                return
            track.add(nxt[0], nxt[1])
            records.append(None)
            if self.marcher._on_border(nxt):
                return
            prev, curr = curr, nxt

    def _retraces(self, track: Track, point: tuple[float, float]) -> bool:
        """Check whether a marched point falls back onto the track behind it.

        :param track: The track so far.
        :type track: Track
        :param point: A candidate next vertex (P, T).
        :type point: tuple[float, float]
        :return: True if the point lies within one pixel of a vertex other than
                 the last few, which the march is still leaving.
        :rtype: bool
        """
        behind = track.points[:-_HANDOFF_RECENT]
        if not behind:
            return False
        vertices = (np.array(behind, dtype=float) - self._origin) / self._pixel
        gap = np.hypot(*(vertices - self._scaled(*point)).T)
        return bool(gap.min() < 1.0)

    def _border_point(self, inside: NDArray[np.float64],
                      outside: NDArray[np.float64]) -> Optional[NDArray[np.float64]]:
        """Find where the curve leaves the window, between two of its points.

        Interpolates to the first edge the chord crosses, then corrects with
        that coordinate held on the edge.

        :param inside: A point of the curve inside the window.
        :type inside: NDArray[np.float64]
        :param outside: The next point of the curve, outside it.
        :type outside: NDArray[np.float64]
        :return: The curve's point on the window edge, or None if the
            correction failed.
        :rtype: Optional[NDArray[np.float64]]
        """
        chord = outside - inside
        crossings = []
        for c in (0, 1):
            for bound in (0.0, self._extent[c]):
                if chord[c] != 0.0:
                    fraction = (bound - inside[c]) / chord[c]
                    if 0.0 < fraction <= 1.0:
                        crossings.append((fraction, c, bound))
        if not crossings:
            return None
        fraction, c, bound = min(crossings)
        guess = inside + fraction * chord
        guess[c] = bound
        result = self._correct(guess, fixed=c)
        if result is None or not self._inside(result.y):
            return None
        return result.y

    # ------------------------------------------------------------------ #
    # Coordinates
    # ------------------------------------------------------------------ #
    def _evaluate(self, y: NDArray[np.float64]
                  ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate the residual and its Jacobian in scaled coordinates.

        :param y: Scaled coordinates.
        :type y: NDArray[np.float64]
        :return: ``(F, J)``, J with one column per coordinate of ``y``.
        :rtype: tuple[NDArray[np.float64], NDArray[np.float64]]
        """
        P, T = self._physical(y)
        u = y[2:]
        F = np.asarray(self.equations.F(P, T, u), dtype=float)
        dF_dP, dF_dT, dF_du = self.equations.jacobian(P, T, u)
        J = np.column_stack([np.asarray(dF_dP, dtype=float) * self._pixel[0],
                             np.asarray(dF_dT, dtype=float) * self._pixel[1],
                             np.asarray(dF_du, dtype=float).reshape(len(F), len(u))])
        return F, J

    def _physical(self, y: NDArray[np.float64]) -> tuple[float, float]:
        """Convert scaled coordinates to (P, T) in Pa and K."""
        P, T = self._origin + y[:2] * self._pixel
        return float(P), float(T)

    def _scaled(self, P: num, T: num) -> NDArray[np.float64]:
        """Convert (P, T) in Pa and K to scaled (pixel) coordinates."""
        return (np.array([P, T], dtype=float) - self._origin) / self._pixel

    def _inside(self, y: NDArray[np.float64]) -> bool:
        """Check whether scaled coordinates lie within the window."""
        return bool(np.all(y[:2] >= 0.0) and np.all(y[:2] <= self._extent))

    def _edge_coordinate(self, y: NDArray[np.float64]) -> int:
        """Pick the coordinate (0 for P, 1 for T) a seed's window edge fixes."""
        p_gap = min(abs(y[0]), abs(y[0] - self._extent[0]))
        t_gap = min(abs(y[1]), abs(y[1] - self._extent[1]))
        return 0 if p_gap <= t_gap else 1

    def _inward(self, y: NDArray[np.float64],
                t: NDArray[np.float64]) -> NDArray[np.float64]:
        """Orient a seed's tangent into the window."""
        probe = 1e-3 * t / max(float(np.hypot(t[0], t[1])), 1e-300)
        return t if self._inside(y + probe) else -t

    @staticmethod
    def _orient(t: NDArray[np.float64], reference: NDArray[np.float64]
                ) -> NDArray[np.float64]:
        """Give a tangent the sign that continues in the direction of travel."""
        return t if float(t @ reference) >= 0.0 else -t

    def _add(self, track: Track, records: list[Any],
             y: NDArray[np.float64]) -> None:
        """Append a converged point and its record."""
        P, T = self._physical(y)
        track.add(P, T)
        records.append(self.equations.record(P, T, y[2:]))


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
