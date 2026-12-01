from __future__ import annotations

# Aliased: ``sys`` is the name this package gives a binary_system argument.
import sys as _sys
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray
from scipy.constants import R
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from config import _EPS_CLAMP
from config import CRITICAL_CONCAVITY_SCAN_POINTS as _CONCAVITY_SCAN_POINTS
from config import CRITICAL_CONCAVITY_END_POINTS_PER_DECADE as _END_POINTS_PER_DECADE
from model.curves.continuation import continuation_tracer, trace_method
from model.curves.curve_tracer import CurveTracer
from model.curves.track import Track
from model.thermo import phase, binary_system

from .envelope import supports

type num = np.number[Any]

from config import CRITICAL_ERROR_TOL as CRITICAL_TOL

# Composition tolerance of the bounded minimiser in
# :meth:`critical._stationary_minima`, as a fraction of its bracket, and so the
# resolution of its test for whether a refined candidate is stationary or pinned
# to its bracket edge (twice this). On a bracket of two uniform grid cells it is
# SciPy's default absolute tolerance for the bounded method, 1e-5; relative, so
# that it stays finer than the geometric cells against the endmembers.
_STATIONARY_RTOL = 1e-3
# CRITICAL_TOL (critical-line curvature threshold, J/mol), _CONCAVITY_SCAN_POINTS
# and _END_POINTS_PER_DECADE (the pre-scan grid of
# :meth:`critical._stationary_minima`) are defined in :mod:`config`.


def _concavity_grid() -> NDArray[np.float64]:
    """Build the composition grid that :meth:`critical._stationary_minima` scans.

    A uniform grid of :data:`config.CRITICAL_CONCAVITY_SCAN_POINTS` points over
    ``[_EPS_CLAMP, 1 - _EPS_CLAMP]``, merged with a geometric one at
    :data:`config.CRITICAL_CONCAVITY_END_POINTS_PER_DECADE` points per decade
    of ``X`` (and of ``1 - X``) from the clamp up to where its spacing reaches
    the uniform spacing. A critical line ending at a pure component's critical
    point approaches ``X = 0`` or ``1`` continuously, and its dip in ``d2G``
    there -- the near-critical liquid-vapour sheet, beside the ideal term
    ``RT / (X (1 - X))`` -- is only a fraction of the distance to the end wide:
    in vK-S Type IIIm, a factor of about 1.3 in ``1 - X`` at ``1 - X = 0.006``.
    Uniform cells miss it entirely, and so does any geometric grid coarser
    than that ratio.

    :return: Ascending compositions.
    :rtype: NDArray[np.float64]
    """
    uniform = np.linspace(_EPS_CLAMP, 1.0 - _EPS_CLAMP, _CONCAVITY_SCAN_POINTS)
    ratio = 10.0 ** (1.0 / _END_POINTS_PER_DECADE)
    join = (uniform[1] - uniform[0]) / (ratio - 1.0)
    count = int(np.ceil(np.log10(join / _EPS_CLAMP) * _END_POINTS_PER_DECADE)) + 1
    tail = np.geomspace(_EPS_CLAMP, join, count)[1:]
    return np.unique(np.concatenate((uniform, tail, 1.0 - tail)))


_CONCAVITY_GRID = _concavity_grid()


class critical:
    """Critical-point error field for a single phase over (P, T).

    A phase's Gibbs curve develops a miscibility gap wherever ``d2G`` dips
    negative somewhere on (0, 1); the critical point is where that dip's
    minimum just touches zero. This class reports the magnitude of the
    stationary ``d2G`` minimum nearest zero (:meth:`_nearest_critical`), which
    is zero exactly on a critical line and strictly positive on both sides of
    it -- inside the gap, where that minimum is negative, and outside it,
    where the dip is convex and the minimum is positive -- so it is a genuine 1-D
    zero-contour rather than a zero-valued region, which is what
    :class:`~model.curves.curve_tracer.CurveTracer` expects of an
    ``ErrorField``.

    The condition is expressed purely through ``d2G``, part of the abstract
    :class:`~model.thermo.phase.phase.phase` interface, rather than through
    ``binary_phase.excess`` directly. Nothing in this class assumes P
    dependence one way or the other, so the critical line's shape follows
    whatever the phase's excess model gives ``d2G``: flat, matching the Java
    reference's hardcoded ``Tc = w/(2R)``, under a pressure-independent
    :class:`~model.thermo.excess.linear.LinearExcess` (``dW/dP = 0``), and
    genuinely curved in (P, T) once ``dW/dP != 0`` gives ``d2G`` -- and so
    :meth:`~model.thermo.phase.binary_phase.binary_phase.d2V_dX2` -- a nonzero
    pressure dependence.

    :ivar phase: The phase whose critical point is being traced.
    """

    phase: phase

    def __init__(self, ph: phase):
        """Initialize the critical-point field for a phase.

        :param ph: Phase to trace the critical point of.
        :type ph: phase
        """
        self.phase = ph

    def _stationary_minima(self, P: num, T: num
                           ) -> tuple[list[tuple[float, float]], float]:
        """Find every stationary local minimum of ``d2G(X)`` at (P, T).

        Each minimum is a candidate critical point: the equations
        ``d2G = d3G = 0`` hold where one of them just touches zero. A phase can
        have several -- a regular solution has one, but a
        :class:`~model.thermo.phase.vdw_one_fluid_phase.vdw_one_fluid_phase`
        mixing fluids with very different critical temperatures has one per
        sheet of its Gibbs surface (a gas-liquid dip and a liquid-liquid dip),
        each of which can reach zero on its own critical line.

        Follows the same grid-then-refine pattern as
        :meth:`~model.curves.curve_tracer.CurveTracer._scan_line`: sample the
        grid of :func:`_concavity_grid`, take every sample that is a local minimum of its immediate neighbours
        (padding both ends with +inf so a monotone approach to a boundary
        still counts), and refine each with a bounded minimiser over the two
        grid intervals around it. A grid point where ``d2G`` cannot be
        evaluated is treated as +inf and skipped, matching
        :meth:`~model.thermo.phase.vdw_one_fluid_phase.vdw_one_fluid_phase._spinodal_roots`.

        Searches away from the composition endpoints by :data:`config._EPS_CLAMP`
        on each side, matching the clamp the rest of the project uses to stay
        clear of the ``X = 0, 1`` singularities in the underlying model.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: ``(minima, X_low)``: ``(X, d2G)`` of each stationary minimum,
                 in increasing X, with ``d2G`` in J/mol -- empty when there is
                 none, which happens only when the curve's lowest curvature lies
                 against a corner -- and the grid composition of lowest ``d2G``
                 away from any corner.
        :rtype: tuple[list[tuple[float, float]], float]
        """
        def d2G(X: float) -> float:
            try:
                return float(self.phase.d2G(X, P, T))
            except (ArithmeticError, ValueError):
                return np.inf

        xs = _CONCAVITY_GRID
        n = len(xs) - 1
        values = np.array([d2G(float(X)) for X in xs], dtype=float)
        values[~np.isfinite(values)] = np.inf

        # A critical point is a stationary minimum of a smooth d2G. At a
        # corner -- two canyons touching with no concave stretch between
        # them, where G is the minimum of two smooth branches (see
        # phase.canyons) -- d2G jumps, and the lower side's value at the jump
        # is a minimum of the scan without being stationary; when it passes
        # through zero it would trace a "critical line" that is nothing but
        # the corner. The two grid points either side of every corner are
        # therefore excluded, and so is any candidate beside them.
        corners = self.phase.corners(P, T)
        near_corner = np.zeros(len(xs), dtype=bool)
        for X_c in corners:
            i_c = int(np.searchsorted(xs, X_c))
            near_corner[max(i_c - 2, 0):i_c + 2] = True
        if near_corner.all():
            near_corner[:] = False
        values[near_corner] = np.inf
        padded = np.concatenate(([np.inf], values, [np.inf]))
        blocked = np.concatenate(([False], near_corner, [False]))

        # Only a stationary minimum of d2G can be a critical point, so only a
        # refined candidate strictly inside its bracket counts -- or against an
        # end of the axis, where d2G approaching the boundary monotonically is
        # still the curve's genuine minimum. A candidate pinned to an interior
        # bracket edge is not a minimum at all: d2G is still falling there,
        # typically towards a blocked corner, and its value is that of an
        # arbitrary grid point. Near the critical line the concave stretch
        # between a sheet's spinodal and a corner can be narrower than the
        # blocked cells, and the spinodal then sweeps across such a grid point
        # as (P, T) vary, passing d2G through zero there and tracing a
        # spurious "critical line" inside the two-phase region.
        minima: list[tuple[float, float]] = []
        for i in range(n + 1):
            v, left, right = padded[i + 1], padded[i], padded[i + 2]
            if not np.isfinite(v) or v > left or v > right:
                continue
            if blocked[i] or blocked[i + 2]:
                continue
            lo, hi = xs[max(i - 1, 0)], xs[min(i + 1, n)]
            xatol = _STATIONARY_RTOL * (hi - lo)
            result = minimize_scalar(d2G, bounds=(lo, hi), method="bounded",
                                     options={"xatol": xatol})
            margin = 2.0 * xatol
            pinned_lo = result.x - lo < margin and lo > xs[0]
            pinned_hi = hi - result.x < margin and hi < xs[n]
            if pinned_lo or pinned_hi:
                continue
            minima.append((float(result.x), float(result.fun)))
        return minima, float(xs[int(np.argmin(values))])

    def _nearest_critical(self, P: num, T: num) -> tuple[float, float]:
        """Find the stationary minimum of ``d2G(X)`` closest to criticality.

        That is the minimum of :meth:`_stationary_minima` whose ``d2G`` is
        closest to zero. With one minimum it is also the most concave point, as
        for a regular solution. With several it is the one on whose critical
        line (P, T) lies, if any: the most concave point instead would follow
        whichever dip is deepest, and so miss a critical line wherever another
        dip is deeper -- as it missed the gas-liquid branch from the lighter
        component's critical point to an upper critical end point in vK-S
        Types III, IV and V, where the liquid-liquid dip is thousands of J/mol
        deep at the same states. The field built on this, the minimum of
        ``|d2G|`` over the stationary minima, is zero on every critical line
        and strictly positive elsewhere.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: ``(X, d2G)``: the composition of that minimum and the signed
                 curvature there in J/mol -- negative inside its miscibility
                 gap, positive where that dip is convex, zero at a critical
                 point, where ``X`` is the critical composition. When there is
                 no stationary minimum the curve is concave only against a
                 corner, a two-phase state and never a critical one, and
                 ``-RT`` is returned with the grid's lowest composition, so
                 that the field stays far from zero there.
        :rtype: tuple[float, float]
        """
        minima, X_low = self._stationary_minima(P, T)
        if minima:
            return min(minima, key=lambda m: abs(m[1]))
        return X_low, -float(R * T)

    def _critical_curvature(self, P: num, T: num) -> float:
        """Find the curvature at the stationary minimum nearest criticality.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Signed ``d2G`` of :meth:`_nearest_critical`, in J/mol.
                 Negative inside a miscibility gap, positive where the curve is
                 convex everywhere, zero at a critical point.
        :rtype: float
        """
        return self._nearest_critical(P, T)[1]

    def error(self, P: num, T: num) -> float:
        """Compute the critical-point error at (P, T).

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Magnitude of the minimum curvature, in J/mol; zero on the
                 critical line.
        :rtype: float
        """
        return abs(self._critical_curvature(P, T))

    def __call__(self, P: num, T: num) -> float:
        """Evaluate the error field, so the instance satisfies ``ErrorField``.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: The critical-point error at (P, T) in J/mol.
        :rtype: float
        """
        return self.error(P, T)

    def __repr__(self) -> str:
        """Return string representation of the critical field.

        :return: String naming the phase.
        :rtype: str
        """
        return f"critical(phase={self.phase})"


class critical_equations:
    """The critical-point equations, for continuation of a critical line.

    A phase's critical point at (P, T) is the composition where ``G_XX``, as a
    function of X, has a minimum that just touches zero: ``G_XX = 0`` and
    ``G_XXX = 0`` -- two equations in pressure, temperature and the logit
    coordinate ``u`` of X, so a curve. Both are divided by ``RT`` at the seed.
    No minimisation over X is needed; :class:`critical` minimises only to
    define its error field.

    The Jacobian is analytic: ``d3G`` and ``d4G`` are the composition column,
    and since ``∂G/∂P = V`` and ``∂G/∂T = -S``, the pressure and temperature
    columns are the second and third composition derivatives of V and -S.

    The equations follow one local minimum of ``G_XX``: the one the field
    reports at the seed, :meth:`critical._nearest_critical`. A model whose
    ``G_XX`` has several dips has one critical line per dip, and each is seeded
    where its own dip is the one nearest zero.

    :ivar field: The error field of the same curve, whose minimiser seeds it.
    :ivar energy_scale: ``RT`` at the seed, in J/mol.
    """

    field: critical
    energy_scale: float

    def __init__(self, field: critical):
        """Bind the equations to a critical field.

        :param field: The error field of the curve to follow.
        :type field: critical
        """
        self.field = field
        self.energy_scale = 1.0

    def seed(self, P: num, T: num) -> Optional[NDArray[np.float64]]:
        """Set up the equations at a seed, from the field's minimum nearest criticality.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: The logit coordinate of the critical composition.
        :rtype: Optional[NDArray[np.float64]]
        """
        X, _ = self.field._nearest_critical(P, T)
        self.energy_scale = float(R * T)
        return np.array([float(logit(X))])

    def F(self, P: num, T: num, u: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate ``(G_XX, G_XXX)`` over ``RT``.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Logit coordinate of the composition, as a one-element array.
        :type u: NDArray[np.float64]
        :return: The two-component residual, zero on the curve.
        :rtype: NDArray[np.float64]
        """
        ph = self.field.phase
        X = float(expit(u[0]))
        return np.array([float(ph.d2G(X, P, T)),
                         float(ph.d3G(X, P, T))]) / self.energy_scale

    def jacobian(self, P: num, T: num, u: NDArray[np.float64]
                 ) -> tuple[NDArray[np.float64], NDArray[np.float64],
                            NDArray[np.float64]]:
        """Differentiate the residual analytically.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Logit coordinate of the composition.
        :type u: NDArray[np.float64]
        :return: ``(dF/dP, dF/dT, dF/du)``.
        :rtype: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        """
        ph = self.field.phase
        X = float(expit(u[0]))
        dX_du = X * float(expit(-u[0]))
        scale = self.energy_scale
        dF_dP = np.array([float(ph.d2V_dX2(X, P, T)),
                          float(ph.d3V_dX3(X, P, T))]) / scale
        dF_dT = -np.array([float(ph.d2S_dX2(X, P, T)),
                           float(ph.d3S_dX3(X, P, T))]) / scale
        dF_du = np.array([[float(ph.d3G(X, P, T)) * dX_du],
                          [float(ph.d4G(X, P, T)) * dX_du]]) / scale
        return dF_dP, dF_dT, dF_du

    def energy_rows(self) -> NDArray[np.bool_]:
        """Mark the residual rows that are energies: both ``G_XX`` and ``G_XXX``.

        :return: One True flag per residual row.
        :rtype: NDArray[np.bool_]
        """
        return np.ones(2, dtype=bool)

    def stop_reason(self, P: num, T: num, u: NDArray[np.float64]) -> Optional[str]:
        """End the curve where it stops being a critical point the field reports.

        That is where the composition leaves the field's search range
        ``[_EPS_CLAMP, 1 - _EPS_CLAMP]``, or where ``G_XXXX`` is no longer
        positive, so the zero of ``G_XX`` is not a minimum of it.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Logit coordinate of the composition.
        :type u: NDArray[np.float64]
        :return: ``"endmember"``, ``"degenerate"`` or None.
        :rtype: Optional[str]
        """
        X = float(expit(u[0]))
        if not (_EPS_CLAMP <= X <= 1.0 - _EPS_CLAMP):
            return "endmember"
        if not float(self.field.phase.d4G(X, P, T)) > 0:
            return "degenerate"
        return None

    def update(self, P: num, T: num, u: NDArray[np.float64]) -> None:
        """Leave the equations unchanged: a critical point has nothing to pin.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Logit coordinate of the composition.
        :type u: NDArray[np.float64]
        :return: None.
        :rtype: None
        """
        return None

    def record(self, P: num, T: num, u: NDArray[np.float64]) -> float:
        """Report the critical composition, for stability tagging.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Logit coordinate of the composition.
        :type u: NDArray[np.float64]
        :return: The composition X.
        :rtype: float
        """
        return float(expit(u[0]))


def _is_supported_at(sys: binary_system, ph: phase, X: num, P: num, T: num,
                     tol: num = CRITICAL_TOL) -> bool:
    """Test whether the tangent to a phase at X supports the whole system.

    :param sys: The whole binary system.
    :type sys: binary_system
    :param ph: The phase whose critical point is at X.
    :type ph: phase
    :param X: Critical composition.
    :type X: num
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :param tol: Depth in J/mol a phase may reach below the tangent.
    :type tol: num
    :return: True if no phase dips more than ``tol`` below the tangent.
    :rtype: bool
    """
    slope = float(ph.dG(X, P, T))
    intercept = float(ph.G(X, P, T)) - slope * X
    return supports(sys, slope, intercept, P, T, tol)


def _tag_stability(track: Track, sys: binary_system, field: critical,
                   tol: num = CRITICAL_TOL) -> None:
    """Mark each point of a critical track stable or metastable, in place.

    A critical point is part of the equilibrium diagram only if the phase at its
    critical composition sits on the system's lower Gibbs-energy envelope. On a
    smooth curve the only line that can support the curve at a point is the
    tangent there, so the test is whether the tangent at the critical
    composition lies on or below every phase of the system everywhere on the
    composition axis. Nothing about the critical condition itself -- the
    curvature of one phase vanishing -- depends on the other phases, so without
    this a critical line is drawn at full length straight through a region where
    another phase, or a tie line, has long since taken over.

    The phase itself does not undercut its own tangent there: at a critical
    point ``d2G`` has its minimum at zero, so the curve rises away from the
    tangent on both sides. Points traced only to within ``tol`` of that
    condition may sit a hair inside the gap, where the dip below the tangent is
    far smaller than ``tol``.

    :param track: Track to tag; mutated in place.
    :type track: Track
    :param sys: The whole binary system, against every phase of which the
                tangent is tested.
    :type sys: binary_system
    :param field: The field that produced the track, used to relocate each
                  point's critical composition.
    :type field: critical
    :param tol: Depth in J/mol a phase may reach below the tangent before the
                point counts as metastable (default: :data:`CRITICAL_TOL`).
    :type tol: num
    """
    for i, point in enumerate(track):
        X, _ = field._nearest_critical(point.P, point.T)
        track.stable[i] = _is_supported_at(sys, field.phase, X, point.P, point.T, tol)


def trace_critical_phase(
    sys: binary_system,
    ph: phase,
    window: tuple[num, num, num, num],
    resolution: tuple[num, num],
    *,
    tol: num = CRITICAL_TOL,
    method: trace_method = "continuation",
    **tracer_kwargs: Any,
) -> list[Track]:
    """Trace and tag one phase's critical line.

    One unit of :func:`trace_critical`, and of the parallel map trace, which
    calls it per phase so the two cannot drift apart.

    With ``method="continuation"`` the line is followed by
    :class:`~model.curves.continuation.continuation_tracer` on
    :class:`critical_equations`, and every point it converged is tagged at the
    composition it converged on; points the marching tracer supplied instead
    are relocated as :func:`_tag_stability` relocates them. With
    ``method="march"`` the unit runs on the marching
    :class:`~model.curves.curve_tracer.CurveTracer`, the reference
    implementation.

    :param sys: Binary system the phase belongs to, for stability tagging.
    :type sys: binary_system
    :param ph: The phase whose critical line is traced.
    :type ph: phase
    :param window: Search box (P_min, T_min, P_max, T_max) in Pa and K.
    :type window: tuple[num, num, num, num]
    :param resolution: Marching step (pixel_width, pixel_height) in Pa and K.
    :type resolution: tuple[num, num]
    :param tol: Error below which a point counts as on the curve, in J/mol.
    :type tol: num
    :param method: ``"continuation"`` (default) or ``"march"``.
    :type method: trace_method
    :param tracer_kwargs: Further keyword arguments for the marching tracer.
    :return: The phase's critical tracks, each tagged with the phase and with
             point-by-point stability.
    :rtype: list[Track]
    :raises ValueError: If ``method`` is not recognised.
    """
    if method not in ("continuation", "march"):
        raise ValueError(f"Unknown tracing method {method!r}; expected "
                         f"'continuation' or 'march'.")
    field = critical(ph)
    tracks: list[Track] = []
    if method == "march":
        for track in CurveTracer(field, window, resolution, tol=tol,
                                 **tracer_kwargs).trace():
            track.phases = (ph,)
            _tag_stability(track, sys, field)
            tracks.append(track)
        return tracks
    tracer = continuation_tracer(field, critical_equations(field), window,
                                 resolution, tol=tol, **tracer_kwargs)
    for track, compositions in tracer.trace_records():
        track.phases = (ph,)
        for i, (point, X) in enumerate(zip(track, compositions)):
            if X is None:
                X, _ = field._nearest_critical(point.P, point.T)
            track.stable[i] = _is_supported_at(sys, ph, X, point.P, point.T)
        tracks.append(track)
    return tracks


def trace_critical(
    sys: binary_system,
    window: tuple[num, num, num, num],
    resolution: tuple[num, num],
    *,
    tol: num = CRITICAL_TOL,
    method: trace_method = "continuation",
    **tracer_kwargs: Any,
) -> list[Track]:
    """Trace every phase's critical line over a (P, T) window.

    Each phase in the system is searched independently; a phase with no
    miscibility gap anywhere in the window simply contributes no track. Every
    returned track is tagged with the single phase that produced it, and each
    of its points with whether the critical point is part of the equilibrium
    diagram there. Each phase is one :func:`trace_critical_phase` unit.

    :param sys: Binary system whose phases are to be searched.
    :type sys: binary_system
    :param window: Search box (P_min, T_min, P_max, T_max) in Pa and K.
    :type window: tuple[num, num, num, num]
    :param resolution: Marching step (pixel_width, pixel_height) in Pa and K.
    :type resolution: tuple[num, num]
    :param tol: Error below which a point counts as on the curve, in J/mol
                (default: :data:`CRITICAL_TOL`).
    :type tol: num
    :param method: ``"continuation"`` (default) or ``"march"``; see
                   :func:`trace_critical_phase`.
    :type method: trace_method
    :param tracer_kwargs: Further keyword arguments forwarded to
                          :class:`~model.curves.curve_tracer.CurveTracer`.
    :return: Traced critical lines, each tagged with its phase and with
             point-by-point stability.
    :rtype: list[Track]
    :raises ValueError: If ``method`` is not recognised.
    """
    tracks: list[Track] = []
    for ph in sys:
        tracks.extend(trace_critical_phase(sys, ph, window, resolution, tol=tol,
                                           method=method, **tracer_kwargs))
    return tracks


if __name__ == "__main__":
    _sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
