from __future__ import annotations

# Aliased: ``sys`` is the name this package gives a binary_system argument.
import sys as _sys
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray
from scipy.constants import R
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit, logit

from config import _EPS_CLAMP
from model.curves.continuation import continuation_tracer, trace_method
from model.curves.curve_tracer import CurveTracer
from model.curves.track import Track
from model.thermo import phase, binary_system

from .envelope import supports

type num = np.number[Any]

from config import COINCIDENCE_ERROR_TOL as TANGENCY_TOL
# TANGENCY_TOL (two-phase tangency threshold, J/mol) is defined in :mod:`config`;
# the Java applet ran it at 1e-6.

from config import COINCIDENCE_XTOL as _COINCIDENCE_XTOL
# _COINCIDENCE_XTOL (composition tolerance polishing a coincidence onto a root of
# h') is defined in :mod:`config`.


class coincidence:
    """Tangency error field between two phases' Gibbs curves, over (P, T).

    Two phases' G(X) curves become tangent to each other -- which is exactly
    where their intersection count changes -- when ``h(X) = G1(X) - G2(X)``
    has a double root: ``h(X) = 0`` and ``h'(X) = 0`` at the same
    composition. This class measures how far a given (P, T) is from
    admitting such an X by minimising the combined magnitude of ``h`` and
    ``h'`` over composition and reporting the residual there. The result is
    non-negative and vanishes only where a genuine double root exists, which
    is exactly the contract :class:`~model.curves.curve_tracer.CurveTracer`
    expects of an ``ErrorField``.

    :ivar phases: The two phases whose coincidence is being measured.
    """

    phases: tuple[phase, phase]

    def __init__(self, ph1: phase, ph2: phase):
        """Initialize the coincidence field for a phase pair.

        :param ph1: First phase.
        :type ph1: phase
        :param ph2: Second phase.
        :type ph2: phase
        """
        self.phases = (ph1, ph2)

    def _locate(self, P: num, T: num) -> tuple[float, float]:
        """Find the composition closest to a double root of G1 - G2 at (P, T).

        Searches away from the composition endpoints by :data:`config._EPS_CLAMP`
        on each side, matching the clamp the rest of the project uses to stay
        clear of the ``X = 0, 1`` singularities in the underlying model.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: The composition of closest approach to a double root, and
                 the residual there in J/mol.
        :rtype: tuple[float, float]
        """
        ph1, ph2 = self.phases

        def residual(X: num) -> float:
            h = float(ph1.G(X, P, T) - ph2.G(X, P, T))
            dh = float(ph1.dG(X, P, T) - ph2.dG(X, P, T))
            return float(np.hypot(h, dh))

        result = minimize_scalar(
            residual, bounds=(_EPS_CLAMP, 1.0 - _EPS_CLAMP), method="bounded")
        X, best = float(result.x), float(result.fun)

        refined = self._stationary_point_near(X, P, T)
        if refined is not None and residual(refined) < best:
            X, best = refined, residual(refined)
        return X, best

    def _stationary_point_near(self, X: float, P: num, T: num) -> Optional[float]:
        """Polish a located composition onto the nearest root of ``h' = dG1 - dG2``.

        The minimiser in :meth:`_locate` stops at a composition tolerance, and
        the residual it reports is only as good as that composition. Where one
        phase is a line compound that is not good at all: its Gibbs curve is a
        spike with ``G''`` near 1e9 J/mol, so ``h'`` moves by a thousand J/mol
        for every 1e-6 of composition, and a minimiser that has found the
        tangency to six figures still reports a residual of tens to hundreds of
        J/mol. Examples 7 and 8 lost the whole B-Liquid coincidence -- the
        melting curve of compound B -- to that, with the composition located
        correctly throughout.

        On the coincidence itself ``h'`` vanishes exactly, so the root of
        ``h'`` next to the located composition is found by bracketing outward
        from it in geometrically growing steps and solving with Brent's method.
        The residual there is ``|h|`` alone, which varies smoothly across the
        coincidence curve instead of being dominated by composition round-off.

        :param X: Composition located by the minimiser.
        :type X: float
        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: The stationary point of ``h`` bracketed nearest ``X``, or None
                 if ``h'`` keeps its sign out to the ends of the search range.
        :rtype: Optional[float]
        """
        ph1, ph2 = self.phases

        def dh(Y: float) -> float:
            return float(ph1.dG(Y, P, T) - ph2.dG(Y, P, T))

        lo_end, hi_end = _EPS_CLAMP, 1.0 - _EPS_CLAMP
        d_here = dh(X)
        if not np.isfinite(d_here):
            return None
        if d_here == 0.0:
            return X
        step = max(1.0e-12, 1.0e-9 * X * (1.0 - X))
        while step < 1.0:
            for Y in (max(lo_end, X - step), min(hi_end, X + step)):
                d_there = dh(Y)
                if np.isfinite(d_there) and d_there * d_here <= 0.0:
                    a, b = min(X, Y), max(X, Y)
                    return float(brentq(dh, a, b, xtol=_COINCIDENCE_XTOL,
                                        rtol=4.0 * np.finfo(float).eps))
            step *= 4.0
        return None

    def error(self, P: num, T: num) -> float:
        """Compute the coincidence error at (P, T).

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Residual at the closest approach to a double root, in J/mol;
                 zero on the coincidence curve.
        :rtype: float
        """
        return self._locate(P, T)[1]

    def __call__(self, P: num, T: num) -> float:
        """Evaluate the error field, so the instance satisfies ``ErrorField``.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: The coincidence error at (P, T) in J/mol.
        :rtype: float
        """
        return self.error(P, T)

    def __repr__(self) -> str:
        """Return string representation of the coincidence field.

        :return: String naming the two phases.
        :rtype: str
        """
        return f"coincidence(phases={self.phases})"

    def track_tag(self) -> tuple:
        """Tag for tracks this field produces.

        :return: The phase pair, as a 2-tuple.
        :rtype: tuple
        """
        return self.phases


class degenerate_coincidence:
    """Endmember error field between two phases' Gibbs energies, over (P, T).

    At a fixed endmember composition (``X = 0`` or ``X = 1``) two phases
    become coincident when their Gibbs energies agree there:
    ``G1(X, P, T) = G2(X, P, T)``. This is the "degenerate" coincidence the
    Java reference draws alongside the interior ("binary") one handled by
    :class:`coincidence` -- see ``model/examples.py``'s own description of
    Example 3: "two degenerate coincidences plus the binary coincidence."

    Unlike :class:`coincidence`, no composition search is needed: X is fixed
    by construction, so the error is simply the magnitude of the difference
    there. ``phase.G`` accepts ``X = 0.0``/``1.0`` by contract (the abstract
    interface documents ``X`` in the closed interval ``[0, 1]``), so this
    needs no clamping and works for any conforming phase, not just the
    regular-solution model this project implements today.

    :ivar phases: The two phases whose endpoint coincidence is measured.
    :ivar X: The fixed endmember composition, 0.0 or 1.0.
    """

    phases: tuple[phase, phase]
    X: float

    def __init__(self, ph1: phase, ph2: phase, X: float):
        """Initialize the degenerate coincidence field for a phase pair.

        :param ph1: First phase.
        :type ph1: phase
        :param ph2: Second phase.
        :type ph2: phase
        :param X: Endmember composition to compare at; must be 0.0 or 1.0.
        :type X: float
        :raises ValueError: If X is not 0.0 or 1.0.
        """
        if X not in (0.0, 1.0):
            raise ValueError(
                f"degenerate_coincidence compares an endmember composition; "
                f"X must be 0.0 or 1.0, got {X}.")
        self.phases = (ph1, ph2)
        self.X = X

    def _locate(self, P: num, T: num) -> tuple[float, float]:
        """Report the fixed composition and the error there.

        Mirrors :meth:`coincidence._locate`'s ``(X, residual)`` signature so
        that :func:`_tag_stability` works unchanged on either field type.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: The fixed endmember composition, and the error there in
                 J/mol.
        :rtype: tuple[float, float]
        """
        return self.X, self.error(P, T)

    def error(self, P: num, T: num) -> float:
        """Compute the degenerate-coincidence error at (P, T).

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: Magnitude of the Gibbs-energy difference at the fixed
                 endmember composition, in J/mol; zero on the coincidence
                 curve, and +inf where either phase cannot be evaluated --
                 a sheet of :meth:`~model.thermo.phase.phase.phase.branches`
                 that does not exist at this state, which is therefore not
                 on the curve.
        :rtype: float
        """
        ph1, ph2 = self.phases
        try:
            return abs(float(ph1.G(self.X, P, T) - ph2.G(self.X, P, T)))
        except ValueError:
            return np.inf

    def __call__(self, P: num, T: num) -> float:
        """Evaluate the error field, so the instance satisfies ``ErrorField``.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: The degenerate-coincidence error at (P, T) in J/mol.
        :rtype: float
        """
        return self.error(P, T)

    def __repr__(self) -> str:
        """Return string representation of the degenerate coincidence field.

        :return: String naming the two phases and the fixed composition.
        :rtype: str
        """
        return f"degenerate_coincidence(phases={self.phases}, X={self.X})"

    def track_tag(self) -> tuple:
        """Tag for tracks this field produces.

        :return: The phase pair with the fixed composition appended, as a
                 3-tuple -- distinguishable from :meth:`coincidence.track_tag`'s
                 2-tuple.
        :rtype: tuple
        """
        return self.phases + (self.X,)


class coincidence_equations:
    """The double-root equations, for continuation of an interior coincidence.

    Two Gibbs curves are tangent to each other at X when ``h = G1 - G2`` and
    ``h' = G1' - G2'`` both vanish there: two equations in pressure,
    temperature and the logit coordinate ``u`` of X -- a curve. Both are
    divided by ``RT`` at the seed.

    The Jacobian is analytic, from quantities every phase provides: ``∂h/∂u``
    and ``∂h'/∂u`` from ``dG`` and ``d2G``; ``∂G/∂P = V`` and ``∂G/∂T = -S``
    with their composition derivatives for the rest.

    :ivar field: The error field of the same curve, whose minimiser seeds it.
    :ivar energy_scale: ``RT`` at the seed, in J/mol.
    """

    field: coincidence
    energy_scale: float

    def __init__(self, field: coincidence):
        """Bind the equations to a coincidence field.

        :param field: The error field of the curve to follow.
        :type field: coincidence
        """
        self.field = field
        self.energy_scale = 1.0

    def seed(self, P: num, T: num) -> Optional[NDArray[np.float64]]:
        """Set up the equations at a seed, from the field's own located composition.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: The logit coordinate of the coincidence composition.
        :rtype: Optional[NDArray[np.float64]]
        """
        X, _ = self.field._locate(P, T)
        self.energy_scale = float(R * T)
        return np.array([float(logit(X))])

    def F(self, P: num, T: num, u: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate ``(h, h')`` over ``RT``.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Logit coordinate of the composition, as a one-element array.
        :type u: NDArray[np.float64]
        :return: The two-component residual, zero on the curve.
        :rtype: NDArray[np.float64]
        """
        ph1, ph2 = self.field.phases
        X = float(expit(u[0]))
        return np.array([float(ph1.G(X, P, T) - ph2.G(X, P, T)),
                         float(ph1.dG(X, P, T) - ph2.dG(X, P, T))]) / self.energy_scale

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
        ph1, ph2 = self.field.phases
        X = float(expit(u[0]))
        dX_du = X * float(expit(-u[0]))
        scale = self.energy_scale
        dF_dP = np.array([float(ph1.V(X, P, T) - ph2.V(X, P, T)),
                          float(ph1.dV_dX(X, P, T) - ph2.dV_dX(X, P, T))]) / scale
        dF_dT = -np.array([float(ph1.S(X, P, T) - ph2.S(X, P, T)),
                           float(ph1.dS_dX(X, P, T) - ph2.dS_dX(X, P, T))]) / scale
        dF_du = np.array([[float(ph1.dG(X, P, T) - ph2.dG(X, P, T)) * dX_du],
                          [float(ph1.d2G(X, P, T) - ph2.d2G(X, P, T)) * dX_du]]) / scale
        return dF_dP, dF_dT, dF_du

    def energy_rows(self) -> NDArray[np.bool_]:
        """Mark the residual rows that are energies: both ``h`` and ``h'``.

        :return: One True flag per residual row.
        :rtype: NDArray[np.bool_]
        """
        return np.ones(2, dtype=bool)

    def stop_reason(self, P: num, T: num, u: NDArray[np.float64]) -> Optional[str]:
        """End the curve where its composition leaves the field's search range.

        :meth:`coincidence._locate` searches ``[_EPS_CLAMP, 1 - _EPS_CLAMP]``, so
        a double root beyond that range is not one the error field reports; the
        curve meets an endmember coincidence there instead.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Logit coordinate of the composition.
        :type u: NDArray[np.float64]
        :return: ``"endmember"`` or None.
        :rtype: Optional[str]
        """
        X = float(expit(u[0]))
        if not (_EPS_CLAMP <= X <= 1.0 - _EPS_CLAMP):
            return "endmember"
        return None

    def update(self, P: num, T: num, u: NDArray[np.float64]) -> None:
        """Leave the equations unchanged: a coincidence has nothing to pin.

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
        """Report the coincidence composition, for stability tagging.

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


class degenerate_equations:
    """The endmember equation, for continuation of a degenerate coincidence.

    At the fixed endmember composition ``X0`` two phases coincide where
    ``G1(X0) - G2(X0) = 0``: one equation in pressure and temperature, and no
    composition unknowns. Its Jacobian is ``(V1 - V2, -(S1 - S2))`` at ``X0``.

    :ivar field: The error field of the same curve.
    :ivar energy_scale: ``RT`` at the seed, in J/mol.
    """

    field: degenerate_coincidence
    energy_scale: float

    def __init__(self, field: degenerate_coincidence):
        """Bind the equation to a degenerate coincidence field.

        :param field: The error field of the curve to follow.
        :type field: degenerate_coincidence
        """
        self.field = field
        self.energy_scale = 1.0

    def seed(self, P: num, T: num) -> NDArray[np.float64]:
        """Set up the equation at a seed; there are no composition unknowns.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :return: An empty coordinate array.
        :rtype: NDArray[np.float64]
        """
        self.energy_scale = float(R * T)
        return np.empty(0)

    def F(self, P: num, T: num, u: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate ``G1(X0) - G2(X0)`` over ``RT``.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Empty coordinate array.
        :type u: NDArray[np.float64]
        :return: The one-component residual; NaN where either phase cannot be
            evaluated (see :meth:`degenerate_coincidence.error`), which the
            tracer takes as a failed step.
        :rtype: NDArray[np.float64]
        """
        ph1, ph2 = self.field.phases
        X = self.field.X
        try:
            h = float(ph1.G(X, P, T) - ph2.G(X, P, T))
        except ValueError:
            h = np.nan
        return np.array([h]) / self.energy_scale

    def jacobian(self, P: num, T: num, u: NDArray[np.float64]
                 ) -> tuple[NDArray[np.float64], NDArray[np.float64],
                            NDArray[np.float64]]:
        """Differentiate the residual analytically.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Empty coordinate array.
        :type u: NDArray[np.float64]
        :return: ``(dF/dP, dF/dT, dF/du)``, the last with no columns; NaN
            where either phase cannot be evaluated, as for :meth:`F`.
        :rtype: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        """
        ph1, ph2 = self.field.phases
        X = self.field.X
        scale = self.energy_scale
        try:
            dV = float(ph1.V(X, P, T) - ph2.V(X, P, T))
            dS = float(ph1.S(X, P, T) - ph2.S(X, P, T))
        except ValueError:
            dV = dS = np.nan
        return (np.array([dV]) / scale, -np.array([dS]) / scale, np.zeros((1, 0)))

    def energy_rows(self) -> NDArray[np.bool_]:
        """Mark the residual rows that are energies: the single row ``G1(X0) - G2(X0)``.

        :return: One True flag per residual row.
        :rtype: NDArray[np.bool_]
        """
        return np.ones(1, dtype=bool)

    def stop_reason(self, P: num, T: num, u: NDArray[np.float64]) -> None:
        """Never end the curve early: it runs until it leaves the window.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Empty coordinate array.
        :type u: NDArray[np.float64]
        :return: None.
        :rtype: None
        """
        return None

    def update(self, P: num, T: num, u: NDArray[np.float64]) -> None:
        """Leave the equation unchanged.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Empty coordinate array.
        :type u: NDArray[np.float64]
        :return: None.
        :rtype: None
        """
        return None

    def record(self, P: num, T: num, u: NDArray[np.float64]) -> float:
        """Report the fixed endmember composition, for stability tagging.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param u: Empty coordinate array.
        :type u: NDArray[np.float64]
        :return: The composition X0.
        :rtype: float
        """
        return self.field.X


def _is_degenerate(field: Any, window: tuple[num, num, num, num], tol: num) -> bool:
    """Check whether an error field is near-zero across the whole window.

    Two phases sharing the same endmember exactly (e.g. differing only in
    ``mixing_parameter``, which does not enter ``G`` at ``X = 0`` or
    ``X = 1``) make a :class:`degenerate_coincidence` field identically zero
    everywhere rather than zero on a curve -- an input
    :class:`~model.curves.curve_tracer.CurveTracer` is not designed for (it
    is documented to expect "0 on a curve and positive elsewhere"), and
    empirically returns a handful of meaningless tracks rather than
    detecting the problem.

    A genuine coincidence curve is zero only on a 1-D subset of the window,
    so 5 well-separated sample points (4 corners and the center) reading
    near-zero simultaneously is not something a proper curve does by
    chance. This only inspects ``field(P, T)``, so it works for any
    ``ErrorField``, not just the two ``coincidence`` variants above.

    :param field: Error field to sample.
    :type field: ErrorField
    :param window: Search box (P_min, T_min, P_max, T_max) in Pa and K.
    :type window: tuple[num, num, num, num]
    :param tol: Error below which a sample counts as zero, in J/mol.
    :type tol: num
    :return: True if every sample point reads at or below ``tol``.
    :rtype: bool
    """
    P_min, T_min, P_max, T_max = window
    samples = [(P_min, T_min), (P_max, T_max), (P_min, T_max), (P_max, T_min),
               (0.5 * (P_min + P_max), 0.5 * (T_min + T_max))]
    return all(field(P, T) <= tol for P, T in samples)


def trace_coincidences(
    sys: binary_system,
    window: tuple[num, num, num, num],
    resolution: tuple[num, num],
    *,
    tol: num = TANGENCY_TOL,
    method: trace_method = "continuation",
    **tracer_kwargs: Any,
) -> list[Track]:
    """Trace every coincidence curve of a system over a (P, T) window.

    Every distinct pair of phases in the system is searched for all three
    coincidence curve families the Java reference draws: the interior
    ("binary") tangency (:class:`coincidence`) and the two endmember
    ("degenerate") coincidences at X = 0 and X = 1
    (:class:`degenerate_coincidence`). Each returned track is tagged with
    its producing field's :meth:`~coincidence.track_tag` -- a 2-tuple
    ``(ph1, ph2)`` for the interior curve, a 3-tuple ``(ph1, ph2, X)`` for a
    degenerate one -- and with a per-point stability flag (see
    :func:`_tag_stability`): a coincidence point is only realised in the
    equilibrium diagram where one of the two phases being compared genuinely
    sits on the system's lower Gibbs-energy envelope there.

    A field that is degenerate over the whole window (see
    :func:`_is_degenerate`) -- most commonly two phases sharing the relevant
    endmember exactly -- contributes no tracks rather than being handed to
    :class:`~model.curves.curve_tracer.CurveTracer`, which is not designed
    for an error field that is not zero on a proper curve.

    After the pairs, every phase made of more than one sheet (see
    :meth:`~model.thermo.phase.phase.phase.branches`) contributes the
    crossings of its own sheets at the endmembers, from
    :func:`trace_branch_coincidences`: a one-fluid phase's pure-component
    vapour-pressure curves, which no pair of distinct phases can produce.

    :param sys: Binary system whose phases are to be searched.
    :type sys: binary_system
    :param window: Search box (P_min, T_min, P_max, T_max) in Pa and K.
    :type window: tuple[num, num, num, num]
    :param resolution: Marching step (pixel_width, pixel_height) in Pa and K.
    :type resolution: tuple[num, num]
    :param tol: Error below which a point counts as on the curve, in J/mol
                (default: :data:`TANGENCY_TOL`).
    :type tol: num
    :param method: ``"continuation"`` (default) to follow each curve by
                   predictor-corrector continuation, or ``"march"`` for the
                   marching reference tracer; see
                   :func:`trace_coincidence_pair`.
    :type method: trace_method
    :param tracer_kwargs: Further keyword arguments forwarded to
                          :class:`~model.curves.curve_tracer.CurveTracer`.
    :return: Traced coincidence curves, each tagged with its producing
             field and point-by-point stability.
    :rtype: list[Track]
    :raises ValueError: If ``method`` is not recognised.
    """
    tracks: list[Track] = []
    n = len(sys)
    for i in range(n):
        for j in range(i + 1, n):
            tracks += trace_coincidence_pair(sys, sys[i], sys[j], window,
                                             resolution, tol=tol, method=method,
                                             **tracer_kwargs)
    for ph in sys:
        if len(ph.branches()) > 1:
            tracks += trace_branch_coincidences(sys, ph, window, resolution,
                                                tol=tol, method=method,
                                                **tracer_kwargs)
    return tracks


def trace_coincidence_pair(
    sys: binary_system,
    ph1: phase,
    ph2: phase,
    window: tuple[num, num, num, num],
    resolution: tuple[num, num],
    *,
    tol: num = TANGENCY_TOL,
    method: trace_method = "continuation",
    **tracer_kwargs: Any,
) -> list[Track]:
    """Trace and tag the three coincidence curves of one phase pair.

    One unit of :func:`trace_coincidences`, and of the parallel map trace, which
    calls it per pair so the two cannot drift apart: the interior tangency and
    the two endmember coincidences, each skipped when degenerate over the
    window.

    With ``method="continuation"`` each curve is followed by
    :class:`~model.curves.continuation.continuation_tracer` on
    :class:`coincidence_equations` or :class:`degenerate_equations`, and every
    point it converged is tagged at the composition it converged on; points the
    marching tracer supplied instead are relocated as :func:`_tag_stability`
    relocates them. With ``method="march"`` the whole unit runs on the marching
    :class:`~model.curves.curve_tracer.CurveTracer`, the reference
    implementation.

    :param sys: Binary system the pair belongs to, for stability tagging.
    :type sys: binary_system
    :param ph1: First phase.
    :type ph1: phase
    :param ph2: Second phase.
    :type ph2: phase
    :param window: Search box (P_min, T_min, P_max, T_max) in Pa and K.
    :type window: tuple[num, num, num, num]
    :param resolution: Marching step (pixel_width, pixel_height) in Pa and K.
    :type resolution: tuple[num, num]
    :param tol: Error below which a point counts as on the curve, in J/mol.
    :type tol: num
    :param method: ``"continuation"`` (default) or ``"march"``.
    :type method: trace_method
    :param tracer_kwargs: Further keyword arguments for the marching tracer.
    :return: The pair's tracks, each tagged with its producing field and
             per-point stability.
    :rtype: list[Track]
    :raises ValueError: If ``method`` is not recognised.
    """
    fields = (coincidence(ph1, ph2),
              degenerate_coincidence(ph1, ph2, 0.0),
              degenerate_coincidence(ph1, ph2, 1.0))
    return _trace_fields(sys, fields, window, resolution, tol=tol, method=method,
                         **tracer_kwargs)


def trace_branch_coincidences(
    sys: binary_system,
    ph: phase,
    window: tuple[num, num, num, num],
    resolution: tuple[num, num],
    *,
    tol: num = TANGENCY_TOL,
    method: trace_method = "continuation",
    **tracer_kwargs: Any,
) -> list[Track]:
    """Trace where the sheets of one phase cross at its pure endmembers.

    A phase whose Gibbs curve is the lower envelope of several sheets (see
    :meth:`~model.thermo.phase.phase.phase.branches`) has, at each endmember,
    a first-order transition wherever two sheets have equal Gibbs energy: for
    a one-fluid phase, the pure component's vapour-pressure curve, which ends
    at its critical point where the liquid and vapour sheets merge. Each is
    the :class:`degenerate_coincidence` of two sheets, traced and tagged
    exactly as :func:`trace_coincidence_pair` traces one of a pair of phases.
    A sheet that does not exist at a state reads as off the curve there.

    Only the endmember crossings are traced. The interior coincidence of two
    sheets -- an azeotrope, where they touch with a common slope -- is not.

    :param sys: Binary system the phase belongs to, for stability tagging.
    :type sys: binary_system
    :param ph: The phase whose sheets are compared.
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
    :return: The tracks, each tagged ``(sheet_a, sheet_b, X)`` and with
             per-point stability; empty for a phase with a single sheet.
    :rtype: list[Track]
    :raises ValueError: If ``method`` is not recognised.
    """
    sheets = ph.branches()
    fields = tuple(degenerate_coincidence(sheets[i], sheets[j], X)
                   for i in range(len(sheets)) for j in range(i + 1, len(sheets))
                   for X in (0.0, 1.0))
    return _trace_fields(sys, fields, window, resolution, tol=tol, method=method,
                         **tracer_kwargs)


def _trace_fields(
    sys: binary_system,
    fields: tuple[coincidence | degenerate_coincidence, ...],
    window: tuple[num, num, num, num],
    resolution: tuple[num, num],
    *,
    tol: num,
    method: trace_method,
    **tracer_kwargs: Any,
) -> list[Track]:
    """Trace and tag the curves of several coincidence fields.

    The shared body of :func:`trace_coincidence_pair` and
    :func:`trace_branch_coincidences`; see the former for what each method
    does.

    :param sys: Binary system the fields' phases belong to.
    :type sys: binary_system
    :param fields: The fields to trace, each skipped when degenerate over the
                   window.
    :type fields: tuple[coincidence | degenerate_coincidence, ...]
    :param window: Search box (P_min, T_min, P_max, T_max) in Pa and K.
    :type window: tuple[num, num, num, num]
    :param resolution: Marching step (pixel_width, pixel_height) in Pa and K.
    :type resolution: tuple[num, num]
    :param tol: Error below which a point counts as on the curve, in J/mol.
    :type tol: num
    :param method: ``"continuation"`` or ``"march"``.
    :type method: trace_method
    :param tracer_kwargs: Further keyword arguments for the marching tracer.
    :return: The fields' tracks, tagged with their producing field and
             per-point stability.
    :rtype: list[Track]
    :raises ValueError: If ``method`` is not recognised.
    """
    if method not in ("continuation", "march"):
        raise ValueError(f"Unknown tracing method {method!r}; expected "
                         f"'continuation' or 'march'.")
    tracks: list[Track] = []
    for field in fields:
        if _is_degenerate(field, window, tol):
            continue
        if method == "march":
            for track in CurveTracer(field, window, resolution, tol=tol,
                                     **tracer_kwargs).trace():
                track.phases = field.track_tag()
                _tag_stability(track, sys, field)
                tracks.append(track)
            continue
        equations = (coincidence_equations(field) if isinstance(field, coincidence)
                     else degenerate_equations(field))
        tracer = continuation_tracer(field, equations, window, resolution,
                                     tol=tol, **tracer_kwargs)
        for track, compositions in tracer.trace_records():
            track.phases = field.track_tag()
            for i, (point, X) in enumerate(zip(track, compositions)):
                if X is None:
                    X, _ = field._locate(point.P, point.T)
                track.stable[i] = _is_realized_at(sys, field, X, point.P, point.T)
            tracks.append(track)
    return tracks


def _tag_stability(track: Track, sys: binary_system,
                   field: coincidence | degenerate_coincidence) -> None:
    """Mark each point of a coincidence track stable or metastable, in place.

    A coincidence point is realised in the equilibrium diagram only if one of
    the two phases being compared genuinely sits on the system's lower
    Gibbs-energy envelope at that (P, T, X); otherwise the coincidence is a
    genuine solution of the tangency equations that the true equilibrium
    never visits. Delegates the envelope check itself to :func:`_is_realized`.
    Used by the marching path; the continuation path tags at the composition it
    converged on instead.

    Works for either field type: both expose ``.phases`` and a
    ``_locate(P, T) -> (X, residual)`` method (:class:`degenerate_coincidence`
    just reports its fixed X back), so this needs no branching on which kind
    produced the track.

    :param track: Track to tag; mutated in place.
    :type track: Track
    :param sys: Binary system the track's two phases belong to.
    :type sys: binary_system
    :param field: The field that produced the track, used to relocate each
                  point's composition.
    :type field: coincidence | degenerate_coincidence
    """
    for i, point in enumerate(track):
        X, _ = field._locate(point.P, point.T)
        track.stable[i] = _is_realized_at(sys, field, X, point.P, point.T)


def _is_realized_at(sys: binary_system,
                    field: coincidence | degenerate_coincidence,
                    X: num, P: num, T: num) -> bool:
    """Decide whether one coincidence point is realised in the equilibrium diagram.

    The per-point test of :func:`_tag_stability` and of the continuation path
    of :func:`trace_coincidence_pair`, given the point's composition: applies
    :func:`_is_realized` to the field's pair.

    :param sys: Binary system the coincidence pair belongs to.
    :type sys: binary_system
    :param field: The field that produced the point, naming the pair.
    :type field: coincidence | degenerate_coincidence
    :param X: The coincidence composition.
    :type X: num
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :return: True if the point lies on the true lower envelope.
    :rtype: bool
    """
    ph1, ph2 = field.phases
    return _is_realized(sys, ph1, ph2, X, P, T)


def _is_realized(sys: binary_system, ph1: phase, ph2: phase, X: num, P: num, T: num,
                 tol: num = TANGENCY_TOL) -> bool:
    """Check whether a coincidence composition lies on the true lower envelope.

    At an interior coincidence the two curves touch with a common slope, so the
    only line that can support the lower envelope there is their shared
    tangent. The point is on the envelope exactly when that line lies on or
    below every phase everywhere, which :func:`~model.solvers.envelope.supports`
    decides exactly, canyon by canyon, with no tangent construction. At an
    endmember composition the envelope's value is just the lowest phase's value
    there, so the point is on it when no phase is lower.

    The tolerance bounds how far a phase may dip below the line anywhere, the
    same criterion the univariant and critical tags use. (A former test compared
    the envelope with the curves at ``X`` alone. Where a new tie line pivots in
    near ``X``, the envelope drops there only at second order, so that test kept
    the point stable for a few pixels past the invariant point.)

    :param sys: Binary system the coincidence pair belongs to.
    :type sys: binary_system
    :param ph1: First phase of the coincidence pair.
    :type ph1: phase
    :param ph2: Second phase of the coincidence pair.
    :type ph2: phase
    :param X: Composition to check.
    :type X: num
    :param P: Pressure in Pa.
    :type P: num
    :param T: Temperature in K.
    :type T: num
    :param tol: Depth in J/mol a phase may reach below the tangent (default:
                :data:`TANGENCY_TOL`; the pair itself satisfies its equations
                only to that tolerance).
    :type tol: num
    :return: True if nothing in the system lies more than ``tol`` below the
             pair's tangent at ``X``.
    :rtype: bool
    """
    # ph1(X) and ph2(X) coincide only up to the solve's residual, so average
    # them rather than picking one arbitrarily; likewise the slopes.
    G_here = 0.5 * (float(ph1.G(X, P, T)) + float(ph2.G(X, P, T)))
    if X == 0.0 or X == 1.0:
        return all(float(ph.G(X, P, T)) >= G_here - tol for ph in sys)
    slope = 0.5 * (float(ph1.dG(X, P, T)) + float(ph2.dG(X, P, T)))
    return supports(sys, slope, G_here - slope * X, P, T, tol)


if __name__ == "__main__":
    _sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
