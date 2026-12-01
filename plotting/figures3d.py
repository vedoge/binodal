"""
Free-energy surfaces: individual phases, the lower hull, and either ruled
tangent-line strips or a genuine tangent plane, depending on the
representation.

**Whether a tangent plane exists is decided by
:func:`model.thermo.representation.tangency_valid`, not by this module.** A
surface of ``G`` against composition and an intensive variable (temperature
or pressure) is a valid, *natural* representation -- ``parse("G-X-T")``
returns ``representation.NATURAL`` -- but ``spec.tangency`` on it is false,
because temperature and pressure are not lever-rule variables: a two-phase
mixture does not partition them the way it partitions composition, volume or
entropy. :func:`potential_surface_figure` handles this case, and is honest
about the difference: at each value of the second axis, the equilibrium
condition is the ordinary 1-D common tangent *line* in composition, exactly
what the G-X panel already draws
(:func:`plotting.figures.potential_curve_figure`). Stacking that line's feet
across the second axis produces a ruled surface -- a
:class:`~plotting.drawing.strip` -- for legibility, not as an additional
physical claim: only each row of it is a genuine tangent construction, and
:mod:`plotting.drawing` documents that distinction on
:class:`~plotting.drawing.strip` itself.

``F`` against ``(V, X)`` at fixed ``T`` is different: both ``V`` and ``X`` are
lever-rule variables of ``F`` (:data:`model.thermo.representation.LEVER_RULE`),
so ``spec.tangency`` is true, and a genuine tangent *plane* exists.
:func:`helmholtz_surface_figure` builds one -- **with no new equilibrium
solver.** The identity that makes this possible: lifting the existing G-X
common tangent's feet through ``V = phase.V(X, P, T)`` places them on a plane
tangent to both Helmholtz surfaces at once, because
``(∂F/∂X)_{V,T} = (∂G/∂X)_{P,T}`` identically -- a consequence of ``F``
being written in its own natural variables, not a new physical claim. That
identity was checked symbolically (four conditions, all reducing to 0) before
this function was written, on a closed-form Berman-style instance where the
volume inversion has no numerical root-finding to hide behind. See
:func:`helmholtz_surface_figure`'s own docstring for the construction, and
:mod:`model.thermo.representation` for why the same trick does not exist for
``G`` against an intensive variable.

For the same reason ``potential_surface_figure``'s hull is never a 2-D convex
hull over the point cloud ``(X, Y, G)``: ``G`` is *concave* in both
temperature and pressure at fixed composition
(:data:`model.thermo.representation.STABLE_CURVATURE` gives ``-1`` for both),
so a hull taken over all three coordinates at once would select the *wrong*
side of the surface in the swept direction. The only convexity that is
physically meaningful there is in composition, so that hull is built row by
row -- one ordinary lower-envelope construction per value of the second axis,
read off the same :class:`~model.solvers.stable_sequence.stable_sequence`
that :func:`plotting.figures.potential_curve_figure` samples for a single
state point -- and stacked, never solved jointly.
``helmholtz_surface_figure``'s hull is built the same way, row by row over a
pressure sweep, and extends to every sampled composition (not just a
tangent's two feet) by the same lever rule that already governs ``V`` across
a two-phase mixture.

Three slices are supported, all reached by :func:`plotting.spec.parse`: ``G``
against ``(X, T)`` at fixed ``P`` (``"G-X-T"``), ``G`` against ``(X, P)`` at
fixed ``T`` (``"G-X-P"``), and ``F`` against ``(V, X)`` at fixed ``T``
(``"F-V-X"``). All three are natural representations that already validate
through :mod:`plotting.spec`; no new specification class is needed.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional, Sequence

import numpy as np
from numpy.typing import NDArray

from model.solvers import build_tangents, find_stability
from model.thermo.phase.phase import phase as phase_t
from model.thermo.system import binary_system
from plotting.drawing import COLOUR, Family, drawing3d, phase_colour, strip, surface
from plotting.spec import DEFAULTS, Axis, PotentialSpec

_X_STEPS = 201
"""Default composition resolution of a free-energy surface's grid.

Cheap: each column is only a phase evaluation or a bisection into an
already-built :class:`~model.solvers.stable_sequence.stable_sequence`, so this
matches the 2-D panels' own resolution (``Axis.n`` = 200) -- fine enough to
resolve the steep ``RT ln X`` walls at either endmember and a narrow
miscibility gap's feet.
"""

_Y_STEPS = 81
"""Default resolution of the swept second axis.

Expensive: every row pays a full :func:`~model.solvers.build_tangents` and
:func:`~model.solvers.find_stability` solve, the same cost the G-X panel pays
once per click. At 81 rows the slowest worked example (10) still builds in a
few seconds on the render thread, while a solvus or loop that opens and closes
within the swept window is traced by tens of rows rather than a handful.
"""


def _row_state(spec: PotentialSpec, y: float) -> tuple[float, float]:
    """Read the (P, T) state a grid row is evaluated at.

    :param spec: The two-axis specification the surface is built for; its
        second axis names which intensive variable is swept and its one
        fixed slice supplies the other.
    :type spec: PotentialSpec
    :param y: The swept axis's value for this row, in SI.
    :type y: float
    :return: ``(P, T)`` in SI.
    :rtype: tuple[float, float]
    """
    fixed = spec.fixed[0]
    if fixed.var == "P":
        return float(fixed.value), float(y)
    return float(y), float(fixed.value)


def _phase_index(sys: binary_system, ph: object) -> int:
    """Find a phase's position in a system, by identity rather than value.

    ``phase.__eq__`` compares by value, and a system can legitimately hold two
    distinct phases that compare equal, so an index has to be recovered by
    identity here -- the same reasoning
    :func:`model.solvers.section._phase_index` acts on, kept local rather than
    imported since it is two lines and that module is presentation-adjacent
    territory this one does not otherwise touch.

    :param sys: The system to search.
    :type sys: binary_system
    :param ph: The phase to locate.
    :type ph: object
    :return: The phase's index, or -1 if it is not (by identity) in the system.
    :rtype: int
    """
    for i, candidate in enumerate(sys):
        if candidate is ph:
            return i
    return -1


def _display(axis: Axis, values: NDArray[np.float64] | Sequence[float]) -> NDArray[np.float64]:
    """Convert an array of SI values into an axis's display unit.

    :param axis: Axis whose display unit the values are converted into.
    :type axis: Axis
    :param values: Values in SI.
    :type values: NDArray[np.float64] or Sequence[float]
    :return: The same values, in display units.
    :rtype: NDArray[np.float64]
    """
    return axis.display_unit.to_display(np.asarray(values, dtype=float))


def phase_label(sys: binary_system, i: int) -> str:
    """Name a phase for a legend, falling back to its index when unnamed.

    :param sys: The system the phase belongs to.
    :type sys: binary_system
    :param i: The phase's index.
    :type i: int
    :return: ``phase.name`` if set, else ``"Phase i"``.
    :rtype: str
    """
    name = sys[i].name
    return name if name else f"Phase {i}"


def potential_surface_figure(spec: PotentialSpec, sys: binary_system, *,
                             x_steps: int = _X_STEPS,
                             y_steps: int = _Y_STEPS,
                             tilt: bool = True) -> drawing3d:
    """Build a free-energy surface figure: every phase, the lower hull, and tangent strips.

    Samples every phase's potential over a rectangular grid
    (:attr:`~plotting.spec.PotentialSpec.axes`), builds the ordinary 1-D
    common tangent construction at each row
    (:func:`~model.solvers.build_tangents`, :func:`~model.solvers.find_stability`
    -- the same pair :func:`plotting.figures.potential_curve_figure` calls for
    a single state point), and assembles three kinds of drawable object from
    the result: one :class:`~plotting.drawing.surface` per phase (every
    ``Z`` finite -- a phase's own potential is defined everywhere in
    composition), one hull :class:`~plotting.drawing.surface` read off each
    row's stable sequence, and one :class:`~plotting.drawing.strip` per
    coexisting phase pair that appears anywhere on the grid. See the module
    docstring for why the hull and the strips are built row by row rather
    than as any kind of joint construction over the whole grid.

    A row whose tangent construction raises (see
    :func:`model.solvers.solver.build_tangents`) contributes no tangents and a
    hull row of ``NaN`` -- :data:`~plotting.spec.MASK`'s policy, applied here
    exactly as :mod:`plotting.backends.wolfram` applies it to a hole in any
    other surface -- rather than aborting the whole figure over one
    ill-conditioned row.

    :param spec: A two-axis potential specification with ``potential == "G"``,
        one axis "X" and the other "T" or "P", and a single fixed slice
        naming the remaining intensive variable. This is exactly what
        ``parse("G-X-T")`` or ``parse("G-X-P")`` returns.
    :type spec: PotentialSpec
    :param sys: The system whose phases are drawn.
    :type sys: binary_system
    :param x_steps: Composition samples across the grid.
    :type x_steps: int
    :param y_steps: Samples of the swept second axis. Each one solves a full
        common-tangent construction, so this is the resolution that costs.
    :type y_steps: int
    :param tilt: Whether to subtract the hull's best-fit plane from every
        surface and strip, so their curvature is visible; see :func:`_tilted`.
    :type tilt: bool
    :return: The renderer-neutral 3-D drawing.
    :rtype: drawing3d
    :raises NotImplementedError: If the spec is not a two-axis G surface
        against composition and one intensive variable.
    :raises ValueError: If the system holds no phases.
    """
    if (spec.potential != "G" or len(spec.axes) != 2
            or {axis.var for axis in spec.axes} not in ({"X", "T"}, {"X", "P"})
            or len(spec.fixed) != 1):
        raise NotImplementedError(
            "potential_surface_figure only draws G against X and one of T or "
            f"P, at the other fixed; got {spec.potential} against "
            f"{[axis.var for axis in spec.axes]} at fixed "
            f"{[s.var for s in spec.fixed]}.")
    if len(sys) == 0:
        raise ValueError("Cannot draw a free-energy surface of a system with no phases.")

    X_axis = spec.axes[0] if spec.axes[0].var == "X" else spec.axes[1]
    Y_axis = spec.axes[1] if spec.axes[0].var == "X" else spec.axes[0]
    G_axis = spec.value

    X = np.linspace(0.0, 1.0, x_steps)
    Y = np.linspace(Y_axis.lo, Y_axis.hi, y_steps)

    n_phases = len(sys)
    phase_Z = np.full((y_steps, x_steps, n_phases), np.nan)
    hull_Z = np.full((y_steps, x_steps), np.nan)
    row_tangents: list[list[tuple[int, int, float, float, float, float]]] = []

    for yi, y in enumerate(Y):
        P, T = _row_state(spec, float(y))
        for pi, ph in enumerate(sys):
            phase_Z[yi, :, pi] = [ph.G(float(x), P, T) for x in X]

        try:
            tangents = build_tangents(sys, P, T)
            sequence = find_stability(sys, tangents, P, T)
        except ValueError:
            row_tangents.append([])
            continue

        for xi, x in enumerate(X):
            stable = sequence.at(float(x))
            if isinstance(stable, phase_t):
                hull_Z[yi, xi] = stable.G(float(x), P, T)
            else:
                hull_Z[yi, xi] = stable.value_at(float(x))

        row = []
        for tangent in sequence.tangents():
            i = _phase_index(sys, tangent.ph1)
            j = _phase_index(sys, tangent.ph2)
            row.append((i, j, float(tangent.x1), float(tangent.x2),
                       float(tangent.value_at(tangent.x1)),
                       float(tangent.value_at(tangent.x2))))
        row_tangents.append(row)

    X_disp = _display(X_axis, X)
    Y_disp = _display(Y_axis, Y)
    X_grid, Y_grid = np.meshgrid(X_disp, Y_disp)

    surfaces: list[surface] = []
    for pi in range(n_phases):
        surfaces.append(surface(
            X_grid, Y_grid, _display(G_axis, phase_Z[:, :, pi]),
            label=phase_label(sys, pi), colour=phase_colour(pi), key=pi))
    surfaces.append(surface(
        X_grid, Y_grid, _display(G_axis, hull_Z),
        label="Lower hull", colour=COLOUR[Family.STABLE], key="hull"))

    strips = _build_strips(sys, row_tangents, Y, X_axis, Y_axis, G_axis)

    d = drawing3d(tuple(surfaces), tuple(strips), X_axis, Y_axis, G_axis,
                  caption=spec.caption)
    return _tilted(d) if tilt else d


def _tilted(d: drawing3d) -> drawing3d:
    """Subtract the lower hull's least-squares plane from every surface and strip.

    A free-energy surface is dominated by its first-order terms -- the
    endmember potentials and their steep, nearly linear dependence on the
    swept variable -- which dwarf the curvature that decides stability, so
    an untransformed surface reads as a tilted, almost flat sheet. Subtracting
    one plane ``a + b x + c y`` from every height in the figure is an affine
    map of the scene, so it changes no physical statement the figure makes:
    curvature in every direction (and so convexity) is untouched, a straight
    tie line stays straight, a common tangent line or plane stays tangent to
    the same surfaces at the same points, and the relative order of two
    surfaces at one ``(x, y)`` -- which phase is stable -- is preserved. What
    it removes is only the slope that hid that curvature.

    The plane is fitted to the hull surface's points inside the frame
    (:meth:`~plotting.drawing.drawing3d.framed`) when it has at least three,
    since the hull is the surface whose convexity the figure exists to show;
    otherwise to every framed point. The fit is solved in centred, scaled
    coordinates, since a volume axis in m³/mol and an energy axis in J/mol
    differ by some nine orders of magnitude. The potential axis is relabelled
    to say a plane was removed and is autoscaled, since its original range no
    longer describes the tilted heights.

    :param d: The untilted drawing, in display units.
    :type d: drawing3d
    :return: The same drawing with every height shifted by the fitted plane,
        or ``d`` unchanged when fewer than three framed points exist to fit.
    :rtype: drawing3d
    """
    hull = tuple(s for s in d.surfaces if s.key == "hull")
    x, y, z = replace(d, surfaces=hull, strips=()).framed()
    if x.size < 3:
        x, y, z = d.framed()
    if x.size < 3:
        return d

    x0, y0 = float(x.mean()), float(y.mean())
    x_s = float(np.ptp(x)) or 1.0
    y_s = float(np.ptp(y)) or 1.0
    A = np.column_stack([np.ones_like(x), (x - x0) / x_s, (y - y0) / y_s])
    (a, b, c), *_ = np.linalg.lstsq(A, z, rcond=None)

    def plane(X: NDArray[np.float64], Y: NDArray[np.float64]) -> NDArray[np.float64]:
        return a + b * (X - x0) / x_s + c * (Y - y0) / y_s

    surfaces = tuple(replace(s, Z=s.Z - plane(s.X, s.Y)) for s in d.surfaces)
    strips = tuple(replace(st, Z=st.Z - plane(st.X, st.Y)) for st in d.strips)
    z_axis = replace(d.z_axis, autoscale=True,
                     label=f"{d.z_axis.var} - plane ({d.z_axis.display_unit.symbol})")
    return replace(d, surfaces=surfaces, strips=strips, z_axis=z_axis)


type _PairKey = tuple[tuple[int, int], int]


def _group_pair_runs(rows: Sequence[tuple[float, list[tuple]]]
                     ) -> list[tuple[tuple[int, int], list[tuple]]]:
    """Group per-row tangent records into contiguous runs sharing a phase pair.

    Shared by :func:`_build_strips` and :func:`_build_fvx_strips`: both sweep
    some parameter row by row and, at each row, collect zero or more tangents
    -- each a tuple whose first two fields are the phase indices it connects
    -- and both need the same rule for turning that into runs of rows that
    belong to the same drawable strip.

    Rows are visited in order and grouped by the *unordered* pair of phase
    indices each tangent connects. A pair that drops out of a row and
    reappears later starts a new run rather than bridging the gap: unlike
    :meth:`~model.solvers.section.section.boundaries`, which tolerates a
    one-step dropout because its rows come from a refined, possibly
    knife-edged sweep, this module's rows are an evenly spaced grid with no
    refinement, so a missing row is either a real topology change or the row
    of a construction that raised -- and a strip should not paper over either
    by pretending the two sides are one surface.

    Two tangents of the same pair within one row are kept apart by an
    occurrence counter, mirroring :func:`model.solvers.section._transitions`;
    entries are visited in ascending order of their third field (each
    caller's composition foot) so the counter's order is deterministic.

    :param rows: Per-row ``(y, entries)`` pairs, in sweep order, where ``y``
        is that row's sweep value and each entry in ``entries`` is a tuple
        ``(i, j, *rest)``.
    :type rows: Sequence[tuple[float, list[tuple]]]
    :return: One ``(pair, points)`` per run, where ``points`` is
        ``[(y, *rest), ...]`` in sweep order; a run of a single row is
        included and left for the caller to drop, exactly as it left one row
        of ``row_tangents`` empty rather than deciding that for the caller.
    :rtype: list[tuple[tuple[int, int], list[tuple]]]
    """
    open_runs: dict[_PairKey, list[tuple]] = {}
    finished: list[tuple[_PairKey, list[tuple]]] = []

    for y, row in rows:
        occurrence: dict[tuple[int, int], int] = {}
        present: set[_PairKey] = set()
        for entry in sorted(row, key=lambda e: e[2]):
            i, j = entry[0], entry[1]
            pair = (min(i, j), max(i, j))
            occ = occurrence.get(pair, 0)
            occurrence[pair] = occ + 1
            key = (pair, occ)
            present.add(key)
            open_runs.setdefault(key, []).append((float(y), *entry[2:]))

        for key in list(open_runs):
            if key not in present:
                finished.append((key, open_runs.pop(key)))

    finished.extend(open_runs.items())
    return [(pair, points) for (pair, _occ), points in finished]


def _pair_label(sys: binary_system, i: int, j: int) -> str:
    """Name a coexisting phase pair for a legend, marking a self-tangent.

    :param sys: The system the phases belong to.
    :type sys: binary_system
    :param i: Index of one phase.
    :type i: int
    :param j: Index of the other; equal to ``i`` for a self-tangent bridging
        one phase's own miscibility gap.
    :type j: int
    :return: A legend label.
    :rtype: str
    """
    return (f"{phase_label(sys, i)} miscibility gap" if i == j
           else f"{phase_label(sys, i)}-{phase_label(sys, j)}")


def _build_strips(sys: binary_system,
                  row_tangents: list[list[tuple[int, int, float, float, float, float]]],
                  Y: NDArray[np.float64], X_axis: Axis, Y_axis: Axis,
                  G_axis: Axis) -> list[strip]:
    """Group per-row tangent feet into ruled tangent-*line* strips.

    See the module docstring for why this is a stack of independently valid
    tangent lines, not a tangent plane, for :func:`potential_surface_figure`'s
    representations.

    :param sys: The system the tangents' phases belong to.
    :type sys: binary_system
    :param row_tangents: Per-row tangent feet, as built by
        :func:`potential_surface_figure`; each entry is
        ``(i, j, x1, x2, z1, z2)``.
    :type row_tangents: list[list[tuple[int, int, float, float, float, float]]]
    :param Y: The swept axis's SI samples, parallel to ``row_tangents``.
    :type Y: NDArray[np.float64]
    :param X_axis: The composition axis, for display-unit conversion.
    :type X_axis: Axis
    :param Y_axis: The swept axis, for display-unit conversion.
    :type Y_axis: Axis
    :param G_axis: The potential axis, for display-unit conversion.
    :type G_axis: Axis
    :return: One strip per run of at least two consecutive rows sharing a pair.
    :rtype: list[strip]
    """
    strips: list[strip] = []
    for (i, j), points in _group_pair_runs(list(zip(Y, row_tangents))):
        if len(points) < 2:
            continue
        points = sorted(points, key=lambda p: p[0])
        X_pts = np.array([[p[1], p[2]] for p in points])
        Y_pts = np.array([p[0] for p in points])
        Z_pts = np.array([[p[3], p[4]] for p in points])

        X_disp = _display(X_axis, X_pts)
        Y_disp = _display(Y_axis, Y_pts)
        Z_disp = _display(G_axis, Z_pts)
        Y_grid = np.repeat(Y_disp[:, None], 2, axis=1)

        strips.append(strip(X_disp, Y_grid, Z_disp, label=_pair_label(sys, i, j),
                            colour=COLOUR[Family.TIE_LINE], key=(i, j)))
    return strips


_V_STEPS = 121
"""Default volume resolution of a phase's own Helmholtz surface.

Cheap relative to a swept row, but not free: each point is one
:meth:`~model.thermo.phase.phase.phase.F` call, itself a bracketed pressure
inversion (:meth:`~model.thermo.phase.phase.phase.P_at_V`), not a closed-form
evaluation.
"""

_P_STEPS = 81
"""Default resolution of the pressure sweep that builds the tangent plane
and the hull surface.

Pressure is not a plotted axis of ``F(T, V, X)`` -- it is the internal
parameter that traces the tangent plane out, exactly as
:attr:`~plotting.spec.MapSpec.resolution` is a marching parameter rather
than a natural variable of the P-T map. Costs the same as :data:`_Y_STEPS`
per row, for the same reason.
"""


def _lever_fraction(X: float, X1: float, X2: float) -> float:
    """Fraction of the low-composition phase in a two-phase mixture at X.

    The lever rule already governing composition
    (:data:`model.thermo.representation.LEVER_RULE`), read for the fraction
    itself rather than for the quantity it weights: any lever-rule quantity
    -- here, volume -- mixes as ``f * value_1 + (1 - f) * value_2`` with this
    same ``f``.

    :param X: Composition inside the coexistence, ``X1 <= X <= X2``.
    :type X: float
    :param X1: Low-composition foot.
    :type X1: float
    :param X2: High-composition foot.
    :type X2: float
    :return: ``f`` such that ``X = f * X1 + (1 - f) * X2``.
    :rtype: float
    """
    return (X2 - X) / (X2 - X1)


def helmholtz_surface_figure(spec: PotentialSpec, sys: binary_system, *,
                             P_range: Optional[tuple[float, float]] = None,
                             x_steps: int = _X_STEPS, v_steps: int = _V_STEPS,
                             p_steps: int = _P_STEPS, tilt: bool = True) -> drawing3d:
    """Build a Helmholtz free-energy surface: every phase, the lower hull, and a tangent plane.

    Unlike :func:`potential_surface_figure`, ``V`` and ``X`` are *both*
    lever-rule variables of ``F``, so a genuine common tangent **plane**
    exists here (:func:`model.thermo.representation.tangency_valid` is true
    for ``F`` over ``(V, X)`` at fixed ``T``) -- and it is built with no new
    equilibrium solver. At each of several pressures, this reuses the
    project's existing 1-D common tangent
    (:func:`~model.solvers.build_tangents`, :func:`~model.solvers.find_stability`
    -- the same pair :func:`potential_surface_figure` and
    :func:`plotting.figures.potential_curve_figure` call) and reads the
    volume each foot already sits at,
    ``V_i = phase_i.V(X_i, P, T)``. Those two lifted points turn out to lie
    on a plane tangent to both Helmholtz surfaces at once, because the
    identity ``(∂F/∂X)_{V,T} = (∂G/∂X)_{P,T}`` holds regardless of how the
    volume was reached: it is ``F``'s own natural-variable differential,
    ``dF = -S dT - P dV + (mu_1 - mu_2) dX``, not a property of any one
    solution model. Sweeping pressure at the spec's fixed temperature then
    traces the whole tangent-plane family that envelopes the two-phase
    region, exactly as :func:`potential_surface_figure` traces its ruled
    strip by sweeping an intensive variable -- the difference is that here
    every member of the family is independently a genuine bitangent plane,
    not merely a tangent line.

    The hull surface extends the same idea to every sampled composition, not
    just a tangent's two feet: at each swept pressure, every column reads the
    row's :class:`~model.solvers.stable_sequence.stable_sequence`
    (:meth:`~model.solvers.stable_sequence.stable_sequence.at`) exactly as
    :func:`potential_surface_figure`'s hull does, but also computes a volume
    for that composition -- the stable phase's own
    :meth:`~model.thermo.phase.phase.phase.V` outside any coexistence, or the
    lever-rule blend of the bounding tangent's two feet
    (:func:`_lever_fraction`) inside one, since volume is a lever-rule
    quantity across a two-phase mixture exactly as composition is.

    Each phase's own surface is instead sampled directly over a rectangular
    ``(V, X)`` grid via :meth:`~model.thermo.phase.phase.phase.F`, which
    tracks the default "vapour" branch of the pressure inversion. That
    method's own docstring warns it is non-monotonic in ``V`` below a
    phase's critical temperature; every worked example in this project uses
    a Berman-style volume (linear in pressure, single-valued at any
    temperature), for which the warning does not apply. A grid point the
    inversion cannot reach is left as ``NaN`` -- :data:`~plotting.spec.MASK`'s
    policy, as elsewhere in this module.

    :param spec: A two-axis potential specification with ``potential == "F"``,
        axes "V" and "X" in either order, and a single fixed slice naming
        temperature. This is exactly what ``parse("F-V-X")`` returns.
    :type spec: PotentialSpec
    :param sys: The system whose phases are drawn.
    :type sys: binary_system
    :param P_range: Pressure range swept, in SI, to build the tangent-plane
        family and the hull surface. Not a spec axis -- pressure is not a
        natural variable of ``F`` -- so it defaults to the project's
        standard pressure range (:data:`~plotting.spec.DEFAULTS`\\ ``["P"]``)
        rather than coming from ``spec`` itself.
    :type P_range: Optional[tuple[float, float]]
    :param x_steps: Composition samples across every grid.
    :type x_steps: int
    :param v_steps: Volume samples across each phase's own surface.
    :type v_steps: int
    :param p_steps: Pressure samples swept to build the hull and the tangent
        plane. Each one solves a full common-tangent construction, so this is
        the resolution that costs. Where any row finds a coexistence, a second
        sweep of as many rows again refines the pressure band that holds it,
        so up to ``2 * p_steps`` rows are solved.
    :type p_steps: int
    :param tilt: Whether to subtract the hull's best-fit plane from every
        surface and strip, so their curvature is visible; see :func:`_tilted`.
    :type tilt: bool
    :return: The renderer-neutral 3-D drawing.
    :rtype: drawing3d
    :raises NotImplementedError: If the spec is not a two-axis F surface
        against V and X at fixed T.
    :raises ValueError: If the system holds no phases.
    """
    if (spec.potential != "F" or len(spec.axes) != 2
            or {axis.var for axis in spec.axes} != {"V", "X"}
            or len(spec.fixed) != 1 or spec.fixed[0].var != "T"):
        raise NotImplementedError(
            "helmholtz_surface_figure only draws F against V and X, at "
            f"fixed T; got {spec.potential} against "
            f"{[axis.var for axis in spec.axes]} at fixed "
            f"{[s.var for s in spec.fixed]}.")
    if len(sys) == 0:
        raise ValueError("Cannot draw a free-energy surface of a system with no phases.")

    V_axis = spec.axes[0] if spec.axes[0].var == "V" else spec.axes[1]
    X_axis = spec.axes[0] if spec.axes[0].var == "X" else spec.axes[1]
    F_axis = spec.value
    T = float(spec.fixed[0].value)
    if P_range is None:
        P_range = (DEFAULTS["P"].lo, DEFAULTS["P"].hi)

    X = replace(X_axis, n=x_steps).samples()
    V = replace(V_axis, n=v_steps).samples()
    P = replace(DEFAULTS["P"], lo=P_range[0], hi=P_range[1], n=p_steps).samples()

    n_phases = len(sys)
    phase_F = np.full((x_steps, v_steps, n_phases), np.nan)
    for phase_i, ph in enumerate(sys):
        for xi, x in enumerate(X):
            for vi, v in enumerate(V):
                try:
                    phase_F[xi, vi, phase_i] = ph.F(T, float(v), float(x))
                except (ValueError, ArithmeticError):
                    continue

    def solve_row(p: float) -> tuple[list[tuple[int, int, float, float, float, float, float, float]],
                                      NDArray[np.float64], NDArray[np.float64]]:
        """Solve one pressure's tangent feet and hull row; empty and NaN if the solve raises."""
        V_row = np.full(x_steps, np.nan)
        F_row = np.full(x_steps, np.nan)
        try:
            tangents = build_tangents(sys, p, T)
            sequence = find_stability(sys, tangents, p, T)
        except ValueError:
            return [], V_row, F_row

        row = []
        for tangent in sequence.tangents():
            i = _phase_index(sys, tangent.ph1)
            j = _phase_index(sys, tangent.ph2)
            X1, X2 = float(tangent.x1), float(tangent.x2)
            V1 = float(tangent.ph1.V(X1, p, T))
            V2 = float(tangent.ph2.V(X2, p, T))
            F1 = float(tangent.ph1.G(X1, p, T)) - p * V1
            F2 = float(tangent.ph2.G(X2, p, T)) - p * V2
            row.append((i, j, X1, X2, V1, V2, F1, F2))

        for xi, x in enumerate(X):
            x = float(x)
            stable = sequence.at(x)
            if isinstance(stable, phase_t):
                v = float(stable.V(x, p, T))
                g = float(stable.G(x, p, T))
            else:
                X1, X2 = float(stable.x1), float(stable.x2)
                f = _lever_fraction(x, X1, X2)
                V1 = float(stable.ph1.V(X1, p, T))
                V2 = float(stable.ph2.V(X2, p, T))
                v = f * V1 + (1.0 - f) * V2
                g = float(stable.value_at(x))
            V_row[xi] = v
            F_row[xi] = g - p * v
        return row, V_row, F_row

    # Coexistence typically spans only a narrow band of the pressure window
    # (a saturation pressure up to a mixture critical pressure), so a sweep
    # spaced over the whole window lands only a handful of rows in it. A
    # second sweep of p_steps rows across that band -- widened by one coarse
    # row each side, so its ends are bracketed -- resolves the tie-line
    # family and the hull's two-phase sheet as finely as the rest.
    rows = {float(p): solve_row(float(p)) for p in P}
    hits = [k for k, p in enumerate(P) if rows[float(p)][0]]
    if hits:
        band_lo = float(P[max(hits[0] - 1, 0)])
        band_hi = float(P[min(hits[-1] + 1, len(P) - 1)])
        band = replace(DEFAULTS["P"], lo=band_lo, hi=band_hi, n=p_steps).samples()
        for p in band:
            if float(p) not in rows:
                rows[float(p)] = solve_row(float(p))
    P = np.array(sorted(rows))
    row_tangents = [rows[float(p)][0] for p in P]
    hull_V = np.array([rows[float(p)][1] for p in P])
    hull_F = np.array([rows[float(p)][2] for p in P])

    V_disp = _display(V_axis, V)
    X_disp = _display(X_axis, X)
    V_grid, X_grid = np.meshgrid(V_disp, X_disp)  # shape (x_steps, v_steps)

    surfaces: list[surface] = []
    for phase_i in range(n_phases):
        surfaces.append(surface(
            V_grid, X_grid, _display(F_axis, phase_F[:, :, phase_i]),
            label=phase_label(sys, phase_i), colour=phase_colour(phase_i),
            key=phase_i))

    X_hull = np.tile(X[None, :], (len(P), 1))
    surfaces.append(surface(
        _display(V_axis, hull_V), _display(X_axis, X_hull), _display(F_axis, hull_F),
        label="Lower hull", colour=COLOUR[Family.STABLE], key="hull"))

    strips = _build_fvx_strips(sys, row_tangents, P, X_axis, V_axis, F_axis)

    d = drawing3d(tuple(surfaces), tuple(strips), V_axis, X_axis, F_axis,
                  caption=spec.caption)
    return _tilted(d) if tilt else d


def _build_fvx_strips(sys: binary_system,
                      row_tangents: list[list[tuple[int, int, float, float,
                                                    float, float, float, float]]],
                      P: NDArray[np.float64], X_axis: Axis, V_axis: Axis,
                      F_axis: Axis) -> list[strip]:
    """Group per-row tangent feet into a genuine tangent-plane mesh.

    The plane counterpart of :func:`_build_strips`: instead of one shared
    row value repeated across both columns (an intensive variable, the same
    for both feet by construction), each foot here carries its *own* volume,
    so both :attr:`~plotting.drawing.strip.X` and
    :attr:`~plotting.drawing.strip.Y` vary per column -- the two feet of one
    row are two independent points in ``(V, X)``, not two points sharing one
    coordinate.

    :param sys: The system the tangents' phases belong to.
    :type sys: binary_system
    :param row_tangents: Per-row tangent feet, as built by
        :func:`helmholtz_surface_figure`; each entry is
        ``(i, j, X1, X2, V1, V2, F1, F2)``.
    :type row_tangents: list[list[tuple[int, int, float, float, float, float, float, float]]]
    :param P: The pressure sweep's SI samples, parallel to ``row_tangents``
        -- used only to order rows along the family, never displayed:
        pressure is not one of this figure's axes.
    :type P: NDArray[np.float64]
    :param X_axis: The composition axis, for display-unit conversion.
    :type X_axis: Axis
    :param V_axis: The volume axis, for display-unit conversion.
    :type V_axis: Axis
    :param F_axis: The potential axis, for display-unit conversion.
    :type F_axis: Axis
    :return: One strip per run of at least two consecutive pressures sharing
        a coexisting phase pair.
    :rtype: list[strip]
    """
    strips: list[strip] = []
    for (i, j), points in _group_pair_runs(list(zip(P, row_tangents))):
        if len(points) < 2:
            continue
        points = sorted(points, key=lambda p: p[0])  # ascending pressure
        X_pts = np.array([[p[1], p[2]] for p in points])
        V_pts = np.array([[p[3], p[4]] for p in points])
        F_pts = np.array([[p[5], p[6]] for p in points])

        V_disp = _display(V_axis, V_pts)
        X_disp = _display(X_axis, X_pts)
        F_disp = _display(F_axis, F_pts)

        strips.append(strip(V_disp, X_disp, F_disp, label=_pair_label(sys, i, j),
                            colour=COLOUR[Family.TIE_LINE], key=(i, j)))
    return strips
