"""
Turning a :class:`~plotting.spec.DiagramSpec` and model output into a figure.

Everything here builds a renderer-neutral :class:`~plotting.drawing.drawing`
record -- no renderer, Wolfram or matplotlib, is imported anywhere in this
module. That is what keeps a figure testable with neither optional dependency
installed, and what lets :mod:`plotting.backends.mpl` and
:mod:`plotting.backends.wolfram` each turn the same record into their own
drawing calls. The model is never re-derived here -- every curve comes from
calling a solver in :mod:`model.solvers` or a method of
:class:`~model.thermo.phase.binary_phase.binary_phase`, never from
reimplementing the thermodynamics those already carry out.

Scoped to the four families the applet's own 2x2 grid draws, not to full
generality over every :class:`~plotting.spec.DiagramSpec`:

* :func:`potential_curve_figure` -- the G-X panel.
* :func:`section_figure` -- the T-X and P-X panels.
* :func:`map_figure` -- the P-T panel.

A :class:`~plotting.spec.StateSpec` (P-V, V-T, ...) is not one of the four
applet panels and has no figure function here.

**Units leave SI only in this module.** Every axis's
:meth:`~plotting.spec.Axis.display_unit` is applied to the data before it is
stored in a :class:`~plotting.drawing.curve`, via :func:`_display`, so that a
:class:`~plotting.drawing.drawing`'s arrays are always already in display
units; the *scale* (linear or logarithmic) is left to each backend's own axis
scaling, applied from the carried-along :class:`~plotting.spec.Axis` objects
rather than pre-transformed here.
"""

from __future__ import annotations

from typing import Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from model.curves.track import Point, Track
from model.solvers import build_tangents, common_tangent, find_stability
from model.solvers.section import (boundary, section, three_phase_line,
                                   tie_line)
from model.solvers.stable_sequence import stable_object
from model.thermo.phase.phase import phase as phase_t
from model.thermo.system import binary_system
from plotting.drawing import Family, curve, drawing, sample
from plotting.figures3d import phase_label
from plotting.spec import Axis, MapSpec, PotentialSpec, SectionSpec

_FAMILY_OF_TRACK: dict[str, Family] = {
    "univariant": Family.UNIVARIANT,
    "coincidence": Family.COINCIDENCE,
    "critical": Family.CRITICAL,
}
"""Which :class:`~plotting.drawing.Family` colours each map track family."""

_FAMILY_ORDER: tuple[str, ...] = ("coincidence", "univariant", "critical")
"""Fixed draw order for map families, so a figure's structure is deterministic."""

TIE_LINES = 24
"""How many of a section's steps contribute tie lines by default.

A sweep solves of order a hundred steps and a tie line is drawn at every one
of them, so an unsubsampled field is a solid block of colour rather than a
readable set of chords. The count is also what keeps the Wolfram backend's
expression small: :func:`plotting.backends.wolfram.render` emits one style
directive per curve, and a few hundred two-point curves bloat it for no gain.
"""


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


def _fixed_value(spec: PotentialSpec, var: str) -> float:
    """Read one variable's value out of a potential spec's fixed slices.

    :param spec: The potential specification to read.
    :type spec: PotentialSpec
    :param var: Variable to look up, e.g. "P" or "T".
    :type var: str
    :return: The slice's value, in SI.
    :rtype: float
    :raises ValueError: If no fixed slice names that variable.
    """
    for slice_ in spec.fixed:
        if slice_.var == var:
            return slice_.value
    raise ValueError(
        f"{spec.potential}-{spec.axes[0].var} needs {var!r} among its fixed "
        f"slices; got {[s.var for s in spec.fixed]}.")


def _named(ph: phase_t) -> str:
    """Name a single phase for a tooltip, falling back when it is unnamed.

    Unlike :func:`~plotting.figures3d.phase_label`, no system index is
    available here to fall back on -- a :class:`~model.curves.track.Track`
    and a :class:`~model.solvers.stable_sequence.stable_sequence` both carry
    phase objects directly, never their position in a
    :class:`~model.thermo.system.binary_system`.

    :param ph: The phase to name.
    :type ph: phase
    :return: ``ph.name`` if set, else a generic placeholder.
    :rtype: str
    """
    return ph.name if ph.name else "unnamed phase"


def _track_label(track: Track) -> str:
    """Name the phase assemblage a traced P-T curve represents.

    :param track: The traced univariant, coincidence or critical curve.
        :attr:`~model.curves.track.Track.phases` holds phase objects for
        every family; a degenerate coincidence appends its fixed endmember
        composition as a fourth, non-phase entry, which is skipped here.
    :type track: Track
    :return: The phases joined with " + ", e.g. "olivine + orthopyroxene +
        liquid", or empty if the track carries no phase tag.
    :rtype: str
    """
    return " + ".join(_named(ph) for ph in track.phases if isinstance(ph, phase_t))


def _stable_label(stable: stable_object) -> str:
    """Name whatever is stable at one segment of a stable sequence.

    :param stable: A single phase, or a common tangent between two.
    :type stable: stable_object
    :return: The phase name, or the two coexisting phases joined with " + ".
    :rtype: str
    """
    if isinstance(stable, common_tangent):
        return f"{_named(stable.ph1)} + {_named(stable.ph2)}"
    return _named(stable)


def _boundary_label(sys: binary_system, edge: boundary) -> str:
    """Name the two fields a section's field-edge boundary separates.

    :param sys: The system the boundary's phase indices are into.
    :type sys: binary_system
    :param edge: The boundary to name.
    :type edge: boundary
    :return: The low- and high-composition assemblages, e.g. "olivine /
        olivine + orthopyroxene".
    :rtype: str
    """
    left = " + ".join(phase_label(sys, i) for i in edge.left)
    right = " + ".join(phase_label(sys, i) for i in edge.right)
    return f"{left} / {right}"


def _reaction_label(sys: binary_system, line: three_phase_line) -> str:
    """Name the three phases a section's three-phase line holds in coexistence.

    :param sys: The system the line's phase indices are into.
    :type sys: binary_system
    :param line: The three-phase line to name.
    :type line: three_phase_line
    :return: The three phases in order of composition, e.g. "olivine +
        orthopyroxene + liquid".
    :rtype: str
    """
    return " + ".join(phase_label(sys, i) for i in line.phases)


def _field_samples(spec: SectionSpec, sec: section) -> tuple[sample, ...]:
    """Scatter one sample per stable stretch of every swept step.

    Cheap: every value here is already sitting in ``sec`` -- a stretch's
    composition midpoint and the assemblage stable over it -- so this reads
    the sweep back rather than resolving anything.

    :param spec: The section specification the sweep was run for, whose
        axes fix the display units.
    :type spec: SectionSpec
    :param sec: The completed sweep.
    :type sec: section
    :return: One :class:`~plotting.drawing.sample` per stable stretch, in
        display units.
    :rtype: tuple[sample, ...]
    """
    X: list[float] = []
    V: list[float] = []
    labels: list[str] = []
    for step in sec.steps:
        value = float(step.T if sec.swept == "T" else step.P)
        sequence = step.sequence
        for i in range(len(sequence)):
            lo, hi = sequence.bounds(i)
            X.append(0.5 * (float(lo) + float(hi)))
            V.append(value)
            labels.append(_stable_label(sequence[i].stable))

    if not X:
        return ()
    disp_X = _display(spec.composition, X)
    disp_V = _display(spec.sweep, V)
    return tuple(sample(float(x), float(v), label)
                for x, v, label in zip(disp_X, disp_V, labels))


def potential_curve_figure(spec: PotentialSpec, sys: binary_system, *,
                           metastable: bool = True) -> drawing:
    """Build the G-X panel: every phase's Gibbs curve, with its common tangent.

    Draws ``phase.G(X, P, T)`` for every phase of the system
    (:data:`~plotting.drawing.Family.PHASE`, black). When ``spec.tangency`` is
    true, also builds this state point's common tangents
    (:func:`model.solvers.build_tangents`, :func:`model.solvers.find_stability`)
    and draws each stable coexistence's tangent line
    (:data:`~plotting.drawing.Family.TANGENT`) from ``x1`` to ``x2``. Every
    other *valid* tangent -- one the tangency solve converged on but the hull
    walk did not select -- is drawn dashed
    (:data:`~plotting.drawing.Family.METASTABLE`) when ``metastable`` is true;
    this is the GX panel's "Metastable Tangents" checkbox.

    :param spec: The potential specification. Must have ``potential == "G"``
        and a single axis, "X" -- the only representation this function draws.
    :type spec: PotentialSpec
    :param sys: The system whose phases are drawn.
    :type sys: binary_system
    :param metastable: Whether to draw valid, unselected tangents dashed.
    :type metastable: bool
    :return: The renderer-neutral drawing.
    :rtype: drawing
    :raises NotImplementedError: If the spec is not a single G-X curve.
    :raises ValueError: If the system holds no phases, or the fixed slices do
        not carry both P and T.
    """
    if spec.potential != "G" or len(spec.axes) != 1 or spec.axes[0].var != "X":
        raise NotImplementedError(
            "potential_curve_figure only draws G against X; got "
            f"{spec.potential} against {[axis.var for axis in spec.axes]}.")
    if len(sys) == 0:
        raise ValueError("Cannot draw the G-X panel of a system with no phases.")

    X_axis = spec.axes[0]
    G_axis = spec.value
    P = _fixed_value(spec, "P")
    T = _fixed_value(spec, "T")
    X = X_axis.samples()

    curves: list[curve] = []
    for phase in sys:
        G = np.array([phase.G(float(x), P, T) for x in X])
        curves.append(curve(_display(X_axis, X), _display(G_axis, G), Family.PHASE))

    if spec.tangency:
        tangents = build_tangents(sys, P, T)
        find_stability(sys, tangents, P, T)
        for tangent in tangents:
            if not tangent.valid:
                continue
            if tangent.stable:
                family = Family.TANGENT
            elif metastable:
                family = Family.METASTABLE
            else:
                continue
            xs = np.array([tangent.x1, tangent.x2])
            ys = np.array([tangent.value_at(float(x)) for x in xs])
            curves.append(curve(_display(X_axis, xs), _display(G_axis, ys),
                                family, dashed=(family is Family.METASTABLE)))

    return drawing(tuple(curves), X_axis, G_axis, caption=spec.caption)


def _tie_line_sample(sec: section, count: int) -> list[tie_line]:
    """Thin a section's tie lines down to a legible number of steps.

    Selects whole *steps* rather than individual tie lines, so a step holding
    two coexistences contributes both and a three-phase step is never shown
    half-drawn.

    Steps are chosen by nearest swept value to an evenly spaced set of
    targets, not by striding the step index. The sweep's steps are not evenly
    spaced: :func:`model.solvers.section._refine` inserts extra ones wherever
    a field edge begins, so an every-k-th stride would cluster the chords onto
    exactly those refinements and leave the rest of the axis bare.

    :param sec: The completed sweep to read tie lines from.
    :type sec: section
    :param count: How many steps to draw tie lines from. Zero or fewer draws
        none; a count at or above the number of steps carrying tie lines draws
        them all.
    :type count: int
    :return: The selected tie lines, in the sweep's own order.
    :rtype: list[tie_line]
    """
    lines = sec.tie_lines()
    if count <= 0 or not lines:
        return []

    values = sorted({line.value for line in lines})
    if len(values) <= count:
        return lines

    targets = np.linspace(values[0], values[-1], count)
    chosen = {min(values, key=lambda v: abs(v - target)) for target in targets}
    return [line for line in lines if line.value in chosen]


def section_figure(spec: SectionSpec, sec: section, *,
                   tie_lines: bool = False,
                   tie_line_count: int = TIE_LINES) -> drawing:
    """Build a T-X or P-X panel from a completed section sweep.

    Draws every :meth:`~model.solvers.section.section.boundaries` polyline,
    composition on the horizontal axis and the swept variable on the
    vertical -- matching the project's "A-B" naming convention (A vertical,
    B horizontal), under which ``parse("T-X")`` puts T on the sweep (vertical)
    axis and X on the composition (horizontal) one. Every edge is a two-phase
    coexistence boundary, so all are drawn in
    :data:`~plotting.drawing.Family.COINCIDENCE`.

    Every :meth:`~model.solvers.section.section.three_phase_lines` reaction is
    drawn as a horizontal segment from its lowest- to its highest-composition
    foot, in :data:`~plotting.drawing.Family.UNIVARIANT`: it is where the
    section cuts a three-phase univariant curve, and the field edges of the
    reaction end on it. Unlike tie lines these are always drawn, being field
    boundaries rather than an aid to reading one.

    With ``tie_lines`` set, each selected step's
    :meth:`~model.solvers.section.section.tie_lines` chords are drawn too, in
    :data:`~plotting.drawing.Family.TIE_LINE` and *before* the boundaries, so
    that a chord meeting an edge is overdrawn by it rather than the reverse.
    The chords need no extra solve: their feet are the same tangent
    compositions the boundaries are stitched from.

    :param spec: The section specification the sweep was run for.
    :type spec: SectionSpec
    :param sec: The completed sweep.
    :type sec: section
    :param tie_lines: Whether to draw the two-phase chords as well as the
        field edges.
    :type tie_lines: bool
    :param tie_line_count: How many of the sweep's steps contribute chords;
        see :func:`_tie_line_sample` and :data:`TIE_LINES`.
    :type tie_line_count: int
    :return: The renderer-neutral drawing. Every boundary is labelled with
        the two fields it separates (:func:`_boundary_label`), and
        :attr:`~plotting.drawing.drawing.samples` is scattered one point per
        stable stretch of every swept step (:func:`_field_samples`), so a
        cursor over a field's interior can be answered too.
    :rtype: drawing
    """
    curves: list[curve] = []

    if tie_lines:
        for line in _tie_line_sample(sec, tie_line_count):
            x = _display(spec.composition, np.array([line.X1, line.X2]))
            y = _display(spec.sweep, np.array([line.value, line.value]))
            curves.append(curve(x, y, Family.TIE_LINE))

    for edge in sec.boundaries():
        if len(edge) < 2:
            continue
        x = _display(spec.composition, np.array(edge.X))
        y = _display(spec.sweep, np.array(edge.value))
        curves.append(curve(x, y, Family.COINCIDENCE,
                            label=_boundary_label(sec.system, edge)))

    for line in sec.three_phase_lines():
        x = _display(spec.composition, np.array([line.X[0], line.X[2]]))
        y = _display(spec.sweep, np.array([line.value, line.value]))
        curves.append(curve(x, y, Family.UNIVARIANT,
                            label=_reaction_label(sec.system, line)))

    samples = _field_samples(spec, sec)
    return drawing(tuple(curves), spec.composition, spec.sweep, samples=samples)


def _runs(track: Track) -> Iterator[tuple[list[Point], bool]]:
    """Split a track into maximal runs of constant stability.

    A track's stability tag can change partway along it -- a univariant curve
    that runs on, metastably, through the invariant point that ends its
    stable stretch -- and a single drawn curve cannot be dashed over only
    part of its length, so the run is what gets drawn as one styled curve.

    :param track: The traced curve to split.
    :type track: Track
    :return: Consecutive ``(points, stable)`` runs covering the whole track,
        each with at least two points where the track itself has at least two.
    :rtype: Iterator[tuple[list[Point], bool]]
    """
    if not track.points:
        return
    start = 0
    current = track.stable[0]
    for i in range(1, len(track.points)):
        if track.stable[i] != current:
            yield track.points[start:i + 1], current
            start = i
            current = track.stable[i]
    yield track.points[start:], current


def map_trace_window(spec: MapSpec) -> tuple[tuple[float, float, float, float],
                                            tuple[float, float]]:
    """Build a curve tracer's window and resolution arguments from a map spec.

    The tracer functions (:func:`model.solvers.trace_univariants` and its
    siblings) take ``window=(P_min, T_min, P_max, T_max)`` and
    ``resolution=(dP, dT)`` -- P-first -- while :class:`MapSpec` fixes ``x``
    to the T axis and ``y`` to the P axis (T horizontal, P vertical), and its
    own ``resolution`` is ``(dT, dP)``, x-then-y. Reordering that by hand at
    each call site is exactly the kind of thing that gets transposed by
    accident, so it happens once, here.

    :param spec: The map specification to trace.
    :type spec: MapSpec
    :return: ``(window, resolution)`` in the tracer functions' own P-then-T
        argument order.
    :rtype: tuple[tuple[float, float, float, float], tuple[float, float]]
    """
    window = (spec.y.lo, spec.x.lo, spec.y.hi, spec.x.hi)
    resolution = (spec.resolution[1], spec.resolution[0])
    return window, resolution


def map_figure(spec: MapSpec, tracks: Mapping[str, Sequence[Track]], *,
              marker: tuple[float, float] | None = None) -> drawing:
    """Build the P-T panel from traced curve families.

    :param spec: The map specification; ``spec.families`` selects which of
        ``tracks`` to draw, and its axes fix T horizontal, P vertical.
    :type spec: MapSpec
    :param tracks: Traced curves keyed by family name -- "univariant",
        "coincidence", "critical" -- as returned by
        :func:`model.solvers.trace_univariants`,
        :func:`model.solvers.trace_coincidences` and
        :func:`model.solvers.trace_critical`.
    :type tracks: Mapping[str, Sequence[Track]]
    :param marker: The current ``(P, T)`` state point, in SI, or None to draw
        no marker.
    :type marker: Optional[tuple[float, float]]
    :return: The renderer-neutral drawing, with its marker (if any) already
        converted to display units and reordered to ``(x, y) = (T, P)``. Every
        curve is labelled with the phases its track represents
        (:func:`_track_label`) -- the pure coordinates of the P-T map carry
        no notion of a field's interior, so :attr:`~plotting.drawing.drawing.samples`
        stays empty; see that attribute's docstring.
    :rtype: drawing
    """
    curves: list[curve] = []
    for name in _FAMILY_ORDER:
        if name not in spec.families:
            continue
        family = _FAMILY_OF_TRACK[name]
        for track in tracks.get(name, ()):
            label = _track_label(track)
            for points, stable in _runs(track):
                if len(points) < 2:
                    continue
                T = _display(spec.x, np.array([p.T for p in points]))
                P = _display(spec.y, np.array([p.P for p in points]))
                curves.append(curve(T, P, family, dashed=not stable, label=label))

    if marker is None:
        return drawing(tuple(curves), spec.x, spec.y)

    P_marker, T_marker = marker
    T_disp = float(_display(spec.x, np.array([T_marker]))[0])
    P_disp = float(_display(spec.y, np.array([P_marker]))[0])
    return drawing(tuple(curves), spec.x, spec.y, marker=(T_disp, P_disp))
