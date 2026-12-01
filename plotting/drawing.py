"""
The neutral layer both renderers draw from.

Two renderers exist -- :mod:`plotting.backends.mpl` for the live applet and
:mod:`plotting.backends.wolfram` for static publication export -- and this
module is what keeps them from becoming two independent implementations of
the same figure. :mod:`plotting.figures` builds a :class:`drawing` from a
:class:`~plotting.spec.DiagramSpec` and model output, without ever importing
a renderer; each backend then only *translates* it into its own drawing
calls.

This is also where CLAUDE.md's "styling lives in exactly one module" rule is
kept: the curve semantics (:class:`Family`), the colour table (:data:`COLOUR`)
and the axis-labelling convention (:func:`axis_label`) are each defined
exactly once, here. A backend converts :data:`COLOUR`'s hex strings into
whatever its own drawing calls need -- a matplotlib colour, or a Wolfram
``RGBColor`` -- but never invents a colour or a label of its own.

**Both a curve's and a drawing's coordinate arrays are already in display
units.** The conversion out of SI happens once, in :mod:`plotting.figures`,
via its ``_display`` helper -- this module does no unit arithmetic and
imports nothing but NumPy and :mod:`plotting.spec`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Hashable, Optional

import numpy as np
from numpy.typing import NDArray

from plotting.spec import Axis


class Family(Enum):
    """A family of curve, which fixes its colour across every figure.

    :cvar UNIVARIANT: Three-phase boundary curves.
    :cvar COINCIDENCE: Two-phase boundary curves.
    :cvar CRITICAL: Solvus critical curves.
    :cvar TANGENT: A stable common tangent.
    :cvar TIE_LINE: A two-phase chord across a section's field, drawn
        lighter than the field edges it spans so that the boundaries stay
        the figure's primary structure.
    :cvar METASTABLE: Anything the hull walk found but did not select.
    :cvar PHASE: A phase's own Gibbs energy curve.
    :cvar STABLE: The stretch of a curve that lies on the lower envelope.
    """

    UNIVARIANT = "univariant"
    COINCIDENCE = "coincidence"
    CRITICAL = "critical"
    TANGENT = "tangent"
    TIE_LINE = "tie_line"
    METASTABLE = "metastable"
    PHASE = "phase"
    STABLE = "stable"


COLOUR: dict[Family, str] = {
    Family.UNIVARIANT: "#C1392B",
    Family.COINCIDENCE: "#2C5AA0",
    Family.CRITICAL: "#8E44AD",
    Family.TANGENT: "#2C5AA0",
    Family.TIE_LINE: "#9DB4D6",
    Family.METASTABLE: "#9E9E9E",
    Family.PHASE: "#1A1A1A",
    Family.STABLE: "#C1392B",
}
"""Canonical colour per curve family, as hex strings -- the single source of
truth a backend converts, never redefines.

Preserves the Java applet's colour *semantics* (red univariant, blue
coincidence, purple critical, grey metastable, black phase) while desaturating
for print. :data:`Family.METASTABLE` is deliberately darker than the applet's
own near-invisible ``GrayLevel[0.8]``, which reads as blank on screen and
vanishes in print.

:data:`Family.TIE_LINE` is a lightened :data:`Family.COINCIDENCE`, not a
new hue: a tie line *is* the coexistence its field edges bound, so it reads
as the same structure held back rather than as a fourth kind of curve.
It cannot simply reuse :data:`Family.TANGENT`, which shares
:data:`Family.COINCIDENCE`'s exact colour and would leave the chords
indistinguishable from the boundaries they span.
"""


def axis_label(axis: Axis) -> str:
    """Build an axis label naming the variable and its display unit.

    :param axis: The axis to label.
    :type axis: Axis
    :return: Something like "P (bar)", or just the variable where the unit is
        dimensionless.
    :rtype: str
    """
    if axis.label is not None:
        return axis.label
    symbol = axis.display_unit.symbol
    return f"{axis.var} ({symbol})" if symbol else axis.var


@dataclass(frozen=True, slots=True, eq=False)
class curve:
    """One styled line, already in display units.

    :ivar x: Horizontal coordinates, in the drawing's x-axis display unit.
    :ivar y: Vertical coordinates, in the drawing's y-axis display unit.
    :ivar family: Which :class:`Family` this curve belongs to, fixing its
        colour.
    :ivar dashed: Whether the curve is drawn dashed, used for metastable
        stretches.
    :ivar label: The stable phase assemblage this curve represents -- a
        univariant reaction's three phases, or the fields a boundary
        separates -- or empty when the curve carries no such label (a
        phase's own G curve, a tangent, a tie line). A backend that supports
        hover text uses this directly; it names phases, never coordinates,
        so it needs no unit conversion.

    ``eq``/``hash`` are suppressed: the default dataclass equality would
    compare ``x``/``y`` as NumPy arrays, which raises rather than answering
    true or false.
    """

    x: NDArray[np.float64]
    y: NDArray[np.float64]
    family: Family
    dashed: bool = False
    label: str = ""


@dataclass(frozen=True, slots=True)
class sample:
    """One point where the stable phase assemblage is known.

    A :class:`drawing`'s curves only label the boundaries between fields;
    this is what lets a cursor sitting inside a field, away from any curve,
    still be answered -- nearest-neighbour lookup against a dense-enough
    scattering of these gives the assemblage stable at that point without a
    fresh solve. :func:`~plotting.figures.section_figure` samples one of
    these per stable stretch of every swept step, which is already computed
    and sitting in the section it draws from.

    :ivar x: Horizontal coordinate, in the drawing's x-axis display unit.
    :ivar y: Vertical coordinate, in the drawing's y-axis display unit.
    :ivar label: The stable phase assemblage's name at this point.
    """

    x: float
    y: float
    label: str


@dataclass(frozen=True, slots=True, eq=False)
class drawing:
    """A complete, renderer-neutral figure.

    :ivar curves: Every styled line to draw.
    :ivar x_axis: The horizontal axis, carried along so a backend can read
        its ``scale``, ``autoscale``, ``display_range()`` and
        ``display_unit.symbol`` -- never to do arithmetic on SI values, which
        have already left this record.
    :ivar y_axis: The vertical axis, same contract as :attr:`x_axis`.
    :ivar caption: Figure caption/title text, or empty for none.
    :ivar marker: A single ``(x, y)`` point to mark, already in display
        units and in ``(x, y)`` order matching the axes, or None to draw no
        marker.
    :ivar samples: Points scattered across the figure's fields where the
        stable phase assemblage is known, used to answer a cursor hovering
        away from any drawn curve -- see :class:`sample`. Empty where a
        figure has no such notion of a field's interior (the P-T map: a
        point there has no stable assemblage until a composition is also
        fixed).

    ``eq``/``hash`` are suppressed for the same reason as :class:`curve`.
    """

    curves: tuple[curve, ...]
    x_axis: Axis
    y_axis: Axis
    caption: str = ""
    marker: Optional[tuple[float, float]] = None
    samples: tuple[sample, ...] = ()


PHASE_COLOURS: tuple[str, ...] = (
    "#1B9E77", "#D95F02", "#7570B3", "#E7298A",
    "#66A61E", "#E6AB02", "#A6761D", "#666666",
)
"""Qualitative palette distinguishing phases on a free-energy surface.

Not part of :data:`COLOUR`: that table fixes the colour of a curve *family*
(univariant, coincidence, ...), which is the same meaning on every 2-D figure.
A phase has no such fixed meaning across figures -- phase 0 in one example is
unrelated to phase 0 in another -- so its colour only needs to be distinct
*within* one figure, which a cycled qualitative palette gives cheaply. Drawn
from ColorBrewer's ``Dark2``, chosen for being distinguishable in both screen
and print reproduction and, unlike ``COLOUR``, having no meaning to preserve
from the Java applet.
"""


def phase_colour(index: int) -> str:
    """Return the colour a phase surface is drawn in, by its system index.

    :param index: The phase's index into its :class:`~model.thermo.system.binary_system`.
    :type index: int
    :return: A colour from :data:`PHASE_COLOURS`, cycling if there are more
        phases than colours.
    :rtype: str
    """
    return PHASE_COLOURS[index % len(PHASE_COLOURS)]


@dataclass(frozen=True, slots=True, eq=False)
class surface:
    """One height field over a rectangular composition/intensive-variable grid.

    Used for a single phase's own potential surface, sampled everywhere it is
    defined, and for the lower-hull surface built by stacking the ordinary 1-D
    common-tangent construction (:mod:`model.solvers.stable_sequence`) across
    the grid's second axis. Both are surfaces in the same sense a
    :class:`curve` is a line: a shape to draw, with no claim here about
    whether the shape is a thermodynamic equilibrium.

    :ivar X: Composition at each grid point, shape ``(ny, nx)``, already in
        display units.
    :ivar Y: The second axis's value at each grid point, same shape.
    :ivar Z: The potential's value at each grid point, same shape. ``NaN``
        marks a point the underlying solve could not reach (see
        :data:`~plotting.spec.MASK`).
    :ivar label: Legend text, e.g. a phase name or "Lower hull".
    :ivar colour: Hex colour this surface is drawn in.
    :ivar key: A hashable identity a caller can filter surfaces by -- a phase's
        system index, or the string ``"hull"`` -- distinct from :attr:`label`,
        which is free text and not guaranteed unique (an unnamed phase's label
        falls back to its index, but two phases can share a name).

    ``eq``/``hash`` are suppressed for the same reason as :class:`curve`: the
    default dataclass equality would compare ``X``/``Y``/``Z`` as NumPy
    arrays, which raises rather than answering true or false.
    """

    X: NDArray[np.float64]
    Y: NDArray[np.float64]
    Z: NDArray[np.float64]
    label: str
    colour: str
    key: Hashable


@dataclass(frozen=True, slots=True, eq=False)
class strip:
    """A ruled strip stacking one pair of phases' common-tangent *line* across a grid.

    **Not a tangent plane.** A tangent plane exists only where
    :func:`model.thermo.representation.tangency_valid` is true, which for a
    grid of composition against an intensive variable (temperature or
    pressure) it never is -- see that function's own table, and
    :mod:`plotting.figures3d`'s module docstring. What this actually holds is
    the ordinary 1-D common tangent *line* the G-X panel already draws,
    evaluated at each of several values of the second axis and ruled together
    into a strip for the 3-D figure; each row is independently a genuine
    equilibrium construction; the surface between rows is drawn for legibility
    and does not itself claim any additional physics.

    :ivar X: The two feet's composition at each row, shape ``(n, 2)``, low
        foot first, already in display units.
    :ivar Y: The second axis's value at each row, shape ``(n,)``.
    :ivar Z: The potential's value at each foot, shape ``(n, 2)``, parallel to
        :attr:`X`.
    :ivar label: Legend text naming the two coexisting phases.
    :ivar colour: Hex colour this strip is drawn in.
    :ivar key: A hashable identity a caller can filter strips by -- the sorted
        pair of system indices of the two phases the strip connects (repeated
        for a self-tangent bridging one phase's own miscibility gap).

    ``eq``/``hash`` are suppressed for the same reason as :class:`curve`.
    """

    X: NDArray[np.float64]
    Y: NDArray[np.float64]
    Z: NDArray[np.float64]
    label: str
    colour: str
    key: Hashable


@dataclass(frozen=True, slots=True, eq=False)
class drawing3d:
    """A complete, renderer-neutral 3-D figure: surfaces and tangent-line strips.

    The 3-D counterpart of :class:`drawing`: :mod:`plotting.figures3d` builds
    one from a two-axis :class:`~plotting.spec.PotentialSpec` and model
    output, and :mod:`plotting.backends.mpl` and
    :mod:`plotting.backends.wolfram` each translate it into their own drawing
    calls, exactly as for :class:`drawing`.

    Every :class:`surface` and :class:`strip` here is independently
    selectable by its ``key`` -- that is what lets a caller (the live
    applet's free-energy-surface window) filter this record down to whatever
    the user's checkboxes currently ask for without recomputing anything.

    :ivar surfaces: Every surface available to draw -- one per phase, plus the
        lower hull.
    :ivar strips: Every tangent-line strip available to draw, one per
        coexisting phase pair that appears anywhere on the grid.
    :ivar x_axis: The composition axis.
    :ivar y_axis: The second axis -- temperature or pressure.
    :ivar z_axis: The potential axis.
    :ivar caption: Figure caption/title text, or empty for none.

    ``eq``/``hash`` are suppressed for the same reason as :class:`curve`.
    """

    surfaces: tuple[surface, ...]
    strips: tuple[strip, ...]
    x_axis: Axis
    y_axis: Axis
    z_axis: Axis
    caption: str = ""

    def framed(self) -> tuple[NDArray[np.float64], NDArray[np.float64],
                              NDArray[np.float64]]:
        """Gather every drawn point that lies inside the figure's fixed axis windows.

        A surface's points need not all fall inside its frame: the
        Helmholtz hull and tangent planes of
        :func:`plotting.figures3d.helmholtz_surface_figure` are swept over
        pressure, so a low-pressure vapour foot sits at a volume far beyond
        the fixed ``V`` window. Every backend clips those away, so an
        autoscaled axis must be fitted only to what survives the clip --
        otherwise it is sized to a sheet nobody can see. A point is kept when
        all three coordinates are finite and each lies within its axis's
        :meth:`~plotting.spec.Axis.display_range`, for every axis that is not
        :attr:`~plotting.spec.Axis.autoscale`.

        :return: ``(X, Y, Z)``, flat arrays in display units, of equal length
            (possibly zero).
        :rtype: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        """
        meshes = [*self.surfaces, *self.strips]
        if not meshes:
            empty = np.array([], dtype=float)
            return empty, empty, empty
        coords = [np.concatenate([np.asarray(getattr(m, attr), dtype=float).ravel()
                                  for m in meshes])
                  for attr in ("X", "Y", "Z")]
        keep = np.all([np.isfinite(c) for c in coords], axis=0)
        for axis, values in zip((self.x_axis, self.y_axis, self.z_axis), coords):
            if not axis.autoscale:
                lo, hi = sorted(axis.display_range())
                keep &= (values >= lo) & (values <= hi)
        X, Y, Z = (c[keep] for c in coords)
        return X, Y, Z
