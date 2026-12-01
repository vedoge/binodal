"""
The matplotlib renderer: a :class:`~plotting.drawing.drawing` drawn onto a
``Axes``, live in the Tkinter applet or standalone for static export.

Two public functions. :func:`draw` renders onto an existing ``Axes``, cleared
first, so the live applet can reuse one ``Figure``/``Axes`` pair for the
lifetime of each panel rather than building a new one -- and its own new
canvas widget -- on every redraw. :func:`figure` wraps it to build a
standalone ``Figure``, for :mod:`plotting.cli` and for tests.

Never imports ``matplotlib.pyplot``: that module carries global figure state
and its own event loop, which fights Tk's. A ``Figure`` is constructed
directly and, in the live applet, attached to a ``FigureCanvasTkAgg`` by the
caller (:mod:`app.panels`).

Journal style is applied explicitly on the artists inside :func:`draw`, not
through global ``matplotlib.rcParams`` mutation: ``ax.clear()`` re-reads
``rcParams`` on every redraw, so a global mutation styles only the first draw
and silently reverts on every one after it (see the module's own regression
test). ``rc_context`` is used only for the font-family default, and only
wrapped around the redraw it applies to.

Curve semantics and the colour table are not redefined here; they live once,
in :mod:`plotting.drawing`, and this module only converts a hex colour into
whatever matplotlib's own ``color=`` keyword expects -- which, for a
``#RRGGBB`` string, is nothing at all.
"""

from __future__ import annotations

import matplotlib
import numpy as np
# Registers the "3d" projection with matplotlib's Axes machinery; never
# referenced by name below (Axes3D objects arrive already built, from
# fig.add_subplot(projection="3d")), but the import's side effect is required
# before that call succeeds. See CLAUDE.md: mplot3d is bundled with the
# project's existing matplotlib dependency, so this introduces nothing new.
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from plotting.drawing import COLOUR, axis_label, drawing, drawing3d
from plotting.spec import Axis, pad_range

_LINEWIDTH = 1.0
"""Curve line width, in points -- thin, matching a journal figure."""

_LABEL_SIZE = 10
"""Point size for axis labels and the figure caption."""

_MARKER_SIZE = 6
"""Point size (diameter) of the state-point marker."""

_FONT_FAMILY = "serif"
"""Applied only through :func:`matplotlib.rc_context`, never globally; see
the module docstring."""


def _limits(axis: Axis, values: NDArray[np.float64]) -> tuple[float, float]:
    """Choose an axis's display-unit limits: fixed, or padded to the data.

    Finite values are selected with a boolean mask rather than
    ``np.nanmin``/``np.nanmax``: an empty or all-non-finite array raises
    ``RuntimeWarning: All-NaN slice encountered`` from those, which the
    project's ``filterwarnings = ["error::RuntimeWarning"]`` turns into a
    failure for a case that is not actually an error -- a figure with no
    curves yet, or one whose curves are all holes, still has axis limits.

    :param axis: The axis to size. Only :attr:`~plotting.spec.Axis.autoscale`
        axes are padded to data; every other axis keeps its own fixed range.
    :type axis: Axis
    :param values: Every drawn value along this axis, in display units. May
        be empty or contain non-finite entries.
    :type values: NDArray[np.float64]
    :return: ``(lo, hi)`` in display units.
    :rtype: tuple[float, float]
    """
    if not axis.autoscale:
        return axis.display_range()
    finite = values[np.isfinite(values)] if values.size else values
    if finite.size == 0:
        return axis.display_range()
    return pad_range(float(finite.min()), float(finite.max()))


def draw(d: drawing, ax: Axes) -> None:
    """Draw a drawing onto an existing ``Axes``, clearing it first.

    All four spines stay on, ticks point inward on all four sides, minor
    ticks are on, and there is no grid -- reproducing the boxed look of the
    project's earlier Wolfram-only figures. The panel is square
    (:meth:`~matplotlib.axes.Axes.set_box_aspect`), which is deliberate and
    documented on :class:`~plotting.drawing.drawing`'s Wolfram-backend
    counterpart (``ASPECT_RATIO`` in :mod:`plotting.backends.wolfram`): the
    applet's four panels sit in a 2x2 grid of equal square cells, and an
    automatic aspect on axes of very different magnitude -- pressure over
    four decades against temperature over one -- comes out grotesquely tall.

    An empty ``d.curves`` still draws the framed, empty box a figure with no
    stable boundaries should show, rather than raising.

    :param d: The drawing to render.
    :type d: drawing
    :param ax: The Axes to draw onto. Cleared before anything is drawn.
    :type ax: matplotlib.axes.Axes
    :return: None.
    :rtype: None
    """
    ax.clear()
    with matplotlib.rc_context({"font.family": _FONT_FAMILY}):
        for c in d.curves:
            ax.plot(c.x, c.y, color=COLOUR[c.family],
                    linestyle="--" if c.dashed else "-",
                    linewidth=_LINEWIDTH, solid_capstyle="round")

        ax.set_xscale(d.x_axis.scale)
        ax.set_yscale(d.y_axis.scale)

        x_values = (np.concatenate([c.x for c in d.curves]) if d.curves
                   else np.array([]))
        y_values = (np.concatenate([c.y for c in d.curves]) if d.curves
                   else np.array([]))
        ax.set_xlim(*_limits(d.x_axis, x_values))
        ax.set_ylim(*_limits(d.y_axis, y_values))

        ax.set_xlabel(axis_label(d.x_axis), fontsize=_LABEL_SIZE)
        ax.set_ylabel(axis_label(d.y_axis), fontsize=_LABEL_SIZE)

        for spine in ax.spines.values():
            spine.set_visible(True)
        ax.tick_params(direction="in", top=True, right=True, which="both")
        ax.minorticks_on()
        ax.grid(False)
        ax.set_box_aspect(1)

        if d.marker is not None:
            mx, my = d.marker
            ax.plot([mx], [my], marker="o", color="black",
                    markersize=_MARKER_SIZE, linestyle="none", zorder=10)

        ax.set_title(d.caption, fontsize=_LABEL_SIZE)


def figure(d: drawing, *, figsize: tuple[float, float] = (4.2, 4.2),
          dpi: float = 150.0) -> Figure:
    """Build a standalone ``Figure`` showing a drawing.

    Used by :mod:`plotting.cli` for static export and by this module's own
    tests; the live applet instead reuses one long-lived ``Figure``/``Axes``
    per panel through :func:`draw` directly (see :mod:`app.panels`).

    :param d: The drawing to render.
    :type d: drawing
    :param figsize: Figure size in inches, ``(width, height)``.
    :type figsize: tuple[float, float]
    :param dpi: Figure resolution, in dots per inch.
    :type dpi: float
    :return: The built figure, with one Axes already drawn.
    :rtype: matplotlib.figure.Figure
    """
    fig = Figure(figsize=figsize, dpi=dpi, layout="constrained")
    ax = fig.add_subplot(111)
    draw(d, ax)
    return fig


_SURFACE_ALPHA = 0.75
"""Opacity every phase and hull surface is drawn at.

Translucent rather than opaque, since the whole point of the free-energy
surface window is to compare several surfaces at once and an opaque one
hides whatever is behind it. ``mplot3d`` has no real depth compositing
between separate ``plot_surface`` artists (see :func:`draw3d`'s docstring),
so translucency is also what keeps an occluded surface visible at all from
most angles, rather than a rendering nicety.
"""

_STRIP_ALPHA = 0.9
"""Opacity a tangent strip is drawn at -- higher than a surface's, so the
equilibrium construction the strip actually represents reads as the more
solid object against the surfaces it connects."""

_RCOUNT = 201
"""Row/column count passed to every ``plot_surface`` call.

``plot_surface`` silently downsamples to 50x50 by default regardless of how
finely the underlying grid was sampled; passing this explicitly is what
makes :func:`~plotting.figures3d.potential_surface_figure`'s own resolution
choice actually reach the screen. Set to the largest default grid dimension
(:data:`plotting.figures3d._X_STEPS`), so no default surface is downsampled.
"""

_DRAG_RCOUNT = 51
"""Row/column count of the coarse copy of each surface shown while the view is
being dragged; see :class:`surface_lod`.

A rotation frame's cost scales with polygon count -- every polygon is
re-projected, depth-sorted and composited -- not with pixel count: halving the
DPI or dropping antialiasing changes it by under 10%, while 51 rows and columns
instead of :data:`_RCOUNT` cuts it about fourfold (roughly 170 ms to 45 ms for
five phase surfaces). That is the difference between a jerky and a smooth drag,
and at 51 rows the shape of each surface still reads correctly while moving.
"""


class surface_lod:
    """The fine and coarse copies of every surface a :func:`draw3d` call drew.

    The fine copy is the one a still view shows; the coarse one stands in for
    it while the user drags the view, and is otherwise hidden (a hidden
    ``mplot3d`` collection costs nothing per frame -- it is not even
    projected). Tangent strips have no coarse copy: each row is one tie line
    and none may be decimated away (see :func:`draw3d`), and their polygon
    count is small next to the surfaces'.

    Swapping is a visibility flip on existing artists, never a redraw from the
    record, so it keeps whatever view, zoom and limits the user has set.
    """

    def __init__(self, fine: list, coarse: list) -> None:
        """Wrap already-drawn artists, with the fine copy showing.

        :param fine: Full-resolution surface collections, initially visible.
        :type fine: list
        :param coarse: Their decimated counterparts, initially hidden.
        :type coarse: list
        """
        self._fine = fine
        self._coarse = coarse
        self._is_coarse = False

    def set_coarse(self, coarse: bool) -> bool:
        """Show the coarse copy (while dragging) or the fine one (at rest).

        Does not redraw the canvas; the caller does that, typically through
        ``draw_idle`` as the drag that prompted the swap already will.

        :param coarse: True to show the coarse copy, False for the fine one.
        :type coarse: bool
        :return: True if anything changed, so the caller knows whether a
            redraw is owed.
        :rtype: bool
        """
        if coarse == self._is_coarse:
            return False
        self._is_coarse = coarse
        for artist in self._fine:
            artist.set_visible(not coarse)
        for artist in self._coarse:
            artist.set_visible(coarse)
        return True


def draw3d(d: drawing3d, ax: Axes) -> surface_lod:
    """Draw a 3-D free-energy figure onto an existing 3-D ``Axes``, clearing it first.

    Draws every :class:`~plotting.drawing.surface` in :attr:`drawing3d.surfaces`
    and every :class:`~plotting.drawing.strip` in :attr:`drawing3d.strips` --
    nothing here decides which ones a viewer wants to see. A caller wanting a
    subset (the live free-energy-surface window's checkboxes) filters
    ``d.surfaces``/``d.strips`` before calling this, via ``dataclasses.replace``
    on the record, exactly as a checkbox toggle in the rest of the applet is a
    redraw rather than a re-solve.

    ``mplot3d`` composites separate ``plot_surface`` calls by the order they
    are drawn in, not by true per-pixel depth, so two overlapping
    surfaces can occlude each other wrongly from some viewing angles; this is
    a known limitation of the library, not a bug here, and is exactly why
    every surface and strip carries a :attr:`~plotting.drawing.surface.key`
    the checkboxes can use to remove whichever one is in the way instead.

    Each surface is also drawn a second time, decimated to
    :data:`_DRAG_RCOUNT` and hidden, for a live caller to swap in while the
    view is dragged (:class:`surface_lod`); a static export never shows it.

    :param d: The 3-D drawing to render.
    :type d: drawing3d
    :param ax: A 3-D Axes (``fig.add_subplot(projection="3d")``). Cleared
        before anything is drawn.
    :type ax: matplotlib.axes.Axes
    :return: The handle that swaps the surfaces between their fine and coarse
        copies.
    :rtype: surface_lod
    """
    ax.clear()
    fine, coarse = [], []
    with matplotlib.rc_context({"font.family": _FONT_FAMILY}):
        for s in d.surfaces:
            fine.append(ax.plot_surface(
                s.X, s.Y, s.Z, color=s.colour, alpha=_SURFACE_ALPHA,
                rcount=_RCOUNT, ccount=_RCOUNT, linewidth=0,
                antialiased=True, label=s.label, axlim_clip=True))
            low = ax.plot_surface(
                s.X, s.Y, s.Z, color=s.colour, alpha=_SURFACE_ALPHA,
                rcount=_DRAG_RCOUNT, ccount=_DRAG_RCOUNT, linewidth=0,
                antialiased=True, axlim_clip=True)
            low.set_visible(False)
            coarse.append(low)
        for st in d.strips:
            # Every row is one tie line, so none may be decimated away: with
            # fewer rows than the strip has, mplot3d draws a curved ruled
            # surface as a few flat panels that cut through the hull.
            ax.plot_surface(st.X, st.Y, st.Z, color=st.colour,
                            alpha=_STRIP_ALPHA, rcount=st.X.shape[0], ccount=2,
                            linewidth=0, antialiased=True, label=st.label,
                            axlim_clip=True)

        # mplot3d does not clip to the axes box on its own (axlim_clip above
        # does that), and autoscaled limits are fitted only to what survives
        # the clip; see drawing3d.framed.
        X, Y, Z = d.framed()
        ax.set_xlim(*_limits(d.x_axis, X))
        ax.set_ylim(*_limits(d.y_axis, Y))
        ax.set_zlim(*_limits(d.z_axis, Z))

        ax.set_xlabel(axis_label(d.x_axis), fontsize=_LABEL_SIZE)
        ax.set_ylabel(axis_label(d.y_axis), fontsize=_LABEL_SIZE)
        ax.set_zlabel(axis_label(d.z_axis), fontsize=_LABEL_SIZE)
        ax.set_title(d.caption, fontsize=_LABEL_SIZE)
    return surface_lod(fine, coarse)


def figure3d(d: drawing3d, *, figsize: tuple[float, float] = (6.0, 5.0),
            dpi: float = 150.0) -> Figure:
    """Build a standalone ``Figure`` showing a 3-D free-energy drawing.

    Used by :mod:`plotting.cli` for static export and by this module's own
    tests; the live applet's free-energy-surface window instead reuses one
    long-lived ``Figure``/``Axes`` pair through :func:`draw3d` directly, for
    the same reason :func:`figure` documents.

    :param d: The 3-D drawing to render.
    :type d: drawing3d
    :param figsize: Figure size in inches, ``(width, height)``.
    :type figsize: tuple[float, float]
    :param dpi: Figure resolution, in dots per inch.
    :type dpi: float
    :return: The built figure, with one 3-D Axes already drawn.
    :rtype: matplotlib.figure.Figure
    """
    fig = Figure(figsize=figsize, dpi=dpi, layout="constrained")
    ax = fig.add_subplot(111, projection="3d")
    draw3d(d, ax)
    return fig
