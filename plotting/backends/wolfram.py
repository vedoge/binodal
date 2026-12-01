"""
The Wolfram Language renderer: a :class:`~plotting.drawing.drawing` turned
into an *unevaluated* ``ListLinePlot``/``Show`` expression, for static
publication export via :mod:`plotting.kernel`.

Everything here builds unevaluated expressions -- that is what makes the look
testable: a colour or a frame option can be asserted on without a kernel
anywhere, and only export ever starts one. Curve semantics, the colour table,
and the axis-labelling convention are *not* redefined here; they live once, in
:mod:`plotting.drawing`, and this module only translates them into Wolfram
Language.

Three gotchas live here once, because each cost real time to find:

* ``Placed`` legend text defaults to **white**, and vanishes on a white page.
  :func:`label` sets the colour explicitly.
* ``Export`` without an explicit ``Background`` produces a *transparent* PNG,
  which reads as black on a dark surface. :meth:`plotting.kernel.Kernel.export`
  passes one.
* ``Plot3D`` defaults to a lit neutral surface rather than a height colormap,
  so :func:`surface_options` names a ``ColorFunction``.

``ImagePadding`` is an explicit constant rather than ``Automatic``, because
panels in a 2x2 grid align only if their plot rectangles are identical, which
``Automatic`` does not guarantee when their tick labels differ in width. (The
other historical reason for this constant -- inverting a click from pixels
back to data coordinates -- no longer applies: the live applet is
matplotlib-backed and reads ``event.xdata`` directly.)
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
from numpy.typing import NDArray

from plotting._optional import require_wolfram
from plotting.drawing import COLOUR, Family, axis_label, curve, drawing, drawing3d
from plotting.spec import Axis, pad_range

require_wolfram("plotting.backends.wolfram")

from wolframclient.language import wl  # noqa: E402
from wolframclient.language.expression import WLSymbol  # noqa: E402

WL_NONE = WLSymbol("None")
"""Wolfram Language's ``None`` symbol.

Not Python's ``None``, which ``wolframclient`` serialises to ``Null``. The two
are different symbols in Wolfram, and an option given ``Null`` where it expects
``None`` -- ``GridLines``, or a linear entry in ``ScalingFunctions`` -- is not
an error there, merely ignored, so the figure comes back subtly wrong with
nothing said about it.

Built as a bare symbol rather than as ``wl.Symbol("None")``, which serialises
to the *expression* ``Symbol["None"]``. That evaluates to the same thing, but
only once something evaluates it, so the bare form is the one that is still
correct inside a held expression.
"""

IMAGE_PADDING = ((60, 20), (50, 25))
"""Explicit plot-rectangle padding, as ``((left, right), (bottom, top))`` px.

Never ``Automatic``: two panels in the 2x2 grid align only if their plot
rectangles are identical, which ``Automatic`` does not guarantee when their
tick labels differ in width.
"""

IMAGE_SIZE = 420
"""Default rendered width of a single panel, in pixels."""

ASPECT_RATIO = 1
"""Height-to-width ratio of every 2-D panel.

Set explicitly, and square, for two reasons. The applet's four panels sit in
a 2x2 grid of equal square cells, so square panels reproduce it faithfully;
and, left to ``Automatic``, a figure whose two axes span very different
magnitudes -- pressure over four decades against temperature over one -- is
rendered in its true coordinate proportions and comes out grotesquely tall.
"""

LABEL_SIZE = 12
"""Default point size for axis and legend text."""


def _rgb(hex_colour: str) -> Any:
    """Convert a ``#RRGGBB`` hex colour into a Wolfram ``RGBColor``.

    :param hex_colour: Colour as ``#RRGGBB``.
    :type hex_colour: str
    :return: An ``RGBColor`` expression with components in ``[0, 1]``.
    :rtype: Any
    """
    r = int(hex_colour[1:3], 16) / 255.0
    g = int(hex_colour[3:5], 16) / 255.0
    b = int(hex_colour[5:7], 16) / 255.0
    return wl.RGBColor(r, g, b)


def directive(family: Family, thickness: float = 0.004,
              dashed: bool = False) -> Any:
    """Build the Wolfram directive that draws a curve of this family.

    :param family: Which family the curve belongs to.
    :type family: Family
    :param thickness: Line thickness, as a fraction of the image width.
    :type thickness: float
    :param dashed: Whether to dash the line, used for metastable stretches.
    :type dashed: bool
    :return: A ``Directive`` expression.
    :rtype: Any
    """
    parts = [_rgb(COLOUR[family]), wl.Thickness(thickness)]
    if dashed:
        parts.append(wl.Dashing(wl.List(0.02, 0.02)))
    return wl.Directive(*parts)


def label(text: str, size: int = LABEL_SIZE) -> Any:
    """Style a piece of text so it is legible on a white page.

    The colour is set explicitly because ``Placed`` legend text defaults to
    white, which is invisible on the background this project exports onto.

    :param text: The text to style.
    :type text: str
    :param size: Point size.
    :type size: int
    :return: A ``Style`` expression.
    :rtype: Any
    """
    return wl.Style(text, wl.Black, size)


def frame_options(x: Axis, y: Axis) -> list[Any]:
    """Build the framing options shared by every 2-D figure.

    A boxed frame with inward ticks and no grid, labelled in each axis's
    display unit. **This is the only place a range leaves SI**: the plot range
    is converted here, through :meth:`plotting.spec.Unit.to_display`, so no
    arithmetic anywhere else in the project ever sees bar.

    :param x: The horizontal axis.
    :type x: Axis
    :param y: The vertical axis.
    :type y: Axis
    :return: Options to splice into a ``Graphics`` or plotting function.
    :rtype: list[Any]
    """
    options = [
        wl.Rule(wl.Frame, True),
        wl.Rule(wl.FrameLabel, wl.List(axis_label(x), axis_label(y))),
        wl.Rule(wl.FrameTicksStyle, wl.Directive(wl.Black)),
        wl.Rule(wl.GridLines, WL_NONE),
        wl.Rule(wl.Axes, False),
        wl.Rule(wl.LabelStyle, wl.Directive(wl.Black, LABEL_SIZE)),
        wl.Rule(wl.ImagePadding, _wl_padding()),
        wl.Rule(wl.ImageSize, IMAGE_SIZE),
        wl.Rule(wl.AspectRatio, ASPECT_RATIO),
    ]

    if not (x.autoscale or y.autoscale):
        options.append(wl.Rule(wl.PlotRange,
                               wl.List(wl.List(*x.display_range()),
                                       wl.List(*y.display_range()))))
    else:
        options.append(wl.Rule(wl.PlotRange, wl.All))

    scaling = _scaling_functions(x, y)
    if scaling is not None:
        options.append(wl.Rule(wl.ScalingFunctions, scaling))
    return options


def surface_options(z: Axis) -> list[Any]:
    """Build the options shared by every 3-D surface.

    Names a height colormap explicitly: ``Plot3D`` otherwise renders a lit
    neutral surface, on which the shape this project cares about -- a shallow
    wrinkle on a steep sheet -- is invisible.

    :param z: The axis the surface's height carries.
    :type z: Axis
    :return: Options to splice into a ``ListPlot3D`` or ``Plot3D``.
    :rtype: list[Any]
    """
    return [
        wl.Rule(wl.ColorFunction,
                wl.ColorData("M10DefaultDensityGradient")),
        wl.Rule(wl.AxesLabel, wl.List("", "", axis_label(z))),
        wl.Rule(wl.LabelStyle, wl.Directive(wl.Black, LABEL_SIZE)),
        wl.Rule(wl.BoxRatios, wl.List(1.15, 1.5, 0.8)),
        wl.Rule(wl.Boxed, True),
        wl.Rule(wl.PlotRange, wl.All),
        wl.Rule(wl.ImageSize, 700),
    ]


def missing() -> Any:
    """The Wolfram value that leaves a hole in a surface.

    :return: A ``Missing[]`` expression.
    :rtype: Any
    """
    return wl.Missing()


def wl_numbers(a: NDArray[np.float64] | list[Any]) -> Any:
    """Convert an array to a native Wolfram list, holing out non-finite entries.

    Non-finite entries become ``Missing[]`` rather than ``Indeterminate``, so a
    surface opens up there instead of filling the gap with a spike. Built as a
    native nested list rather than formatted into source text, so the value
    travels as WXF and no precision is lost to a format string -- which is what
    the f-string matrix helpers in the prototypes did.

    :param a: Array or nested list of numbers.
    :type a: NDArray[np.float64] or list[Any]
    :return: A ``List`` expression with the same shape.
    :rtype: Any
    """
    array = np.asarray(a, dtype=float)
    if array.ndim == 0:
        value = float(array)
        return missing() if not np.isfinite(value) else value
    return wl.List(*(wl_numbers(row) for row in array))


def _wl_padding() -> Any:
    """Build the explicit ``ImagePadding`` expression.

    :return: A nested ``List`` matching :data:`IMAGE_PADDING`.
    :rtype: Any
    """
    (left, right), (bottom, top) = IMAGE_PADDING
    return wl.List(wl.List(left, right), wl.List(bottom, top))


def _scaling_functions(x: Axis, y: Axis) -> Optional[Any]:
    """Build ``ScalingFunctions`` when either axis is logarithmic.

    :param x: The horizontal axis.
    :type x: Axis
    :param y: The vertical axis.
    :type y: Axis
    :return: The option value, or None when both axes are linear.
    :rtype: Optional[Any]
    """
    if x.scale == "linear" and y.scale == "linear":
        return None
    return wl.List(*("Log" if axis.scale == "log" else WL_NONE
                     for axis in (x, y)))


def _dataset(x: NDArray[np.float64], y: NDArray[np.float64]) -> Any:
    """Build one Wolfram dataset from parallel coordinate arrays.

    :param x: Horizontal coordinates, already in display units.
    :type x: NDArray[np.float64]
    :param y: Vertical coordinates, already in display units.
    :type y: NDArray[np.float64]
    :return: A native ``List`` of ``{x, y}`` points.
    :rtype: Any
    """
    return wl_numbers(np.column_stack([x, y]))


def _scaling_rule(x_axis: Axis, y_axis: Axis) -> Optional[Any]:
    """Build the ``ScalingFunctions`` rule matching two axes, or None.

    An overlay drawn onto a framed plot -- a state-point marker -- must be
    transformed by the same scaling as the base plot, or its point lands in
    linear coordinates on a logarithmic axis.

    :param x_axis: The horizontal axis.
    :type x_axis: Axis
    :param y_axis: The vertical axis.
    :type y_axis: Axis
    :return: A ``ScalingFunctions`` rule, or None when both axes are linear.
    :rtype: Optional[Any]
    """
    if x_axis.scale == "linear" and y_axis.scale == "linear":
        return None
    return wl.Rule(wl.ScalingFunctions,
                   wl.List(*("Log" if axis.scale == "log" else WL_NONE
                             for axis in (x_axis, y_axis))))


def _point_marker(x: float, y: float, scaling: Optional[Any]) -> Any:
    """Build a styled marker for a single (x, y) point, already in display units.

    :param x: Horizontal coordinate, in display units.
    :type x: float
    :param y: Vertical coordinate, in display units.
    :type y: float
    :param scaling: The ``ScalingFunctions`` rule the base plot was drawn
        with, so the point is transformed onto the same axes, or None.
    :type scaling: Optional[Any]
    :return: A ``ListPlot`` expression showing one large black point.
    :rtype: Any
    """
    args = [wl.List(wl.List(x, y)),
            wl.Rule(wl.PlotStyle, wl.Directive(wl.Black, wl.PointSize(0.02)))]
    if scaling is not None:
        args.append(scaling)
    return wl.ListPlot(*args)


def render(d: drawing) -> Any:
    """Turn a renderer-neutral drawing into an unevaluated Wolfram expression.

    One ``ListLinePlot`` over a list of datasets, not a ``Show`` over many:
    the frame options -- and above all ``ScalingFunctions`` with its
    ``PlotRange`` in original coordinates -- take effect only when the
    plotting function that reads the data also owns them. Applied instead at
    the ``Show`` level over pre-built plots, ``ScalingFunctions`` is read in
    scaled coordinates and silently fails to transform the data, so a
    logarithmic axis comes back linear.

    An empty ``d.curves`` still draws the framed, empty box a figure with no
    stable boundaries should show, rather than raising. A marker, when
    present, is drawn as a second ``ListPlot`` layered on with ``Show``, using
    the same ``ScalingFunctions`` as the base plot.

    :param d: The drawing to render.
    :type d: drawing
    :return: A ``ListLinePlot`` expression, or a ``Show`` of one with a marker.
    :rtype: Any
    """
    options = list(frame_options(d.x_axis, d.y_axis))
    if d.caption:
        options.append(wl.Rule(wl.PlotLabel, label(d.caption)))

    if not d.curves:
        base = wl.ListLinePlot(wl.List(), *options)
    else:
        data = wl.List(*(_dataset(c.x, c.y) for c in d.curves))
        styles = wl.List(*(directive(c.family, dashed=c.dashed) for c in d.curves))
        base = wl.ListLinePlot(data, wl.Rule(wl.PlotStyle, styles), *options)

    if d.marker is None:
        return base

    x, y = d.marker
    scaling = _scaling_rule(d.x_axis, d.y_axis)
    return wl.Show(base, _point_marker(x, y, scaling))


_SURFACE_OPACITY = 0.75
"""Opacity a phase or hull surface is drawn at; see
:data:`plotting.backends.mpl._SURFACE_ALPHA` for why translucent rather than
opaque -- the two backends agree on this so a figure looks the same shape
either way it is rendered."""

_STRIP_OPACITY = 0.9
"""Opacity a tangent strip is drawn at; the Wolfram counterpart of
:data:`plotting.backends.mpl._STRIP_ALPHA`."""

_BOX_RATIOS = wl.List(1.15, 1.5, 0.8)
"""Shared box proportions for a 3-D scene; matches :func:`surface_options`."""


def _quad_mesh(X: NDArray[np.float64], Y: NDArray[np.float64],
               Z: NDArray[np.float64]) -> tuple[list[tuple[float, float, float]],
                                                 list[list[int]]]:
    """Build the vertex list and quad-face index list of a structured grid.

    Built as an explicit mesh -- a Wolfram ``GraphicsComplex`` of ``Polygon``
    quads -- rather than handed to ``ListPlot3D`` as a point cloud for it to
    triangulate. ``ListPlot3D`` decides connectivity from ``(x, y)``
    proximity alone, which is only right for a surface whose grid is
    axis-aligned; a :class:`~plotting.drawing.strip` is not one -- each row's
    two feet are wherever the common tangent for that row happens to land,
    which can shift a long way between adjacent rows -- so triangulating by
    proximity can join the wrong corners. An explicit quad mesh is correct
    for both shapes and is used uniformly so one code path serves each.

    A vertex where ``Z`` is not finite (:data:`~plotting.spec.MASK`'s
    convention for a row the solve could not reach) is still emitted, with its
    height fabricated as ``0.0``, but every face touching it is dropped: a
    dropped face leaves a hole exactly where a hole belongs, and the
    unreferenced vertex cannot then corrupt a bounding box computed from the
    faces actually drawn.

    :param X: Grid X coordinates, shape ``(ny, nx)``.
    :type X: NDArray[np.float64]
    :param Y: Grid Y coordinates, same shape.
    :type Y: NDArray[np.float64]
    :param Z: Grid heights, same shape; non-finite entries mark holes.
    :type Z: NDArray[np.float64]
    :return: ``(vertices, faces)``, with faces as 1-based indices into
        ``vertices`` in ``GraphicsComplex`` convention.
    :rtype: tuple[list[tuple[float, float, float]], list[list[int]]]
    """
    ny, nx = Z.shape
    finite = np.isfinite(Z)
    vertex_index = np.arange(ny * nx, dtype=int).reshape(ny, nx) + 1

    vertices: list[tuple[float, float, float]] = []
    for r in range(ny):
        for c in range(nx):
            z = float(Z[r, c]) if finite[r, c] else 0.0
            vertices.append((float(X[r, c]), float(Y[r, c]), z))

    faces: list[list[int]] = []
    for r in range(ny - 1):
        for c in range(nx - 1):
            if not (finite[r, c] and finite[r, c + 1]
                    and finite[r + 1, c] and finite[r + 1, c + 1]):
                continue
            faces.append([int(vertex_index[r, c]), int(vertex_index[r, c + 1]),
                          int(vertex_index[r + 1, c + 1]), int(vertex_index[r + 1, c])])
    return vertices, faces


def graphics_complex(X: NDArray[np.float64], Y: NDArray[np.float64],
                     Z: NDArray[np.float64], colour: str,
                     opacity: float) -> Optional[Any]:
    """Build one flat-shaded quad mesh as a Wolfram ``GraphicsComplex``.

    :param X: Grid X coordinates, shape ``(ny, nx)``, already in display units.
    :type X: NDArray[np.float64]
    :param Y: Grid Y coordinates, same shape.
    :type Y: NDArray[np.float64]
    :param Z: Grid heights, same shape; non-finite entries mark holes (see
        :func:`_quad_mesh`).
    :type Z: NDArray[np.float64]
    :param colour: Hex colour, ``#RRGGBB``.
    :type colour: str
    :param opacity: Opacity in [0, 1].
    :type opacity: float
    :return: A ``GraphicsComplex`` primitive, or None if the grid has no
        complete quad to draw (every corner touches a hole).
    :rtype: Optional[Any]
    """
    vertices, faces = _quad_mesh(np.asarray(X, dtype=float),
                                 np.asarray(Y, dtype=float),
                                 np.asarray(Z, dtype=float))
    if not faces:
        return None
    points = wl.List(*(wl.List(*v) for v in vertices))
    polygon = wl.Polygon(wl.List(*(wl.List(*f) for f in faces)))
    style = wl.Directive(_rgb(colour), wl.Opacity(opacity), wl.EdgeForm(WL_NONE))
    return wl.GraphicsComplex(points, wl.List(style, polygon))


def _plot_range3d(d: drawing3d) -> Any:
    """Build a 3-D scene's ``PlotRange``: each fixed axis's window, or a fit to what is visible.

    An explicit ``PlotRange`` clips ``Graphics3D`` primitives at the box, so a
    fixed axis keeps its own range even when a surface runs past it -- the
    Helmholtz hull's low-pressure vapour feet sit far beyond the ``V`` window
    (see :meth:`plotting.drawing.drawing3d.framed`). An autoscaled axis is
    padded to the points inside every fixed window, never to ``All``, which
    would size it to the clipped-away part as well.

    :param d: The 3-D drawing whose range is chosen.
    :type d: drawing3d
    :return: A ``{{x_lo, x_hi}, {y_lo, y_hi}, {z_lo, z_hi}}`` expression,
        with ``All`` for an autoscaled axis that has no visible point.
    :rtype: Any
    """
    ranges = []
    for axis, values in zip((d.x_axis, d.y_axis, d.z_axis), d.framed()):
        if not axis.autoscale:
            ranges.append(wl.List(*axis.display_range()))
        elif values.size:
            ranges.append(wl.List(*pad_range(float(values.min()), float(values.max()))))
        else:
            ranges.append(wl.All)
    return wl.List(*ranges)


def render_surface(d: drawing3d) -> Any:
    """Turn a renderer-neutral 3-D drawing into an unevaluated ``Graphics3D`` expression.

    Every :class:`~plotting.drawing.surface` and
    :class:`~plotting.drawing.strip` in ``d`` is drawn -- as for
    :func:`render`, deciding which ones a viewer wants to see is a caller's
    job (filter ``d.surfaces``/``d.strips`` with ``dataclasses.replace``
    before calling this), not this function's.

    Each surface and strip is its own flat-coloured
    :func:`GraphicsComplex <graphics_complex>` rather than a single
    height-coloured ``Plot3D``/``ListPlot3D``: the colour here identifies
    *which object* is being looked at (a phase, the hull, a coexistence), not
    its height, which is exactly the same design choice
    :mod:`plotting.backends.mpl`'s ``draw3d`` makes and for the same reason --
    several surfaces are meant to be compared at once. :func:`surface_options`
    is therefore not reused as-is: its ``ColorFunction`` is for a single
    height-mapped surface, which is a different figure from this one.

    :param d: The 3-D drawing to render.
    :type d: drawing3d
    :return: A ``Graphics3D`` expression.
    :rtype: Any
    """
    primitives = []
    for s in d.surfaces:
        gc = graphics_complex(s.X, s.Y, s.Z, s.colour, _SURFACE_OPACITY)
        if gc is not None:
            primitives.append(gc)
    for st in d.strips:
        gc = graphics_complex(st.X, st.Y, st.Z, st.colour, _STRIP_OPACITY)
        if gc is not None:
            primitives.append(gc)

    options = [
        wl.Rule(wl.AxesLabel, wl.List(axis_label(d.x_axis), axis_label(d.y_axis),
                                      axis_label(d.z_axis))),
        wl.Rule(wl.LabelStyle, wl.Directive(wl.Black, LABEL_SIZE)),
        wl.Rule(wl.BoxRatios, _BOX_RATIOS),
        wl.Rule(wl.Boxed, True),
        wl.Rule(wl.PlotRange, _plot_range3d(d)),
        wl.Rule(wl.ImageSize, 700),
    ]
    if d.caption:
        options.append(wl.Rule(wl.PlotLabel, label(d.caption)))

    return wl.Graphics3D(wl.List(*primitives), *options)
