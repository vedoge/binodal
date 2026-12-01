"""
One panel of the 2x2 grid: a live matplotlib canvas showing the latest render.

``app`` never draws a curve -- :class:`figure_panel` only ever hands a
:class:`~plotting.drawing.drawing` a :class:`~app.worker.render_worker` has
already built to :func:`plotting.backends.mpl.draw` -- but unlike the old
image-panel design, the canvas is real: a click's pixel position is inverted
back into data coordinates by matplotlib itself (``event.xdata``/``ydata``),
log-correct, with no separate coordinate-inversion module to keep in sync.

One ``Figure``/``Axes``/``FigureCanvasTkAgg`` triple is built once and reused
for the panel's lifetime; a redraw clears and redraws the same ``Axes``
rather than building a new ``Figure``, which would churn the Tk widget tree.

Every panel also answers a hovering cursor with a stable-phase-name tooltip,
purely from the :class:`~plotting.drawing.drawing` it was last handed:
:attr:`~plotting.drawing.curve.label` names a univariant or a field edge, and
:attr:`~plotting.drawing.drawing.samples` names a field's interior -- see
:meth:`figure_panel._nearest_label`. No model access happens here; the labels
were already computed where the drawing was built
(:mod:`plotting.figures`), so this module only ever does pixel-distance
lookup and hit-testing, matching the "plotting computes, app presents"
boundary the rest of the project keeps.
"""

from __future__ import annotations

import tkinter as tk
from typing import Callable, Optional

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.text import Annotation

from plotting.backends.mpl import draw
from plotting.drawing import drawing

_HOVER_RADIUS_PX = 8.0
"""How close the cursor must sit to a labelled curve, in screen pixels, to
pick its label over the nearest field sample. Measured in pixels rather than
data units because a panel's two axes can carry wildly different scales (or
a log one), so a fixed data-space tolerance would not mean the same thing on
both."""


class figure_panel(tk.Frame):
    """A single figure panel: a live matplotlib canvas, optionally clickable.

    :ivar on_click: Called with the clicked point in data coordinates -- in
        the order ``(x_axis value, y_axis value)``, both in SI -- or None if
        this panel does not respond to clicks.
    """

    def __init__(self, master: tk.Misc, *, dpi: float = 100.0,
                on_click: Optional[Callable[[float, float], None]] = None) -> None:
        """Build an empty panel.

        :param master: Parent widget.
        :type master: tk.Misc
        :param dpi: Figure resolution. The caller measures this from the Tk
            root (``root.winfo_fpixels("1i")``) so panel text is rendered at
            its true size on a hi-DPI display rather than rasterised small
            and stretched -- see :func:`app.app.binodal_app.__init__`.
        :type dpi: float
        :param on_click: Called with the clicked point's data coordinates, in
            SI, or None to leave this panel unresponsive to clicks.
        :type on_click: Optional[Callable[[float, float], None]]
        """
        super().__init__(master)
        self.on_click = on_click
        self._drawing: Optional[drawing] = None
        self._tooltip: Optional[Annotation] = None

        self._figure = Figure(figsize=(4.2, 4.2), dpi=dpi, layout="constrained")
        self._ax = self._figure.add_subplot(111)
        self._canvas = FigureCanvasTkAgg(self._figure, master=self)
        self._canvas.get_tk_widget().pack(fill="both", expand=True)
        if on_click is not None:
            self._canvas.mpl_connect("button_press_event", self._handle_click)
        self._canvas.mpl_connect("motion_notify_event", self._handle_motion)

    def show(self, d: drawing) -> None:
        """Draw a newly built drawing and refresh the canvas.

        :param d: The drawing to display.
        :type d: drawing
        :return: None.
        :rtype: None
        """
        draw(d, self._ax)
        self._drawing = d
        # draw() clears the Axes, which removes any previous tooltip
        # annotation along with the curves it belonged to; dropping the
        # reference here (rather than in _handle_motion) means a stray
        # motion event arriving mid-redraw never touches a detached artist.
        self._tooltip = None
        self._canvas.draw_idle()

    def show_error(self, message: str) -> None:
        """Display a short text message instead of a figure.

        Used when a render job fails -- a tangent solve that did not
        converge at some state point, say -- so the panel says why it is
        blank rather than silently keeping a stale figure up.

        Clears :attr:`_drawing` as well as the axes: after an error, the
        Axes still exists with whatever default limits Matplotlib gives an
        empty one, and a click landing on it would otherwise silently invert
        to a meaningless data point rather than being ignored (see
        :meth:`_handle_click`).

        :param message: Text to display in place of the figure.
        :type message: str
        :return: None.
        :rtype: None
        """
        self._drawing = None
        self._ax.clear()
        self._ax.axis("off")
        self._ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True,
                      transform=self._ax.transAxes)
        self._tooltip = None
        self._canvas.draw_idle()

    def _handle_click(self, event) -> None:
        """Convert a click into SI data coordinates and dispatch it.

        Guarded on :attr:`_drawing` rather than just ``event.inaxes``: a
        cleared, error-showing Axes still has *an* Axes with default 0-1
        limits, so a click on it would otherwise convert to a plausible-
        looking but meaningless point instead of being ignored.

        :param event: The Matplotlib mouse event, in data coordinates
            already (``event.xdata``/``event.ydata``), display units.
        :type event: matplotlib.backend_bases.MouseEvent
        :return: None.
        :rtype: None
        """
        if (self.on_click is None or self._drawing is None
                or event.inaxes is None
                or event.xdata is None or event.ydata is None):
            return
        d = self._drawing
        self.on_click(d.x_axis.display_unit.to_si(event.xdata),
                     d.y_axis.display_unit.to_si(event.ydata))

    def _handle_motion(self, event) -> None:
        """Show or hide the stable-phase tooltip as the cursor moves.

        Guarded on :attr:`_drawing` for the same reason as
        :meth:`_handle_click`: an error-showing Axes still exists and still
        raises motion events.

        :param event: The Matplotlib mouse event, carrying both data
            coordinates (``event.xdata``/``event.ydata``) and screen pixel
            coordinates (``event.x``/``event.y``).
        :type event: matplotlib.backend_bases.MouseEvent
        :return: None.
        :rtype: None
        """
        if (self._drawing is None or event.inaxes is not self._ax
                or event.x is None or event.y is None):
            self._hide_tooltip()
            return
        label = self._nearest_label(event)
        if label is None:
            self._hide_tooltip()
            return
        tooltip = self._tooltip
        if tooltip is None:
            tooltip = self._ax.annotate(
                "", xy=(0, 0), xytext=(12, 12), textcoords="offset points",
                fontsize=8, zorder=20,
                bbox=dict(boxstyle="round", fc="lightyellow", ec="grey", alpha=0.9))
            self._tooltip = tooltip
        tooltip.xy = (event.xdata, event.ydata)
        if tooltip.get_text() == label and tooltip.get_visible():
            return
        tooltip.set_text(label)
        tooltip.set_visible(True)
        self._canvas.draw_idle()

    def _hide_tooltip(self) -> None:
        """Hide the tooltip annotation if one is currently showing.

        :return: None.
        :rtype: None
        """
        if self._tooltip is not None and self._tooltip.get_visible():
            self._tooltip.set_visible(False)
            self._canvas.draw_idle()

    def _nearest_label(self, event) -> Optional[str]:
        """Find the stable-phase label nearest the cursor, if any.

        A curve's own label wins within :data:`_HOVER_RADIUS_PX` of it --
        that is what lets a univariant or a field edge be named precisely,
        rather than by whatever field sample happens to be closest. Away
        from every labelled curve, the nearest
        :class:`~plotting.drawing.sample` answers instead, which is what
        lets a field's interior be named without a fresh solve; see
        :class:`~plotting.drawing.sample`'s own docstring. Distances are
        measured in screen pixels (via ``transData``), not data units, so a
        panel with very differently scaled axes -- or a logarithmic one --
        still picks the visually nearest feature.

        :param event: The Matplotlib mouse event, already known to carry
            pixel coordinates inside this panel's Axes.
        :type event: matplotlib.backend_bases.MouseEvent
        :return: The label to show, or None if nothing is close enough.
        :rtype: Optional[str]
        """
        d = self._drawing
        transform = self._ax.transData.transform
        cursor = np.array([event.x, event.y])

        best_curve_label: Optional[str] = None
        best_curve_dist = _HOVER_RADIUS_PX
        for c in d.curves:
            if not c.label:
                continue
            points = transform(np.column_stack((c.x, c.y)))
            dist = np.min(np.hypot(*(points - cursor).T))
            if dist < best_curve_dist:
                best_curve_dist = float(dist)
                best_curve_label = c.label
        if best_curve_label is not None:
            return best_curve_label

        if not d.samples:
            return None
        sample_points = transform(np.array([[s.x, s.y] for s in d.samples]))
        dist = np.hypot(*(sample_points - cursor).T)
        return d.samples[int(np.argmin(dist))].label
