"""
The free-energy-surface window: a separate, synchronized Toplevel showing
every phase's own potential surface, the lower hull, and the ruled
tangent-line strips (:mod:`plotting.figures3d`), for the example currently
loaded in the main Binodal window.

Like :class:`~app.panels.figure_panel`, this window never draws anything
itself -- it only ever hands a :class:`~plotting.drawing.drawing3d`
:mod:`app.app` has already built to :func:`plotting.backends.mpl.draw3d`.
Its checkbox list toggles which surfaces and strips are visible by filtering
the *already-solved* record with :func:`dataclasses.replace`, never by
resolving anything: exactly the "redraw, never resweep" rule
:mod:`app.app` already applies to the T-X/P-X tie-lines toggle.

While the view is being dragged, each surface is shown at reduced mesh density
and restored on release (:class:`~plotting.backends.mpl.surface_lod`), since a
rotation frame's cost is set by polygon count.
"""

from __future__ import annotations

import dataclasses
import tkinter as tk
from tkinter import ttk
from typing import Callable, Hashable, Optional

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from plotting.backends.mpl import draw3d, surface_lod
from plotting.drawing import drawing3d

_DEFAULT_STRIPS_VISIBLE = False
"""Tangent strips start hidden, matching the main window's own
``show_tie_lines=False`` default for the same construction in 2-D."""

_REPRESENTATIONS: tuple[tuple[str, str], ...] = (
    ("G-X-T", "G vs X, T (fixed P)"),
    ("G-X-P", "G vs X, P (fixed T)"),
    ("F-V-X", "F vs V, X (fixed T) — tangent plane"),
)
"""Every representation the dropdown offers, as ``(key, label)`` -- the key
is what :meth:`surface_window`'s owner (:mod:`app.app`) and
:mod:`plotting.spec.parse` both understand; the label is what the user picks
from. Only "F-V-X" is a genuine tangent *plane*
(:func:`model.thermo.representation.tangency_valid`); see
:meth:`surface_window._rebuild_checklist` for where that distinction still
shows once a representation is chosen."""

_STRIP_GROUP_LABEL: dict[str, str] = {"F-V-X": "Tangent Plane"}
"""Per-representation override of the strip group's heading. Defaults to
"Tangent Strips" for every representation not listed -- see the
plotting.figures3d module docstring for why only "F-V-X" earns the other
name."""


class surface_window(tk.Toplevel):
    """A live free-energy-surface figure with a dynamic phase/strip checklist.

    :ivar on_close: Called with no arguments once the window has been
        destroyed, so the owner can drop its reference and stop routing
        render results to it.
    :ivar on_representation_change: Called with one of :data:`_REPRESENTATIONS`'
        keys when the user picks a different representation from the
        dropdown. The window does not solve anything itself -- this is how
        it asks its owner to.
    """

    def __init__(self, master: tk.Misc, *, dpi: float = 100.0,
                on_close: Optional[Callable[[], None]] = None,
                on_representation_change: Optional[Callable[[str], None]] = None
                ) -> None:
        """Build an empty window with no figure loaded yet.

        :param master: The main window, so this one is placed relative to it
            and closes if the application exits.
        :type master: tk.Misc
        :param dpi: Figure resolution; see :class:`~app.panels.figure_panel`.
        :type dpi: float
        :param on_close: Called once the window is destroyed.
        :type on_close: Optional[Callable[[], None]]
        :param on_representation_change: Called with the newly selected
            representation's key whenever the dropdown changes.
        :type on_representation_change: Optional[Callable[[str], None]]
        """
        super().__init__(master)
        self.title("Free Energy Surfaces")
        self.geometry("900x650")
        self.on_close = on_close
        self.on_representation_change = on_representation_change

        self._full: Optional[drawing3d] = None
        self._representation = _REPRESENTATIONS[0][0]
        self._surface_vars: dict[Hashable, tk.BooleanVar] = {}
        self._strip_vars: dict[Hashable, tk.BooleanVar] = {}

        body = tk.Frame(self)
        body.pack(fill="both", expand=True)

        sidebar = ttk.Frame(body, width=220)
        sidebar.pack(side="left", fill="y", padx=6, pady=6)
        sidebar.pack_propagate(False)

        ttk.Label(sidebar, text="Representation", font=("", 11, "bold")).pack(anchor="w")
        self._representation_var = tk.StringVar(value=_REPRESENTATIONS[0][1])
        representation_menu = ttk.Combobox(
            sidebar, textvariable=self._representation_var, state="readonly",
            values=[label for _, label in _REPRESENTATIONS])
        representation_menu.pack(fill="x", pady=(2, 10))
        representation_menu.bind("<<ComboboxSelected>>", self._handle_representation_selected)

        ttk.Label(sidebar, text="Surfaces", font=("", 11, "bold")).pack(anchor="w")
        self._surfaces_group = ttk.Frame(sidebar)
        self._surfaces_group.pack(fill="x", anchor="w", pady=(2, 8))
        self._strips_label = ttk.Label(sidebar, text="Tangent Strips",
                                       font=("", 11, "bold"))
        self._strips_group = ttk.Frame(sidebar)

        canvas_frame = tk.Frame(body)
        canvas_frame.pack(side="left", fill="both", expand=True)
        self._figure = Figure(figsize=(6.0, 5.0), dpi=dpi, layout="constrained")
        self._ax = self._figure.add_subplot(111, projection="3d")
        self._canvas = FigureCanvasTkAgg(self._figure, master=canvas_frame)
        self._canvas.get_tk_widget().pack(fill="both", expand=True)
        self._lod: Optional[surface_lod] = None
        self._dragging = False
        self._canvas.mpl_connect("button_press_event", self._handle_press)
        self._canvas.mpl_connect("motion_notify_event", self._handle_drag)
        self._canvas.mpl_connect("button_release_event", self._handle_release)

        self.protocol("WM_DELETE_WINDOW", self._handle_close)

    def _handle_representation_selected(self, event: tk.Event) -> None:
        """Dispatch ``on_representation_change`` for the newly picked label.

        :param event: The combobox selection event; unused beyond triggering
            this handler.
        :type event: tk.Event
        :return: None.
        :rtype: None
        """
        label = self._representation_var.get()
        self._representation = next(key for key, text in _REPRESENTATIONS
                                    if text == label)
        if self.on_representation_change is not None:
            self.on_representation_change(self._representation)

    def show(self, d: drawing3d) -> None:
        """Display a newly solved free-energy surface.

        Rebuilds the checkbox list from ``d``'s own surfaces and strips
        (:meth:`_rebuild_checklist`) and redraws with whatever visibility the
        rebuilt checkboxes default to.

        :param d: The freshly solved drawing.
        :type d: drawing3d
        :return: None.
        :rtype: None
        """
        if not self.winfo_exists():
            return
        self._full = d
        self._rebuild_checklist()
        self._redraw()

    def show_error(self, message: str) -> None:
        """Display a short text message instead of a figure.

        :param message: Text to display in place of the figure.
        :type message: str
        :return: None.
        :rtype: None
        """
        if not self.winfo_exists():
            return
        self._full = None
        for child in self._surfaces_group.winfo_children():
            child.destroy()
        for child in self._strips_group.winfo_children():
            child.destroy()
        self._surface_vars.clear()
        self._strip_vars.clear()
        self._strips_group.pack_forget()
        self._strips_label.pack_forget()
        self._lod = None
        self._ax.clear()
        self._ax.axis("off")
        self._ax.text2D(0.5, 0.5, message, ha="center", va="center", wrap=True,
                        transform=self._ax.transAxes)
        self._canvas.draw_idle()

    def _rebuild_checklist(self) -> None:
        """Replace every checkbox with one per surface and one per strip in ``self._full``.

        Checkboxes are keyed on each object's stable
        :attr:`~plotting.drawing.surface.key`/:attr:`~plotting.drawing.strip.key`
        (a phase index, ``"hull"``, or a sorted phase-index pair) rather than
        on its display label, since a phase's :attr:`~model.thermo.phase.phase.phase.name`
        defaults to ``""`` and two phases can legitimately share a name.

        :return: None.
        :rtype: None
        """
        for child in self._surfaces_group.winfo_children():
            child.destroy()
        for child in self._strips_group.winfo_children():
            child.destroy()
        self._surface_vars.clear()
        self._strip_vars.clear()

        if self._full is None:
            return

        for s in self._full.surfaces:
            var = tk.BooleanVar(value=True)
            self._surface_vars[s.key] = var
            ttk.Checkbutton(self._surfaces_group, text=s.label, variable=var,
                            command=self._redraw).pack(anchor="w")

        if self._full.strips:
            self._strips_label.configure(
                text=_STRIP_GROUP_LABEL.get(self._representation, "Tangent Strips"))
            self._strips_label.pack(anchor="w")
            self._strips_group.pack(fill="x", anchor="w", pady=(2, 8))
            for st in self._full.strips:
                var = tk.BooleanVar(value=_DEFAULT_STRIPS_VISIBLE)
                self._strip_vars[st.key] = var
                ttk.Checkbutton(self._strips_group, text=st.label, variable=var,
                                command=self._redraw).pack(anchor="w")
        else:
            self._strips_label.pack_forget()
            self._strips_group.pack_forget()

    def _redraw(self) -> None:
        """Redraw from the cached solve, filtered to what is checked.

        Never re-solves: it only ever calls ``dataclasses.replace`` on the
        already-built :class:`~plotting.drawing.drawing3d` and hands the
        result to :func:`~plotting.backends.mpl.draw3d`.

        :return: None.
        :rtype: None
        """
        if not self.winfo_exists() or self._full is None:
            return
        surfaces = tuple(s for s in self._full.surfaces
                         if self._surface_vars[s.key].get())
        strips = tuple(st for st in self._full.strips
                       if self._strip_vars[st.key].get())
        filtered = dataclasses.replace(self._full, surfaces=surfaces, strips=strips)
        self._lod = draw3d(filtered, self._ax)
        if self._dragging:
            self._lod.set_coarse(True)
        self._canvas.draw_idle()

    def _handle_press(self, event) -> None:
        """Note that a button went down over the figure, so a drag may follow.

        The coarse surfaces are not swapped in yet: a plain click that never
        moves would otherwise cost two redraws for nothing.

        :param event: The Matplotlib mouse event.
        :type event: matplotlib.backend_bases.MouseEvent
        :return: None.
        :rtype: None
        """
        self._dragging = event.inaxes is self._ax

    def _handle_drag(self, event) -> None:
        """Swap in the coarse surfaces once the view actually starts moving.

        ``mplot3d``'s own motion handler, connected when the Axes was built,
        has already requested a redraw for the new view; this only makes
        sure that redraw -- and every one after it until release -- draws the
        decimated copy (:class:`~plotting.backends.mpl.surface_lod`).

        :param event: The Matplotlib mouse event.
        :type event: matplotlib.backend_bases.MouseEvent
        :return: None.
        :rtype: None
        """
        if self._dragging and event.button is not None and self._lod is not None:
            self._lod.set_coarse(True)

    def _handle_release(self, event) -> None:
        """Restore the full-resolution surfaces once a drag ends.

        :param event: The Matplotlib mouse event.
        :type event: matplotlib.backend_bases.MouseEvent
        :return: None.
        :rtype: None
        """
        self._dragging = False
        if self._lod is not None and self._lod.set_coarse(False):
            self._canvas.draw_idle()

    def _handle_close(self) -> None:
        """Destroy the window and notify the owner.

        :return: None.
        :rtype: None
        """
        self.destroy()
        if self.on_close is not None:
            self.on_close()
