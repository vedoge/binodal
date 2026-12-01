"""
``binodal_app``: the control panel's controller.

Wires the four :class:`~app.panels.figure_panel` widgets, the
:class:`~app.controls.control_panel`, and the :class:`~app.worker.render_worker`
together. Every callback here only ever updates :class:`~app.state.example_state`,
submits a job, or displays a finished one -- it never touches the model
directly, which stays entirely inside :mod:`app.worker` and :mod:`plotting`.

Every job-building closure captures the values it needs as plain local
variables at the moment it is submitted (on the Tk thread), never by reading
a mutable attribute of :class:`~app.state.example_state` lazily when the
closure finally runs (on a render lane). A rapid second click can mutate
that state before the first click's jobs are drained, and a closure that read
the shared object late would then render a frame built from one click's
curves but another click's state point.

:meth:`~binodal_app._redraw_map` is the one deliberate exception: it reads
``state.tracks`` late, inside its own ``build``, precisely because that field
is *not* mutated by clicks the way ``state.P``/``state.T`` are -- it is
written exactly once per example, by :meth:`~binodal_app._retrace_map`'s own
job, asynchronously on the "tp" render lane. Capturing it early would instead
race with that write; see :meth:`~binodal_app._redraw_map`'s own docstring.
"""

from __future__ import annotations

import dataclasses
import logging
import queue
import tkinter as tk
from typing import Any, Optional

from app.controls import control_panel
from app.panels import figure_panel
from app.state import example_state
from app.surfaces import surface_window
from app.worker import render_worker
from app.editor import phase_editor
from model.examples import EXAMPLES, Example, ExampleKey
from model.solvers import (sweep_isobaric_section, sweep_isothermal_section,
                           trace_map)
from plotting import figures, figures3d
from plotting.spec import (BAR, DEFAULTS, MapSpec, PotentialSpec, SectionSpec,
                           Slice, example_window, parse)

logger = logging.getLogger(__name__)

_SECTION_STEPS = 121
"""Sweep resolution for the T-X and P-X panels; see plotting/cli.py."""

_POLL_MS = 30
"""How often the Tk thread checks for finished render jobs."""

_SURFACE_REPRESENTATIONS: dict[str, str] = {
    "G-X-T": "P", "G-X-P": "T", "F-V-X": "T",
}
"""Every representation the free-energy-surface window can show, mapped to
which intensive variable it holds fixed (and therefore which state-point
change makes a cached solve stale). "F-V-X" fixes T for the same reason
"G-X-P" does -- the tangent *plane* it builds sweeps pressure internally to
trace the family out (see :func:`~plotting.figures3d.helmholtz_surface_figure`),
never following ``state.P`` -- so both share the T entry; kept as two entries
rather than one for clarity at the call sites, and because a future
representation could easily fix something else."""


class binodal_app:
    """The assembled control panel.

    :ivar root: The Tk root window.
    """

    def __init__(self, root: tk.Tk) -> None:
        """Build every widget and start polling for render results.

        :param root: The Tk root window to build the panel into.
        :type root: tk.Tk
        """
        self.root = root
        root.title("Binodal")

        # Tk's own idea of the display's resolution, so panel text renders at
        # its true size on a hi-DPI display instead of being drawn small and
        # stretched. Aqua Tk has been observed to report 72 px/inch on a
        # Retina display while handling its own widget scaling separately;
        # logged here, on the record, rather than assumed.
        dpi = root.winfo_fpixels("1i")
        tk_scaling = root.tk.call("tk", "scaling")
        logger.info("Tk reports %.1f px/inch (tk scaling=%s)", dpi, tk_scaling)
        self._dpi = dpi

        self._worker = render_worker()
        self._state: Optional[example_state] = None
        self._surfaces: Optional[surface_window] = None
        self._surfaces_representation = "G-X-T"
        self._editor: Optional[phase_editor] = None
        self._spec: Optional[Example] = None

        body = tk.Frame(root)
        body.pack(fill="both", expand=True)

        self._controls = control_panel(
            body, example_numbers=list(EXAMPLES), on_example=self._on_example, on_toggle=self._on_toggle,
            on_reset=self._on_reset, on_open_surfaces=self._on_open_surfaces,
            on_edit_phases=self._on_edit_phases)
        self._controls.pack(side="left", fill="y")

        grid = tk.Frame(body)
        grid.pack(side="left", fill="both", expand=True)
        self._tp = figure_panel(grid, dpi=dpi, on_click=self._on_tp_click)
        self._gx = figure_panel(grid, dpi=dpi)
        self._tx = figure_panel(grid, dpi=dpi)
        self._px = figure_panel(grid, dpi=dpi)
        for widget, (row, column) in zip(
                (self._tp, self._gx, self._tx, self._px),
                ((0, 0), (0, 1), (1, 0), (1, 1))):
            widget.grid(row=row, column=column, sticky="nsew", padx=2, pady=2)
        for i in (0, 1):
            grid.grid_rowconfigure(i, weight=1)
            grid.grid_columnconfigure(i, weight=1)
        self._panels = {"tp": self._tp, "gx": self._gx,
                        "tx": self._tx, "px": self._px}

        root.protocol("WM_DELETE_WINDOW", self._on_close)
        # On macOS, Cmd-Q, the Dock's Quit and the application menu's Quit
        # reach Tk as ::tk::mac::Quit; left undefined, Tk then exits the
        # process from C, skipping both the handler above and Python's own
        # exit hooks, so the process pool's workers are never told to stop
        # and outlive the applet. Defining it routes every quit through the
        # same shutdown. Never invoked on other platforms.
        root.createcommand("::tk::mac::Quit", self._on_close)
        root.after(_POLL_MS, self._poll)

    def _on_close(self) -> None:
        """Shut the render worker's process pool down, then close the window.

        Without this the pool's worker processes are only reaped by the
        interpreter-exit hook ``concurrent.futures`` installs, which can lag the
        window disappearing; tearing it down here makes closing prompt and
        leaves nothing behind.

        :return: None.
        :rtype: None
        """
        if self._surfaces is not None and self._surfaces.winfo_exists():
            self._surfaces.destroy()
        if self._editor is not None and self._editor.winfo_exists():
            self._editor.destroy()
        self._worker.shutdown()
        self.root.destroy()

    # -- control callbacks -------------------------------------------------

    def _on_example(self, number: ExampleKey) -> None:
        """Load a worked example and redraw every panel.

        :param number: The example's key in :data:`~model.examples.EXAMPLES`.
        :type number: ExampleKey
        :return: None.
        :rtype: None
        """
        self._load(EXAMPLES[number])

    def _load(self, spec: Example) -> None:
        """Load a system specification and redraw every panel.

        The one path by which a system reaches the panels, whether it is a
        predefined example or one assembled in the phase editor.

        :param spec: The system specification to load.
        :type spec: Example
        :return: None.
        :rtype: None
        :raises ValueError: If the specification does not build (see
            :meth:`~model.examples.Example.build`); nothing is changed then.
        """
        system = spec.build()
        T_axis, P_axis, default_P, default_T = example_window(
            spec.T_range, spec.P_range, spec.state)
        state = example_state(
            number=spec.number, system=system, description=spec.description,
            P=default_P, T=default_T, default_P=default_P, default_T=default_T,
            T_axis=T_axis, P_axis=P_axis)
        self._state = state
        self._spec = spec

        self._controls.set_message(spec.description)
        self._controls.set_checkboxes(univariant=True, coincidence=True,
                                      critical=True, metastable=True,
                                      tie_lines=False)
        self._retrace_map(state)
        self._redraw_gx(state)
        self._resweep_tx(state)
        self._resweep_px(state)
        self._update_readout(state)
        self._resolve_surfaces(state)

    def _on_toggle(self, key: str, value: bool) -> None:
        """Flip one family/tangent flag and redraw only what it affects.

        :param key: Which flag changed: "univariant", "coincidence",
            "critical" (TP panel), "metastable" (GX panel) or "tie_lines"
            (TX and PX panels).
        :type key: str
        :param value: The flag's new state.
        :type value: bool
        :return: None.
        :rtype: None
        """
        state = self._state
        if state is None:
            return
        setattr(state, f"show_{key}", value)
        if key == "metastable":
            self._redraw_gx(state)
        elif key == "tie_lines":
            # Redraw, never resweep: the chords come out of the cached
            # sweep, so this toggle costs no solve.
            self._redraw_tx(state)
            self._redraw_px(state)
        else:
            self._redraw_map(state)

    def _on_reset(self) -> None:
        """Restore the current example's default state point.

        :return: None.
        :rtype: None
        """
        state = self._state
        if state is None:
            return
        state.reset()
        self._redraw_gx(state)
        self._resweep_tx(state)
        self._resweep_px(state)
        self._redraw_map(state)
        self._update_readout(state)
        self._resolve_surfaces(state)

    def _on_edit_phases(self) -> None:
        """Open the phase editor on the loaded system, or bring an open one forward.

        The editor starts from a copy of whatever is loaded -- Example 1 if
        nothing is yet -- so a custom system is usually a predefined example
        with a few parameters changed.

        :return: None.
        :rtype: None
        """
        if self._editor is not None and self._editor.winfo_exists():
            self._editor.lift()
            self._editor.focus_force()
            return
        self._editor = phase_editor(
            self.root, self._spec if self._spec is not None else EXAMPLES[1],
            on_apply=self._on_editor_apply, on_preview=self._on_editor_preview,
            on_close=self._on_editor_closed)

    def _on_editor_apply(self, spec: Example) -> None:
        """Load the system the phase editor assembled.

        :param spec: The edited system specification; already built once by
            the editor, so it is known to be valid.
        :type spec: Example
        :return: None.
        :rtype: None
        """
        self._load(spec)
        self._controls.set_example_label("Custom")

    def _on_editor_preview(self, spec: Example) -> None:
        """Redraw only the G-X panel for an edited, not yet applied, system.

        The cheap half of the editor's two-speed feedback: a slider drag
        reaches here, and only the G-X curve at the current state point is
        recomputed. The loaded system, its traced curves and its sections are
        left alone until Apply.

        :param spec: The edited system specification.
        :type spec: Example
        :return: None.
        :rtype: None
        """
        if self._state is None:
            return
        self._redraw_gx(self._state, system=spec.build())

    def _on_editor_closed(self) -> None:
        """Forget the phase editor once its window is closed.

        Redraws the G-X panel from the loaded system, so a preview left
        behind by an un-applied slider drag does not outlive the editor.

        :return: None.
        :rtype: None
        """
        self._editor = None
        if self._state is not None:
            self._redraw_gx(self._state)

    def _on_open_surfaces(self) -> None:
        """Open the free-energy-surface window, or bring an open one forward.

        Registers the window under the "fes" panel key only while it is open
        (see :meth:`_on_surfaces_closed`), so :meth:`_poll` never has to
        guess whether it exists, and solves for the current example the
        moment it is created -- there is nothing cached yet for a window that
        did not exist a moment ago.

        :return: None.
        :rtype: None
        """
        if self._surfaces is not None and self._surfaces.winfo_exists():
            self._surfaces.lift()
            self._surfaces.focus_force()
            return
        self._surfaces = surface_window(
            self.root, dpi=self._dpi, on_close=self._on_surfaces_closed,
            on_representation_change=self._on_surfaces_representation_change)
        self._panels["fes"] = self._surfaces
        if self._state is not None:
            self._resolve_surfaces(self._state)

    def _on_surfaces_representation_change(self, representation: str) -> None:
        """Switch which free-energy representation the window shows.

        :param representation: One of "G-X-T", "G-X-P" or "F-V-X" (see
            :data:`_SURFACE_REPRESENTATIONS`), as selected in the window's
            own dropdown.
        :type representation: str
        :return: None.
        :rtype: None
        """
        self._surfaces_representation = representation
        if self._state is not None:
            self._resolve_surfaces(self._state)

    def _on_surfaces_closed(self) -> None:
        """Drop the free-energy-surface window and stop routing jobs to it.

        :return: None.
        :rtype: None
        """
        self._panels.pop("fes", None)
        self._surfaces = None

    def _on_tp_click(self, T: float, P: float) -> None:
        """Move the current state point to a clicked location on the TP panel.

        :param T: Clicked temperature, in K (the TP panel's horizontal axis).
        :type T: float
        :param P: Clicked pressure, in Pa (the TP panel's vertical axis).
        :type P: float
        :return: None.
        :rtype: None
        """
        state = self._state
        if state is None:
            return
        P = min(max(P, state.P_axis.lo), state.P_axis.hi)
        T = min(max(T, state.T_axis.lo), state.T_axis.hi)
        P_changed, T_changed = P != state.P, T != state.T
        state.P, state.T = P, T

        self._redraw_gx(state)
        if P_changed:
            self._resweep_tx(state)
        if T_changed:
            self._resweep_px(state)
        if P_changed or T_changed:
            # Whether this is actually stale depends on which intensive
            # variable the current representation fixes -- _resolve_surfaces
            # itself decides that from state.fes_key, exactly as _redraw_tx
            # decides whether its own cached sweep is still good.
            self._resolve_surfaces(state)
        self._redraw_map(state)
        self._update_readout(state)

    # -- job submission ------------------------------------------------

    def _map_spec(self, state: example_state) -> MapSpec:
        """Build the P-T diagram spec for a state's current family toggles.

        :param state: The example state to read the toggles from.
        :type state: example_state
        :return: The map specification.
        :rtype: MapSpec
        """
        families = frozenset(
            name for name, shown in (
                ("univariant", state.show_univariant),
                ("coincidence", state.show_coincidence),
                ("critical", state.show_critical))
            if shown)
        T_axis, P_axis = state.T_axis, state.P_axis
        return MapSpec(x=T_axis, y=P_axis,
                       resolution=((T_axis.hi - T_axis.lo) / 400.0,
                                   (P_axis.hi - P_axis.lo) / 400.0),
                       families=families)

    def _retrace_map(self, state: example_state) -> None:
        """(Re)trace every P-T curve family for a newly loaded example.

        The only job that retraces: none of the three curve families depends
        on the current state point, only on the system, so a click or a
        checkbox toggle only ever needs :meth:`_redraw_map`.

        :param state: The example state to trace and cache into.
        :type state: example_state
        :return: None.
        :rtype: None
        """
        spec = self._map_spec(state)
        system = state.system
        window, resolution = figures.map_trace_window(spec)
        worker = self._worker

        def build():
            # Every curve family is traced in parallel across a process pool
            # (see :func:`model.solvers.trace_map`); the pool is the render
            # worker's own, so the build closure -- which already runs on a
            # render lane -- reaches it without a second one.
            tracks = trace_map(system, window, resolution,
                               executor=worker.map_pool())
            state.tracks = tracks
            return figures.map_figure(spec, tracks, marker=(state.P, state.T))

        self._worker.submit("tp", build)

    def _redraw_map(self, state: example_state) -> None:
        """Redraw the P-T panel from already-cached tracks.

        Deliberately reads ``state.tracks`` *inside* ``build`` rather than
        capturing it as a local at submit time. ``_retrace_map`` submits its
        own "tp" job first and writes ``state.tracks`` from inside that job's
        own ``build``, on the "tp" render lane; a redraw submitted shortly after
        (e.g. a click landing right after a new example loads) would
        otherwise snapshot ``state.tracks`` on the Tk thread before the
        still-in-flight retrace has had a chance to populate it, capturing
        the empty default and permanently showing no curves -- the retrace's
        own result, once it arrives, is then discarded by
        :meth:`~app.state.job_sequencer.is_stale` as superseded by this very
        job. Reading it late is safe specifically because a panel's render
        lane (:mod:`app.worker`) processes that panel's jobs strictly one at a
        time, in submission order, and both jobs are "tp" jobs: since
        this job is always submitted after ``_retrace_map``'s for the same
        state, its ``build`` cannot run until that one has already returned
        (or been dropped as stale by a *newer* retrace, in which case
        ``state.tracks`` is exactly what the newest completed trace left it
        as -- still the right answer, and never the pre-trace empty default).

        :param state: The example state to draw.
        :type state: example_state
        :return: None.
        :rtype: None
        """
        spec = self._map_spec(state)
        marker = (state.P, state.T)

        def build():
            return figures.map_figure(spec, state.tracks, marker=marker)

        self._worker.submit("tp", build)

    def _redraw_gx(self, state: example_state, system: Optional[Any] = None) -> None:
        """Redraw the G-X panel at the current state point.

        :param state: The example state to draw.
        :type state: example_state
        :param system: A system to draw in place of ``state.system`` -- the
            phase editor's un-applied preview -- or None for the loaded one.
        :type system: Optional[binary_system]
        :return: None.
        :rtype: None
        """
        if system is None:
            system = state.system
        P, T = state.P, state.T
        metastable = state.show_metastable
        spec = PotentialSpec(potential="G", axes=(DEFAULTS["X"],),
                             value=DEFAULTS["G"],
                             fixed=(Slice("P", P), Slice("T", T)))

        def build():
            return figures.potential_curve_figure(spec, system, metastable=metastable)

        self._worker.submit("gx", build)

    def _resweep_tx(self, state: example_state) -> None:
        """Resweep and redraw the T-X panel at the current fixed pressure.

        :param state: The example state to sweep and draw.
        :type state: example_state
        :return: None.
        :rtype: None
        """
        system, P = state.system, state.P
        tie_lines = state.show_tie_lines
        T_axis = state.T_axis
        spec = SectionSpec(sweep=T_axis, composition=DEFAULTS["X"],
                           fixed=Slice("P", P, unit=BAR))

        worker = self._worker

        def build():
            # The sweep's steps fan out across the process pool, so this runs
            # truly in parallel -- both within the sweep and alongside the
            # P-X sweep and surface solve a click also queues -- rather than
            # sharing one GIL with them.
            sec = sweep_isobaric_section(system, P, (T_axis.lo, T_axis.hi),
                                         _SECTION_STEPS, executor=worker.map_pool())
            state.tx_section, state.tx_section_P = sec, P
            return figures.section_figure(spec, sec, tie_lines=tie_lines)

        self._worker.submit("tx", build)

    def _redraw_tx(self, state: example_state) -> None:
        """Redraw the T-X panel from the already-cached sweep.

        Reads ``state.tx_section`` *inside* ``build``, for exactly the reason
        :meth:`_redraw_map` reads ``state.tracks`` late: the field is written
        by :meth:`_resweep_tx`'s own job on the "tx" render lane, and a lane
        runs its panel's jobs one at a time in submission order, so a redraw
        submitted after a resweep cannot observe the pre-sweep ``None``.

        Falls back to a resweep when the cached sweep is missing or was swept
        at a different pressure, so a toggle arriving before any sweep has
        completed still ends up drawing the right section rather than an
        empty panel.

        :param state: The example state to draw.
        :type state: example_state
        :return: None.
        :rtype: None
        """
        if state.tx_section is None or state.tx_section_P != state.P:
            self._resweep_tx(state)
            return

        tie_lines = state.show_tie_lines
        spec = SectionSpec(sweep=state.T_axis, composition=DEFAULTS["X"],
                           fixed=Slice("P", state.P, unit=BAR))

        def build():
            return figures.section_figure(spec, state.tx_section,
                                          tie_lines=tie_lines)

        self._worker.submit("tx", build)

    def _resweep_px(self, state: example_state) -> None:
        """Resweep and redraw the P-X panel at the current fixed temperature.

        :param state: The example state to sweep and draw.
        :type state: example_state
        :return: None.
        :rtype: None
        """
        system, T = state.system, state.T
        tie_lines = state.show_tie_lines
        P_axis = state.P_axis
        spec = SectionSpec(sweep=P_axis, composition=DEFAULTS["X"], fixed=Slice("T", T))

        worker = self._worker

        def build():
            # Fanned out for the same reason as _resweep_tx's sweep.
            sec = sweep_isothermal_section(system, T, (P_axis.lo, P_axis.hi),
                                           _SECTION_STEPS, executor=worker.map_pool())
            state.px_section, state.px_section_T = sec, T
            return figures.section_figure(spec, sec, tie_lines=tie_lines)

        self._worker.submit("px", build)

    def _redraw_px(self, state: example_state) -> None:
        """Redraw the P-X panel from the already-cached sweep.

        The P-X counterpart of :meth:`_redraw_tx`; see that method for why
        the cached sweep is read late and when it falls back to a resweep.

        :param state: The example state to draw.
        :type state: example_state
        :return: None.
        :rtype: None
        """
        if state.px_section is None or state.px_section_T != state.T:
            self._resweep_px(state)
            return

        tie_lines = state.show_tie_lines
        spec = SectionSpec(sweep=state.P_axis, composition=DEFAULTS["X"],
                           fixed=Slice("T", state.T))

        def build():
            return figures.section_figure(spec, state.px_section,
                                          tie_lines=tie_lines)

        self._worker.submit("px", build)

    def _surface_key(self, state: example_state) -> tuple[str, float]:
        """Identify what the currently selected free-energy surface depends on.

        :param state: The example state to read the fixed value from.
        :type state: example_state
        :return: ``(representation, fixed_value)``, comparable against
            :attr:`~app.state.example_state.fes_key` to decide staleness.
        :rtype: tuple[str, float]
        """
        representation = self._surfaces_representation
        fixed_var = _SURFACE_REPRESENTATIONS[representation]
        return representation, (state.P if fixed_var == "P" else state.T)

    def _surface_spec(self, state: example_state) -> PotentialSpec:
        """Build the spec for the currently selected free-energy representation.

        Built through :func:`~plotting.spec.parse` rather than by hand, so
        every axis, unit and range comes from the same defaults
        ``"G-X-T"``/``"G-X-P"``/``"F-V-X"`` already validate through
        elsewhere (:mod:`plotting.cli`, the tests); only the one fixed slice
        is overridden, to the current state point rather than ``parse``'s
        own default midpoint, and any T or P axis, to the example's own
        window.

        :param state: The example state to read the fixed value from.
        :type state: example_state
        :return: The specification to solve.
        :rtype: PotentialSpec
        """
        spec = parse(self._surfaces_representation)
        fixed = spec.fixed[0]
        value = state.P if fixed.var == "P" else state.T
        window = {"T": state.T_axis, "P": state.P_axis}
        axes = tuple(window.get(axis.var, axis) for axis in spec.axes)
        return dataclasses.replace(spec, axes=axes,
                                   fixed=(dataclasses.replace(fixed, value=value),))

    def _resolve_surfaces(self, state: example_state) -> None:
        """Solve (or reuse the cached) free-energy surface for the current example.

        A no-op when the window is not open: nothing has anywhere to display
        the result, and every caller of this method already runs unconditionally
        on state changes that may have nothing to do with the window's
        existence (see :meth:`_on_example`).

        Reuses ``state.fes_drawing`` when it was built for the same
        representation at the same fixed value the surface would use now
        (:meth:`_surface_key`), exactly :meth:`_redraw_tx`'s own cache check
        -- so reopening the window, or a state change irrelevant to the
        *current* representation (a T-only click while showing "G-X-T", say),
        costs nothing. This is one slot, not a cache per representation:
        switching from "G-X-T" to "F-V-X" and back always resolves twice,
        even though "G-X-T" was solved a moment ago, exactly as
        :meth:`_redraw_tx` itself falls back to a resweep once its own single
        cached sweep stops matching. A freshly loaded example's ``fes_key``
        starts at None, so its first resolve is always fresh too.

        :param state: The example state to solve and cache into.
        :type state: example_state
        :return: None.
        :rtype: None
        """
        if self._surfaces is None:
            return
        key = self._surface_key(state)
        if state.fes_drawing is not None and state.fes_key == key:
            self._surfaces.show(state.fes_drawing)
            return

        system = state.system
        spec = self._surface_spec(state)
        representation = self._surfaces_representation
        P_range = (state.P_axis.lo, state.P_axis.hi)

        worker = self._worker

        def build():
            # The slowest solve the applet runs; offloaded so it never holds
            # the GIL against the 2-D panels' lanes.
            if representation == "F-V-X":
                d = worker.offload(figures3d.helmholtz_surface_figure,
                                   spec, system, P_range=P_range)
            else:
                d = worker.offload(figures3d.potential_surface_figure, spec, system)
            state.fes_drawing, state.fes_key = d, key
            return d

        self._worker.submit("fes", build)

    def _update_readout(self, state: example_state) -> None:
        """Update the control panel's P, T, X value display.

        :param state: The example state to read.
        :type state: example_state
        :return: None.
        :rtype: None
        """
        P_bar = BAR.to_display(state.P)
        self._controls.set_readout(f"{P_bar:.4g} bar", f"{state.T:.4g} K", "")

    # -- polling ---------------------------------------------------------

    def _poll(self) -> None:
        """Display every render result that has finished since the last poll.

        ``self._panels`` no longer always holds every key a result can name:
        "fes" is registered only while the free-energy-surface window is
        open (:meth:`_on_open_surfaces`, :meth:`_on_surfaces_closed`), so a
        result for it that arrives after the user has closed the window is
        dropped here rather than looked up with ``[]``.

        :return: None.
        :rtype: None
        """
        while True:
            try:
                result = self._worker.results.get_nowait()
            except queue.Empty:
                break
            if self._worker.sequencer.is_stale(result.panel, result.seq):
                continue
            panel = self._panels.get(result.panel)
            if panel is None:
                continue
            if result.error is not None:
                panel.show_error(str(result.error))
            else:
                panel.show(result.drawing)
        self.root.after(_POLL_MS, self._poll)
