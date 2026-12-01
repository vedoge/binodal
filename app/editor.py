"""
The phase editor: assemble a custom system, tune its parameters, and load it.

A :class:`phase_editor` edits a list of phase *specifications*
(:class:`~model.examples.PhaseSpec`, :class:`~model.examples.OneFluidPhaseSpec`)
and a P-T window, never a built phase: the specifications are frozen
dataclasses, so every edit replaces one with :func:`dataclasses.replace`, and
the result is handed to the controller as an :class:`~model.examples.Example`
-- the same object a predefined example is -- to load through the same path.

Feedback runs at two speeds, because the two halves of a redraw cost very
different amounts. Dragging a slider asks the controller to redraw only the
G-X panel for the edited system (``on_preview``), which is a single curve
evaluation. **Apply** rebuilds the whole system and redraws all four panels
(``on_apply``), including the P-T trace, which can take several seconds. Typed
edits are committed as soon as they parse, and previewed the same way.

Units follow the rest of the applet's presentation layer: the window is shown
in K and bar, and each phase's parameters in the units its specification
class documents -- applet (Berman) units for a regular solution, SI for a
one-fluid mixture -- since those are the units the literature quotes them in.
"""

from __future__ import annotations

import dataclasses
import re
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Any, Callable, Optional

from model.example_io import load_example, save_example
from model.examples import (EXAMPLES, AnyPhaseSpec, Example, OneFluidPhaseSpec,
                            PhaseSpec, can_share_a_system)
from model.thermo.eos.van_der_waals import VanDerWaals
from plotting.spec import BAR, DEFAULTS

_PREVIEW_DELAY_MS = 120
"""How long a burst of slider or typing events must pause before a G-X
preview is requested, so a drag queues one render rather than dozens."""

_ERROR_BG = "#f6c9c9"
"""Background of an entry whose text does not parse."""

type field = tuple[str, str, str]
"""One editable parameter: ``(label, path, unit)``. The path addresses the
value inside a specification: a dataclass field name, optionally followed by
a nested field (``c1.H0``) and a tuple index (``c1.k[2]``)."""


def _component_fields(side: str, where: str) -> list[field]:
    """The editable parameters of one Berman-style endmember of a regular solution.

    :param side: ``"c1"`` or ``"c2"``.
    :param where: Which end of the composition axis it sits at, for the label.
    :return: The endmember's fields, labelled with ``where``.
    """
    tag = f" [{where}]"
    return ([("H0" + tag, f"{side}.H0", "J/mol"), ("S0" + tag, f"{side}.S0", "J/(mol K)")]
            + [(f"k{i}" + tag, f"{side}.k[{i}]", "") for i in range(4)]
            + [("V0" + tag, f"{side}.v[0]", "J/bar")]
            + [(f"v{i}" + tag, f"{side}.v[{i}]", "") for i in range(1, 5)])


_FIELDS: dict[type, list[field]] = {
    PhaseSpec: ([("Name", "name", ""), ("W", "w", "J/mol"), ("dW/dP", "dw_dP", "J/bar")]
                + _component_fields("c1", "X = 0") + _component_fields("c2", "X = 1")),
    OneFluidPhaseSpec: [
        ("Name", "name", ""),
        ("a1 [X = 1]", "a1", "Pa m^6/mol^2"), ("b1 [X = 1]", "b1", "m^3/mol"),
        ("a2 [X = 0]", "a2", "Pa m^6/mol^2"), ("b2 [X = 0]", "b2", "m^3/mol"),
        ("k12", "k12", ""),
    ],
}
"""Every parameter the form shows, per specification class, in display order.
(A one-fluid phase's ``root`` is a choice rather than a number, and has its
own dropdown.)"""

_SLIDERS: dict[type, list[tuple[str, str, Callable[[float], tuple[float, float]]]]] = {
    PhaseSpec: [
        ("W", "w", lambda v: (v - max(abs(v), 2.0e4), v + max(abs(v), 2.0e4))),
        ("H0 [X = 0]", "c1.H0", lambda v: (v - 2.0e4, v + 2.0e4)),
        ("H0 [X = 1]", "c2.H0", lambda v: (v - 2.0e4, v + 2.0e4)),
    ],
    OneFluidPhaseSpec: [
        ("k12", "k12", lambda v: (min(v, 0.0) - 0.2, max(v, 0.0) + 0.2)),
    ],
}
"""The key scalars each model gets a slider for, and the range each slider
spans around the value it starts at. Ranges are fixed when a phase is
selected, so a drag moves relative to where it started. The enthalpy sliders
shift one endmember's Gibbs curve up or down; W and k12 are the interaction
parameters that open and close gaps."""

_ROOTS = ("stable", "vapour")
"""The volume roots a one-fluid phase can be evaluated on; see
:attr:`~model.thermo.phase.vdw_one_fluid_phase.vdw_one_fluid_phase.root`."""

_PATH = re.compile(r"^(\w+)(?:\.(\w+))?(?:\[(\d+)\])?$")


def get_field(spec: AnyPhaseSpec, path: str) -> Any:
    """Read one parameter out of a phase specification.

    :param spec: The specification.
    :param path: Where the parameter lives; see :data:`field`.
    :return: The parameter's value.
    :raises ValueError: If the path is malformed.
    """
    match = _PATH.match(path)
    if match is None:
        raise ValueError(f"Malformed parameter path {path!r}.")
    outer, inner, index = match.groups()
    value = getattr(spec, outer)
    if inner is not None:
        value = getattr(value, inner)
    if index is not None:
        value = value[int(index)]
    return value


def set_field(spec: AnyPhaseSpec, path: str, value: Any) -> AnyPhaseSpec:
    """Return a copy of a phase specification with one parameter replaced.

    :param spec: The specification.
    :param path: Where the parameter lives; see :data:`field`.
    :param value: Its new value.
    :return: The new specification; ``spec`` itself is unchanged (frozen).
    :raises ValueError: If the path is malformed.
    """
    match = _PATH.match(path)
    if match is None:
        raise ValueError(f"Malformed parameter path {path!r}.")
    outer, inner, index = match.groups()

    def replaced(obj: Any, name: str) -> Any:
        if index is None:
            return dataclasses.replace(obj, **{name: value})
        items = list(getattr(obj, name))
        items[int(index)] = value
        return dataclasses.replace(obj, **{name: tuple(items)})

    if inner is None:
        return replaced(spec, outer)
    return dataclasses.replace(spec, **{outer: replaced(getattr(spec, outer), inner)})


def _template(kind: type) -> AnyPhaseSpec:
    """A starting point for a newly added phase of a model.

    :param kind: :class:`PhaseSpec` or :class:`OneFluidPhaseSpec`.
    :return: The first phase of the predefined example that uses that model,
        renamed, so it starts from parameters known to build.
    """
    source = EXAMPLES[1].phases[0] if kind is PhaseSpec else EXAMPLES[11].phases[0]
    return dataclasses.replace(source, name="New phase")


class phase_editor(tk.Toplevel):
    """A window for assembling and tuning a custom system.

    :ivar phases: The phase specifications as currently edited.
    """

    def __init__(self, master: tk.Misc, spec: Example, *,
                 on_apply: Callable[[Example], None],
                 on_preview: Callable[[Example], None],
                 on_close: Callable[[], None]) -> None:
        """Open the editor on a copy of a system.

        :param master: The window this one belongs to.
        :param spec: The system to start from.
        :param on_apply: Called with the edited system when Apply is pressed
            and it builds.
        :param on_preview: Called with the edited system whenever a slider or
            a committed edit changes it, for a G-X-only redraw.
        :param on_close: Called once the window has been closed.
        """
        super().__init__(master)
        self.title("Phase Editor")
        self._on_apply = on_apply
        self._on_preview = on_preview
        self._on_close = on_close
        self._origin = spec
        self._preview_job: Optional[str] = None
        self._suspend = False
        self.phases: list[AnyPhaseSpec] = []
        self._selected = 0
        self._field_vars: dict[str, tk.StringVar] = {}
        self._field_entries: dict[str, tk.Entry] = {}
        self._slider_vars: dict[str, tk.DoubleVar] = {}

        self._build_window_group()
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=8, pady=4)
        self._build_phase_list(body)
        self._form = ttk.Frame(body)
        self._form.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self._build_footer()

        self._load_spec(spec)
        self.protocol("WM_DELETE_WINDOW", self._handle_close)

    # -- layout ----------------------------------------------------------

    def _build_window_group(self) -> None:
        """Assemble the P-T window entries, in K and bar."""
        group = ttk.LabelFrame(self, text="Window")
        group.pack(fill="x", padx=8, pady=4)
        self._window_vars = {key: tk.StringVar() for key in ("T_lo", "T_hi", "P_lo", "P_hi")}
        for column, (key, label) in enumerate((("T_lo", "T min (K)"), ("T_hi", "T max (K)"),
                                               ("P_lo", "P min (bar)"), ("P_hi", "P max (bar)"))):
            ttk.Label(group, text=label).grid(row=0, column=2 * column, padx=(8, 2), pady=4)
            ttk.Entry(group, textvariable=self._window_vars[key], width=10).grid(
                row=0, column=2 * column + 1, pady=4)

    def _build_phase_list(self, body: ttk.Frame) -> None:
        """Assemble the phase list and the buttons that change it."""
        column = ttk.Frame(body)
        column.pack(side="left", fill="y")
        self._listbox = tk.Listbox(column, height=10, exportselection=False, width=24)
        self._listbox.pack(fill="y", expand=True)
        self._listbox.bind("<<ListboxSelect>>", self._handle_select)

        add = ttk.Menubutton(column, text="Add phase")
        menu = tk.Menu(add, tearoff=False)
        menu.add_command(label="Regular solution",
                         command=lambda: self.add_phase(PhaseSpec))
        menu.add_command(label="vdW one-fluid",
                         command=lambda: self.add_phase(OneFluidPhaseSpec))
        add["menu"] = menu
        add.pack(fill="x", pady=(4, 0))
        for text, command in (("Duplicate", self.duplicate_phase),
                              ("Remove", self.remove_phase),
                              ("Move up", lambda: self.move_phase(-1)),
                              ("Move down", lambda: self.move_phase(+1))):
            ttk.Button(column, text=text, command=command).pack(fill="x")

    def _build_footer(self) -> None:
        """Assemble the status line and the Save/Load/Revert/Apply buttons."""
        self._status = tk.StringVar()
        self._status_label = ttk.Label(self, textvariable=self._status,
                                       wraplength=640, foreground="black")
        self._status_label.pack(fill="x", padx=8, pady=(4, 0))
        buttons = ttk.Frame(self)
        buttons.pack(fill="x", padx=8, pady=8)
        ttk.Button(buttons, text="Save...", command=self._handle_save).pack(side="left")
        ttk.Button(buttons, text="Load...", command=self._handle_load).pack(side="left", padx=4)
        ttk.Button(buttons, text="Apply", command=self.apply).pack(side="right")
        ttk.Button(buttons, text="Revert", command=lambda: self._load_spec(self._origin)).pack(
            side="right", padx=4)

    def _build_form(self) -> None:
        """(Re)build the parameter form and sliders for the selected phase."""
        for child in self._form.winfo_children():
            child.destroy()
        self._field_vars.clear()
        self._field_entries.clear()
        self._slider_vars.clear()
        if not self.phases:
            return
        spec = self.phases[self._selected]
        kind = type(spec)
        model = "Regular solution" if kind is PhaseSpec else "vdW one-fluid"
        ttk.Label(self._form, text=model, font=("TkDefaultFont", 11, "bold")).grid(
            row=0, column=0, columnspan=6, sticky="w")

        # Two columns of fields, so a regular solution's 22 parameters fit.
        fields = _FIELDS[kind]
        half = (len(fields) + 1) // 2
        for i, (label, path, unit) in enumerate(fields):
            row, col = 1 + i % half, 3 * (i // half)
            ttk.Label(self._form, text=label).grid(row=row, column=col, sticky="e", padx=(8, 2))
            var = tk.StringVar(value=self._format(get_field(spec, path)))
            entry = tk.Entry(self._form, textvariable=var, width=14)
            entry.grid(row=row, column=col + 1, sticky="w")
            ttk.Label(self._form, text=unit).grid(row=row, column=col + 2, sticky="w")
            var.trace_add("write", lambda *_, p=path: self._handle_typed(p))
            self._field_vars[path] = var
            self._field_entries[path] = entry
        row = 1 + half

        if kind is OneFluidPhaseSpec:
            ttk.Label(self._form, text="Volume root").grid(row=row, column=0, sticky="e", padx=(8, 2))
            root = ttk.Combobox(self._form, values=_ROOTS, state="readonly", width=12)
            root.set(spec.root)
            root.bind("<<ComboboxSelected>>",
                      lambda _e: self._commit("root", root.get()))
            root.grid(row=row, column=1, sticky="w")
            self._critical_var = tk.StringVar()
            ttk.Label(self._form, textvariable=self._critical_var).grid(
                row=row + 1, column=0, columnspan=6, sticky="w", padx=8, pady=(4, 0))
            self._update_critical_points()
            row += 2

        sliders = ttk.LabelFrame(self._form, text="Tune (previews the G-X panel)")
        sliders.grid(row=row, column=0, columnspan=6, sticky="ew", pady=(8, 0))
        for label, path, span in _SLIDERS[kind]:
            value = float(get_field(spec, path))
            lo, hi = span(value)
            var = tk.DoubleVar(value=value)
            ttk.Label(sliders, text=label).pack(anchor="w", padx=8)
            tk.Scale(sliders, variable=var, from_=lo, to=hi, orient="horizontal",
                     resolution=(hi - lo) / 400.0, length=420, showvalue=True,
                     command=lambda _v, p=path: self._handle_slider(p)).pack(
                fill="x", padx=8)
            self._slider_vars[path] = var

    # -- loading and reading back ----------------------------------------

    def _load_spec(self, spec: Example) -> None:
        """Replace everything in the editor with a system's contents.

        :param spec: The system to show.
        """
        T_lo, T_hi = spec.T_range or (DEFAULTS["T"].lo, DEFAULTS["T"].hi)
        P_lo, P_hi = spec.P_range or (DEFAULTS["P"].lo, DEFAULTS["P"].hi)
        for key, value in (("T_lo", T_lo), ("T_hi", T_hi),
                           ("P_lo", BAR.to_display(P_lo)), ("P_hi", BAR.to_display(P_hi))):
            self._window_vars[key].set(self._format(value))
        self.phases = list(spec.phases)
        self._selected = 0
        self._refresh_list()
        self._build_form()
        self._set_status("")

    def current_example(self) -> Example:
        """Assemble the system the editor currently describes.

        :return: The system, with no example number.
        :raises ValueError: If the window does not parse, or the phases
            cannot share a system.
        """
        try:
            T_range = (float(self._window_vars["T_lo"].get()),
                       float(self._window_vars["T_hi"].get()))
            P_range = (float(self._window_vars["P_lo"].get()) * BAR.per_si,
                       float(self._window_vars["P_hi"].get()) * BAR.per_si)
        except ValueError:
            raise ValueError("The window entries must all be numbers.") from None
        if not self.phases:
            raise ValueError("A system needs at least one phase.")
        if not can_share_a_system(tuple(self.phases)):
            raise ValueError(
                "Regular-solution and one-fluid phases measure Gibbs energy from "
                "different absolute origins, so they cannot share a system.")
        origin = (f"Example {self._origin.number}" if self._origin.number is not None
                  else "a custom system")
        # The state point is not edited here; the one the system opened with
        # carries over, and the applet falls back to the window's middle if
        # an edited window no longer contains it.
        return Example(number=None,
                       description=f"A custom system, edited from {origin}.",
                       phases=tuple(self.phases), T_range=T_range, P_range=P_range,
                       state=self._origin.state)

    # -- edits -------------------------------------------------------------

    def add_phase(self, kind: type) -> None:
        """Append a new phase of a model, from its template, and select it.

        :param kind: :class:`PhaseSpec` or :class:`OneFluidPhaseSpec`.
        """
        self.phases.append(_template(kind))
        self._selected = len(self.phases) - 1
        self._after_structure_change()

    def duplicate_phase(self) -> None:
        """Insert a copy of the selected phase after it, and select the copy."""
        if not self.phases:
            return
        spec = self.phases[self._selected]
        self.phases.insert(self._selected + 1,
                           dataclasses.replace(spec, name=f"{spec.name} copy"))
        self._selected += 1
        self._after_structure_change()

    def remove_phase(self) -> None:
        """Remove the selected phase, keeping at least one."""
        if len(self.phases) <= 1:
            self._set_status("A system needs at least one phase.", error=True)
            return
        del self.phases[self._selected]
        self._selected = min(self._selected, len(self.phases) - 1)
        self._after_structure_change()

    def move_phase(self, step: int) -> None:
        """Move the selected phase up or down the list.

        :param step: -1 for up, +1 for down.
        """
        target = self._selected + step
        if not 0 <= target < len(self.phases):
            return
        self.phases[self._selected], self.phases[target] = (
            self.phases[target], self.phases[self._selected])
        self._selected = target
        self._after_structure_change()

    def set_parameter(self, path: str, text: str) -> None:
        """Type a value into the selected phase's form, as a user would.

        :param path: Which parameter; see :data:`field`.
        :param text: The text to enter.
        """
        self._field_vars[path].set(text)

    def apply(self) -> bool:
        """Build the edited system and, if it builds, load it into the applet.

        :return: True if the system was applied.
        """
        try:
            spec = self.current_example()
            spec.build()
        except (ValueError, TypeError, ArithmeticError) as exc:
            self._set_status(f"Not applied: {exc}", error=True)
            return False
        self._on_apply(spec)
        self._set_status("Applied. The P-T panel retraces in the background.")
        return True

    def save_to(self, path: Path) -> bool:
        """Write the edited system to a JSON file.

        :param path: Where to write it.
        :return: True if it was written.
        """
        try:
            save_example(self.current_example(), path)
        except (ValueError, OSError) as exc:
            self._set_status(f"Not saved: {exc}", error=True)
            return False
        self._set_status(f"Saved to {path}.")
        return True

    def load_from(self, path: Path) -> bool:
        """Replace the editor's contents with a system read from a JSON file.

        The applet is not changed until Apply, exactly as for any other edit.

        :param path: The file to read.
        :return: True if it was read.
        """
        try:
            spec = load_example(path)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self._set_status(f"Not loaded: {exc}", error=True)
            return False
        self._load_spec(spec)
        self._set_status(f"Loaded {Path(path).name}. Press Apply to compute it.")
        return True

    # -- event handlers ------------------------------------------------------

    def _handle_select(self, _event: tk.Event) -> None:
        """Show the form of the phase just picked in the list."""
        selection = self._listbox.curselection()
        if selection and selection[0] != self._selected:
            self._selected = selection[0]
            self._build_form()

    def _handle_typed(self, path: str) -> None:
        """Commit a typed parameter if it parses; flag the entry if not."""
        if self._suspend:
            return
        text = self._field_vars[path].get()
        entry = self._field_entries[path]
        if path == "name":
            entry.configure(background="white")
            self._commit(path, text)
            return
        try:
            value = float(text)
        except ValueError:
            entry.configure(background=_ERROR_BG)
            self._set_status(f"{path}: {text!r} is not a number.", error=True)
            return
        entry.configure(background="white")
        self._commit(path, value)
        if path in self._slider_vars:
            self._suspend = True
            self._slider_vars[path].set(value)
            self._suspend = False

    def _handle_slider(self, path: str) -> None:
        """Copy a slider's value into its entry, which commits and previews it."""
        if self._suspend:
            return
        value = self._slider_vars[path].get()
        self._field_vars[path].set(self._format(value))

    def _commit(self, path: str, value: Any) -> None:
        """Store one parameter of the selected phase, then preview the result.

        :param path: Which parameter.
        :param value: Its new value, already parsed.
        """
        self.phases[self._selected] = set_field(self.phases[self._selected], path, value)
        if path == "name":
            self._refresh_list()
        if isinstance(self.phases[self._selected], OneFluidPhaseSpec):
            self._update_critical_points()
        self._set_status("")
        self._schedule_preview()

    def _schedule_preview(self) -> None:
        """Request a G-X preview once the current burst of edits pauses."""
        if self._preview_job is not None:
            self.after_cancel(self._preview_job)
        self._preview_job = self.after(_PREVIEW_DELAY_MS, self._preview)

    def _preview(self) -> None:
        """Hand the edited system to the controller for a G-X-only redraw."""
        self._preview_job = None
        try:
            spec = self.current_example()
            spec.build()
        except (ValueError, TypeError, ArithmeticError) as exc:
            self._set_status(f"Preview unavailable: {exc}", error=True)
            return
        self._on_preview(spec)

    def _handle_save(self) -> None:
        """Ask where to save, then save."""
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".json",
                                            filetypes=[("Binodal system", "*.json")])
        if path:
            self.save_to(Path(path))

    def _handle_load(self) -> None:
        """Ask what to load, then load it into the editor."""
        path = filedialog.askopenfilename(parent=self,
                                          filetypes=[("Binodal system", "*.json")])
        if path:
            self.load_from(Path(path))

    def _handle_close(self) -> None:
        """Close the window and tell the controller."""
        if self._preview_job is not None:
            self.after_cancel(self._preview_job)
        self.destroy()
        self._on_close()

    # -- helpers -------------------------------------------------------------

    def _after_structure_change(self) -> None:
        """Refresh the list and form after a phase is added, removed or moved."""
        self._refresh_list()
        self._build_form()
        try:
            self.current_example()
            self._set_status("")
        except ValueError as exc:
            self._set_status(str(exc), error=True)
            return
        self._schedule_preview()

    def _refresh_list(self) -> None:
        """Redraw the phase list, keeping the selection."""
        self._listbox.delete(0, "end")
        for spec in self.phases:
            kind = "regular" if isinstance(spec, PhaseSpec) else "one-fluid"
            self._listbox.insert("end", f"{spec.name}  ({kind})")
        if self.phases:
            self._listbox.selection_clear(0, "end")
            self._listbox.selection_set(self._selected)

    def _update_critical_points(self) -> None:
        """Show both endmembers' van der Waals critical points under the form."""
        spec = self.phases[self._selected]
        parts = []
        for label, a, b in (("X = 1", spec.a1, spec.b1), ("X = 0", spec.a2, spec.b2)):
            try:
                Tc, Pc, _ = VanDerWaals(a, b).critical_point()
                parts.append(f"{label}: Tc = {Tc:.1f} K, Pc = {BAR.to_display(Pc):.1f} bar")
            except ValueError as exc:
                parts.append(f"{label}: {exc}")
        self._critical_var.set("    ".join(parts))

    def _set_status(self, text: str, *, error: bool = False) -> None:
        """Show a message under the form, in red for an error."""
        self._status.set(text)
        self._status_label.configure(foreground="#b00020" if error else "black")

    @staticmethod
    def _format(value: Any) -> str:
        """Format a parameter for its entry, compactly but without loss."""
        if isinstance(value, str):
            return value
        return f"{float(value):.10g}"
