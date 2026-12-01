"""The Tkinter control panel column: example selection, state readouts,
curve-family toggles, reset, and the example description."""

import tkinter as tk
from tkinter import ttk
from typing import Callable, Sequence

from model.examples import ExampleKey

_PLACEHOLDER = "Choose Example"
"""The combobox's inert first entry, shown until an example is picked."""


class control_panel(ttk.Frame):
    """The control column: example selector, state readouts, curve-family
    toggles, a reset button, and the example description.
    """

    def __init__(self, master: tk.Misc, *,
                 example_numbers: Sequence[ExampleKey],
                 on_example: Callable[[ExampleKey], None],
                 on_toggle: Callable[[str, bool], None],
                 on_reset: Callable[[], None],
                 on_open_surfaces: Callable[[], None],
                 on_edit_phases: Callable[[], None] = lambda: None) -> None:
        """
        :param master: Parent Tk widget/container this frame is placed in.
        :param example_numbers: The example numbers to offer, in display
            order.
        :param on_example: Called with the example number when the
            user picks one from the dropdown. Never called for the initial
            placeholder entry ("Choose Example").
        :param on_toggle: Called with a family key and the new boolean state
            whenever one of the checkboxes changes. The key is one of
            "univariant", "coincidence", "critical" (the TP-panel group),
            "metastable" (the GX-panel group) or "tie_lines" (the TX/PX
            group).
        :param on_reset: Called with no arguments when the Reset button is
            pressed.
        :param on_open_surfaces: Called with no arguments when the "Free
            Energy Surfaces..." button is pressed.
        :param on_edit_phases: Called with no arguments when the "Edit
            Phases..." button is pressed.
        """
        super().__init__(master, width=220)
        self._example_numbers = tuple(example_numbers)
        self._on_example = on_example
        self._on_toggle = on_toggle
        self._on_reset = on_reset
        self._on_open_surfaces = on_open_surfaces
        self._on_edit_phases = on_edit_phases

        self._build_general_group()
        self._build_tp_group()
        self._build_gx_group()
        self._build_section_group()
        self._build_reset_button()
        self._build_surfaces_button()
        self._build_editor_button()
        self._build_message_group()

    def _build_general_group(self) -> None:
        """Assemble the "General" group: example dropdown plus P/T/X readouts."""
        general = ttk.LabelFrame(self, text="General")
        general.pack(fill="x", padx=8, pady=4)

        choices = [_PLACEHOLDER] + [f"Example {n}" for n in self._example_numbers]
        self._example_var = tk.StringVar(value=choices[0])
        combobox = ttk.Combobox(general, textvariable=self._example_var,
                                 values=choices, state="readonly")
        combobox.current(0)
        combobox.bind("<<ComboboxSelected>>", self._handle_example_selected)
        combobox.pack(fill="x", padx=8, pady=4)
        self._combobox = combobox

        self._P_var = tk.StringVar(value="")
        self._T_var = tk.StringVar(value="")
        self._X_var = tk.StringVar(value="")
        for prefix, var in (("P =", self._P_var), ("T =", self._T_var),
                             ("X =", self._X_var)):
            row = ttk.Frame(general)
            row.pack(fill="x", padx=8, pady=2)
            ttk.Label(row, text=prefix).pack(side="left")
            ttk.Label(row, textvariable=var).pack(side="left", padx=(4, 0))

    def _handle_example_selected(self, event: tk.Event) -> None:
        """Dispatch `on_example` for a real selection, ignoring the placeholder."""
        combobox = event.widget
        index = combobox.current()
        if index == 0:
            return
        self._on_example(self._example_numbers[index - 1])

    def _build_tp_group(self) -> None:
        """Assemble the "TP Panel" group: univariant/coincidence/critical toggles."""
        style = ttk.Style()
        style.configure("Univariant.TCheckbutton", foreground="red")
        style.configure("Coincidence.TCheckbutton", foreground="blue")
        style.configure("Critical.TCheckbutton", foreground="magenta")

        tp = ttk.LabelFrame(self, text="TP Panel")
        tp.pack(fill="x", padx=8, pady=4)

        self._univariant_var = tk.BooleanVar(value=True)
        self._coincidence_var = tk.BooleanVar(value=True)
        self._critical_var = tk.BooleanVar(value=True)

        ttk.Checkbutton(
            tp, text="Show Univariant", variable=self._univariant_var,
            style="Univariant.TCheckbutton",
            command=lambda: self._on_toggle("univariant", self._univariant_var.get()),
        ).pack(anchor="w", padx=8, pady=2)
        ttk.Checkbutton(
            tp, text="Show Coincidence", variable=self._coincidence_var,
            style="Coincidence.TCheckbutton",
            command=lambda: self._on_toggle("coincidence", self._coincidence_var.get()),
        ).pack(anchor="w", padx=8, pady=2)
        ttk.Checkbutton(
            tp, text="Show Critical", variable=self._critical_var,
            style="Critical.TCheckbutton",
            command=lambda: self._on_toggle("critical", self._critical_var.get()),
        ).pack(anchor="w", padx=8, pady=2)

    def _build_gx_group(self) -> None:
        """Assemble the "GX Panel" group: the metastable-tangents toggle."""
        gx = ttk.LabelFrame(self, text="GX Panel")
        gx.pack(fill="x", padx=8, pady=4)

        self._metastable_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            gx, text="Metastable Tangents", variable=self._metastable_var,
            command=lambda: self._on_toggle("metastable", self._metastable_var.get()),
        ).pack(anchor="w", padx=8, pady=2)

    def _build_section_group(self) -> None:
        """Assemble the "TX / PX Panels" group: the tie-lines toggle."""
        sections = ttk.LabelFrame(self, text="TX / PX Panels")
        sections.pack(fill="x", padx=8, pady=4)

        self._tie_lines_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            sections, text="Tie Lines", variable=self._tie_lines_var,
            command=lambda: self._on_toggle("tie_lines", self._tie_lines_var.get()),
        ).pack(anchor="w", padx=8, pady=2)

    def _build_reset_button(self) -> None:
        """Place the Reset button below the two LabelFrame groups."""
        ttk.Button(self, text="Reset", command=self._on_reset).pack(
            fill="x", padx=8, pady=4)

    def _build_surfaces_button(self) -> None:
        """Place the button that opens the free-energy-surface window."""
        ttk.Button(self, text="Free Energy Surfaces...",
                  command=self._on_open_surfaces).pack(
            fill="x", padx=8, pady=(0, 4))

    def _build_editor_button(self) -> None:
        """Place the button that opens the phase editor."""
        ttk.Button(self, text="Edit Phases...",
                   command=self._on_edit_phases).pack(fill="x", padx=8, pady=(0, 4))

    def set_example_label(self, text: str) -> None:
        """Show a label in the example dropdown that is not one of its entries.

        Used once a system from the phase editor is loaded, so the dropdown
        no longer claims a predefined example is showing. Picking any entry
        afterwards still loads that example.

        :param text: The label to show, e.g. "Custom".
        """
        self._example_var.set(text)

    def _build_message_group(self) -> None:
        """Assemble the read-only, scrolling example-description text box."""
        message = ttk.LabelFrame(self, text="Message")
        message.pack(fill="both", expand=True, padx=8, pady=4)

        self._message_text = tk.Text(message, height=8, wrap="word", state="disabled")
        self._message_text.pack(fill="both", expand=True, padx=4, pady=4)

    def set_readout(self, P_text: str, T_text: str, X_text: str) -> None:
        """Update the read-only P, T, X value labels.

        The caller has already formatted these as display strings (e.g.
        "1.50e5 bar", "1200.0 K", "0.4213") — this method does no unit
        conversion or number formatting of its own, it only displays what
        it's given.

        :param P_text: Pre-formatted pressure display string.
        :param T_text: Pre-formatted temperature display string.
        :param X_text: Pre-formatted composition display string.
        """
        self._P_var.set(P_text)
        self._T_var.set(T_text)
        self._X_var.set(X_text)

    def set_message(self, text: str) -> None:
        """Replace the contents of the read-only description text box.

        :param text: The new description text to display.
        """
        self._message_text.configure(state="normal")
        self._message_text.delete("1.0", "end")
        self._message_text.insert("1.0", text)
        self._message_text.configure(state="disabled")

    def set_checkboxes(self, *, univariant: bool, coincidence: bool,
                        critical: bool, metastable: bool,
                        tie_lines: bool) -> None:
        """Set every checkbox state programmatically, without firing
        `on_toggle` (e.g. when a new example resets them to their defaults).

        :param univariant: New state for the "Show Univariant" checkbox.
        :param coincidence: New state for the "Show Coincidence" checkbox.
        :param critical: New state for the "Show Critical" checkbox.
        :param metastable: New state for the "Metastable Tangents" checkbox.
        :param tie_lines: New state for the "Tie Lines" checkbox.
        """
        self._univariant_var.set(univariant)
        self._coincidence_var.set(coincidence)
        self._critical_var.set(critical)
        self._metastable_var.set(metastable)
        self._tie_lines_var.set(tie_lines)
