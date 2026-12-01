"""
The applet's phase editor (:mod:`app.editor`).

Driven directly, with recording callbacks, so each test sees exactly what the
editor would hand the controller; and once end-to-end through
:class:`~app.app.binodal_app`, to check that Apply really loads the edited
system. Tk is pumped by hand, never through ``mainloop``, as in
``test_app_smoke``.
"""

from __future__ import annotations

import time
import tkinter as tk

import pytest

from tests._app_helpers import drain
from app.app import binodal_app
from app.editor import get_field, phase_editor, set_field
from model.examples import EXAMPLES, Example, OneFluidPhaseSpec, PhaseSpec


@pytest.fixture
def tk_root():
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()


class _recorder:
    """Stand-in controller: records every call the editor makes."""

    def __init__(self) -> None:
        self.applied: list[Example] = []
        self.previewed: list[Example] = []
        self.closed = 0


def _editor(root: tk.Tk, number: int) -> tuple[phase_editor, _recorder]:
    calls = _recorder()
    editor = phase_editor(root, EXAMPLES[number], on_apply=calls.applied.append,
                          on_preview=calls.previewed.append,
                          on_close=lambda: setattr(calls, "closed", calls.closed + 1))
    return editor, calls


def _pump(root: tk.Tk, until, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        if until():
            return
        time.sleep(0.02)
    pytest.fail("Timed out pumping Tk")


# -- parameter paths ---------------------------------------------------------


def test_parameter_paths_read_and_replace_nested_values() -> None:
    spec = EXAMPLES[1].phases[0]
    assert get_field(spec, "w") == spec.w
    assert get_field(spec, "c2.H0") == spec.c2.H0
    assert get_field(spec, "c1.k[2]") == spec.c1.k[2]
    edited = set_field(spec, "c1.v[3]", 1.0e-4)
    assert edited.c1.v == spec.c1.v[:3] + (1.0e-4,) + spec.c1.v[4:]
    assert edited.c2 == spec.c2 and spec.c1.v[3] != 1.0e-4  # original untouched


def test_a_malformed_path_is_refused() -> None:
    with pytest.raises(ValueError, match="Malformed"):
        get_field(EXAMPLES[1].phases[0], "c1..H0")


# -- editing -------------------------------------------------------------------


def test_the_editor_opens_on_a_copy_of_the_system(tk_root) -> None:
    editor, _ = _editor(tk_root, 6)
    assert editor.phases == list(EXAMPLES[6].phases)
    assert editor.current_example().phases == EXAMPLES[6].phases
    # The window comes back in SI, from K and bar entries.
    assert editor.current_example().P_range == pytest.approx((1.0e5, 2.0e9))


def test_a_typed_parameter_is_committed_and_previewed(tk_root) -> None:
    editor, calls = _editor(tk_root, 2)
    editor.set_parameter("w", "12345")
    assert editor.phases[0].w == 12345.0
    _pump(tk_root, lambda: calls.previewed)
    assert calls.previewed[-1].phases[0].w == 12345.0
    assert calls.applied == []  # a preview is not an Apply


def test_unparseable_text_is_flagged_and_not_committed(tk_root) -> None:
    editor, _ = _editor(tk_root, 2)
    before = editor.phases[0].w
    editor.set_parameter("w", "12,3")
    assert editor.phases[0].w == before
    assert editor._field_entries["w"].cget("background") != "white"
    assert "not a number" in editor._status.get()


def test_a_slider_drag_updates_the_entry_and_previews(tk_root) -> None:
    editor, calls = _editor(tk_root, 11)
    editor._slider_vars["k12"].set(0.1)
    editor._handle_slider("k12")
    assert editor.phases[0].k12 == pytest.approx(0.1)
    assert float(editor._field_vars["k12"].get()) == pytest.approx(0.1)
    _pump(tk_root, lambda: calls.previewed)
    assert calls.previewed[-1].phases[0].k12 == pytest.approx(0.1)


def test_phases_can_be_added_duplicated_moved_and_removed(tk_root) -> None:
    editor, _ = _editor(tk_root, 2)
    names = [p.name for p in editor.phases]
    editor.add_phase(PhaseSpec)
    assert [p.name for p in editor.phases] == names + ["New phase"]
    editor.duplicate_phase()
    assert editor.phases[-1].name == "New phase copy"
    editor.move_phase(-1)
    assert editor.phases[-2].name == "New phase copy"
    editor.remove_phase()
    editor.remove_phase()
    assert [p.name for p in editor.phases] == names


def test_the_last_phase_cannot_be_removed(tk_root) -> None:
    editor, _ = _editor(tk_root, 1)
    editor.remove_phase()
    assert len(editor.phases) == 1
    assert "at least one phase" in editor._status.get()


def test_incompatible_phases_are_refused_on_apply(tk_root) -> None:
    """A one-fluid phase added to a regular-solution system is refused with a
    reason, and the controller never sees the system."""
    editor, calls = _editor(tk_root, 2)
    editor.add_phase(OneFluidPhaseSpec)
    assert "cannot share a system" in editor._status.get()
    assert not editor.apply()
    assert calls.applied == []
    assert "Not applied" in editor._status.get()


def test_apply_hands_over_the_edited_system(tk_root) -> None:
    editor, calls = _editor(tk_root, 2)
    editor.set_parameter("w", "20000")
    editor._window_vars["T_hi"].set("2500")
    assert editor.apply()
    (spec,) = calls.applied
    assert spec.number is None
    assert spec.phases[0].w == 20000.0
    assert spec.T_range == (298.15, 2500.0)


def test_a_reversed_window_is_refused(tk_root) -> None:
    editor, calls = _editor(tk_root, 2)
    editor._window_vars["T_lo"].set("3000")
    editor._window_vars["T_hi"].set("1000")
    assert not editor.apply()
    assert calls.applied == []


def test_revert_restores_the_opening_system(tk_root) -> None:
    editor, _ = _editor(tk_root, 2)
    editor.set_parameter("w", "1")
    editor.add_phase(PhaseSpec)
    editor._load_spec(editor._origin)
    assert editor.phases == list(EXAMPLES[2].phases)


def test_save_and_load_round_trip_through_the_editor(tk_root, tmp_path) -> None:
    editor, _ = _editor(tk_root, 11)
    editor.set_parameter("k12", "0.07")
    path = tmp_path / "n2ch4.json"
    assert editor.save_to(path)

    other, calls = _editor(tk_root, 1)
    assert other.load_from(path)
    assert other.phases == editor.phases
    assert other.current_example().T_range == EXAMPLES[11].T_range
    assert calls.applied == []  # loading fills the form; Apply computes


def test_a_bad_file_is_reported_not_raised(tk_root, tmp_path) -> None:
    editor, _ = _editor(tk_root, 1)
    path = tmp_path / "bad.json"
    path.write_text('{"format": "binodal-system", "version": 99, "phases": []}')
    assert not editor.load_from(path)
    assert "Not loaded" in editor._status.get()
    assert editor.phases == list(EXAMPLES[1].phases)


# -- through the applet ------------------------------------------------------


def test_apply_loads_the_edited_system_into_the_applet(tk_root) -> None:
    app = binodal_app(tk_root)
    try:
        app._on_example(2)
        app._on_edit_phases()
        editor = app._editor
        assert editor is not None and editor.phases == list(EXAMPLES[2].phases)
        editor.set_parameter("w", "21000")
        assert editor.apply()
        assert app._spec.number is None
        assert app._state.system[0].excess.W(1.0e5) == pytest.approx(21000.0)
        assert app._controls._example_var.get() == "Custom"

        # Closing the editor forgets it; reopening starts from the custom system.
        editor._handle_close()
        assert app._editor is None
        app._on_edit_phases()
        assert app._editor.phases[0].w == 21000.0
        drain(app)
    finally:
        app._worker.shutdown()
