"""
Saving and loading system specifications (:mod:`model.example_io`), and the
rule deciding which phases may share a system
(:func:`model.examples.can_share_a_system`).
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from model.example_io import (FORMAT, VERSION, example_from_dict, example_to_dict,
                              load_example, save_example)
from model.examples import EXAMPLES, Example, ExampleKey, can_share_a_system


@pytest.mark.parametrize("number", list(EXAMPLES))
def test_every_example_round_trips_exactly(number: ExampleKey) -> None:
    """Every predefined example survives JSON unchanged, less its number.

    Exact equality, not approximate: JSON writes a float's shortest
    round-tripping repr, so no parameter may drift across a save and load.
    """
    original = EXAMPLES[number]
    text = json.dumps(example_to_dict(original))
    assert example_from_dict(json.loads(text)) == dataclasses.replace(original, number=None)


def test_a_file_round_trips(tmp_path) -> None:
    path = tmp_path / "ex11.json"
    save_example(EXAMPLES[11], path)
    assert load_example(path) == dataclasses.replace(EXAMPLES[11], number=None)
    assert json.loads(path.read_text())["format"] == FORMAT


@pytest.mark.parametrize("change,message", [
    ({"format": "something-else"}, "Not a"),
    ({"version": VERSION + 1}, "Unsupported"),
])
def test_foreign_or_newer_files_are_refused(change: dict, message: str) -> None:
    data = example_to_dict(EXAMPLES[1]) | change
    with pytest.raises(ValueError, match=message):
        example_from_dict(data)


def test_an_unknown_phase_model_is_refused() -> None:
    data = example_to_dict(EXAMPLES[1])
    data["phases"][0]["model"] = "peng_robinson"
    with pytest.raises(ValueError, match="Unknown phase model"):
        example_from_dict(data)


def test_invalid_json_is_reported_as_value_error(tmp_path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_example(path)


def test_phases_of_one_energy_scale_can_share_a_system() -> None:
    assert can_share_a_system(EXAMPLES[10].phases)
    assert can_share_a_system(EXAMPLES[11].phases * 2)
    assert can_share_a_system(())


def test_regular_and_one_fluid_phases_cannot_share_a_system() -> None:
    """Their Gibbs energies have different absolute origins, so a common
    tangent between them would be meaningless -- refused, not computed."""
    mixed = EXAMPLES[1].phases + EXAMPLES[11].phases
    assert not can_share_a_system(mixed)
    with pytest.raises(ValueError, match="different absolute"):
        Example(number=None, description="", phases=mixed).build()


def test_a_reversed_window_is_refused() -> None:
    spec = dataclasses.replace(EXAMPLES[11], T_range=(220.0, 80.0))
    with pytest.raises(ValueError, match="ascending"):
        spec.build()
