"""
Reading and writing a system specification as JSON.

A saved system is the :class:`~model.examples.Example` the applet's phase
editor assembled -- which models, which parameters, which window -- not any
solved output: loading one rebuilds the phases from those parameters, exactly
as picking a predefined example does. Every number is stored in the unit its
specification class documents (applet units for :class:`PhaseSpec`, SI for
:class:`OneFluidPhaseSpec` and the window), so a file can be read against the
class docstrings without a conversion table.

The format is versioned. A file of an unknown format or a newer version is
refused rather than half-read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Union

from model.examples import AnyPhaseSpec, ComponentSpec, Example, OneFluidPhaseSpec, PhaseSpec

FORMAT = "binodal-system"
"""The ``format`` tag every file this module writes carries."""

VERSION = 1
"""The format version this module writes, and the newest it reads."""

_MODELS: dict[str, type] = {"regular": PhaseSpec, "vdw_one_fluid": OneFluidPhaseSpec}
"""The ``model`` tag of each phase entry, mapped to the specification it holds."""


def _component_to_dict(c: ComponentSpec) -> dict[str, Any]:
    """Serialise one Berman-style endmember.

    :param c: The endmember specification.
    :type c: ComponentSpec
    :return: A JSON-ready mapping.
    :rtype: dict[str, Any]
    """
    return {"H0": c.H0, "S0": c.S0, "k": list(c.k), "v": list(c.v)}


def _component_from_dict(d: dict[str, Any]) -> ComponentSpec:
    """Rebuild one Berman-style endmember.

    :param d: A mapping written by :func:`_component_to_dict`.
    :type d: dict[str, Any]
    :return: The endmember specification.
    :rtype: ComponentSpec
    :raises ValueError: If a coefficient list has the wrong length.
    """
    k, v = tuple(float(x) for x in d["k"]), tuple(float(x) for x in d["v"])
    if len(k) != 4 or len(v) != 5:
        raise ValueError(
            f"An endmember needs 4 heat-capacity and 5 volume coefficients; "
            f"got {len(k)} and {len(v)}.")
    return ComponentSpec(H0=float(d["H0"]), S0=float(d["S0"]), k=k, v=v)


def phase_to_dict(spec: AnyPhaseSpec) -> dict[str, Any]:
    """Serialise one phase specification, tagged with its model.

    :param spec: The phase specification.
    :type spec: AnyPhaseSpec
    :return: A JSON-ready mapping with a ``model`` tag.
    :rtype: dict[str, Any]
    :raises TypeError: If ``spec`` is not a known specification class.
    """
    if isinstance(spec, PhaseSpec):
        return {"model": "regular", "name": spec.name, "w": spec.w,
                "dw_dP": spec.dw_dP,
                "c1": _component_to_dict(spec.c1), "c2": _component_to_dict(spec.c2)}
    if isinstance(spec, OneFluidPhaseSpec):
        return {"model": "vdw_one_fluid", "name": spec.name, "a1": spec.a1,
                "b1": spec.b1, "a2": spec.a2, "b2": spec.b2, "k12": spec.k12,
                "root": spec.root}
    raise TypeError(f"No serialisation for {type(spec).__name__}.")


def phase_from_dict(d: dict[str, Any]) -> AnyPhaseSpec:
    """Rebuild one phase specification from its tagged mapping.

    :param d: A mapping written by :func:`phase_to_dict`.
    :type d: dict[str, Any]
    :return: The phase specification.
    :rtype: AnyPhaseSpec
    :raises ValueError: If the ``model`` tag is unknown.
    :raises KeyError: If a required field is missing.
    """
    model = d.get("model")
    if model == "regular":
        # ``dw_dP`` postdates the first files written in this format; a file
        # without it describes a pressure-independent W, as it always did.
        return PhaseSpec(name=str(d["name"]), w=float(d["w"]),
                         c1=_component_from_dict(d["c1"]),
                         c2=_component_from_dict(d["c2"]),
                         dw_dP=float(d.get("dw_dP", 0.0)))
    if model == "vdw_one_fluid":
        return OneFluidPhaseSpec(name=str(d["name"]), a1=float(d["a1"]),
                                 b1=float(d["b1"]), a2=float(d["a2"]),
                                 b2=float(d["b2"]), k12=float(d["k12"]),
                                 root=str(d.get("root", "stable")))
    raise ValueError(f"Unknown phase model {model!r}; expected one of {sorted(_MODELS)}.")


def example_to_dict(example: Example) -> dict[str, Any]:
    """Serialise a whole system specification.

    :param example: The system specification.
    :type example: Example
    :return: A JSON-ready mapping carrying :data:`FORMAT` and :data:`VERSION`.
    :rtype: dict[str, Any]
    """
    return {
        "format": FORMAT,
        "version": VERSION,
        "description": example.description,
        "T_range": list(example.T_range) if example.T_range is not None else None,
        "P_range": list(example.P_range) if example.P_range is not None else None,
        "state": list(example.state) if example.state is not None else None,
        "phases": [phase_to_dict(p) for p in example.phases],
    }


def example_from_dict(d: dict[str, Any]) -> Example:
    """Rebuild a system specification.

    The result carries no example number: a loaded system is a custom one,
    whatever it was saved from.

    :param d: A mapping written by :func:`example_to_dict`.
    :type d: dict[str, Any]
    :return: The system specification.
    :rtype: Example
    :raises ValueError: If the format tag or version is not one this module
        reads, or any phase entry is invalid.
    """
    if d.get("format") != FORMAT:
        raise ValueError(f"Not a {FORMAT} file (format tag {d.get('format')!r}).")
    version = d.get("version")
    if not isinstance(version, int) or version > VERSION:
        raise ValueError(
            f"Unsupported {FORMAT} version {version!r}; this build reads up to {VERSION}.")

    def span(key: str) -> Union[tuple[float, float], None]:
        value = d.get(key)
        return None if value is None else (float(value[0]), float(value[1]))

    return Example(number=None, description=str(d.get("description", "")),
                   phases=tuple(phase_from_dict(p) for p in d["phases"]),
                   T_range=span("T_range"), P_range=span("P_range"),
                   state=span("state"))


def save_example(example: Example, path: Union[str, Path]) -> None:
    """Write a system specification to a JSON file.

    :param example: The system specification.
    :type example: Example
    :param path: Where to write it.
    :type path: str or Path
    :return: None.
    :rtype: None
    """
    Path(path).write_text(json.dumps(example_to_dict(example), indent=2) + "\n")


def load_example(path: Union[str, Path]) -> Example:
    """Read a system specification from a JSON file.

    :param path: The file to read.
    :type path: str or Path
    :return: The system specification, with no example number.
    :rtype: Example
    :raises ValueError: If the file is not valid JSON of this format.
    """
    try:
        data = json.loads(Path(path).read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    return example_from_dict(data)


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
