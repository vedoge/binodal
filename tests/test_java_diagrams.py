"""
Stable sequences checked against the phase diagrams the Java applet draws.

``tests/data/java_diagrams.json`` holds the applet's T-X sections for all ten
examples, along six isobars at 10 K steps; ``tests/java/DumpDiagrams.java``
produces it. Here a subsample of those states is rebuilt with the Python
solver and compared field by field: the same phases in the same order, and
every boundary to within :data:`X_TOL`.

A handful of states are excluded because the applet is wrong at them, each
confirmed from the Gibbs energies:

* a miscibility gap it drops at a single temperature in examples 1 and 5,
  present in its own sections 10 K either side;
* two compound fields at X = 1 narrower than it resolves, in examples 8 and
  10, where the compound's Gibbs energy at X = 1 lies below Liquid's (by 4.4
  and 1.4 J/mol) and so must be stable there.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from model.examples import example
from model.solvers import build_tangents, find_stability

DATA = json.loads((Path(__file__).parent / "data" / "java_diagrams.json").read_text())

STRIDE = 20
"""Every STRIDE-th state of each example's sections is checked."""

X_TOL = 2.0e-3
"""Largest boundary disagreement accepted, in mole fraction."""

JAVA_IS_WRONG = {
    (1, 5000.0, 1568.15), (1, 7601.0, 1568.15), (1, 10000.0, 1568.15),
    (1, 20000.0, 1568.15),
    (5, 5000.0, 1378.15), (5, 7601.0, 1378.15), (5, 10000.0, 1378.15),
    (5, 20000.0, 1378.15),
    (8, 1000.0, 2098.15),
    (10, 1.0, 1998.15),
}


def _states():
    for ex in DATA["examples"]:
        for i, section in enumerate(ex["sections"]):
            key = (ex["example"], section["P"], round(section["T"], 2))
            if i % STRIDE == 0 and key not in JAVA_IS_WRONG:
                yield pytest.param(ex["example"], section, id=f"ex{key[0]}-P{key[1]:g}-T{key[2]:g}")


def _java(fields):
    names = [f[0] for f in fields if len(f) == 2]
    X = [x for f in fields if len(f) == 4 for x in f[2:]]
    return names, X


@pytest.fixture(scope="module")
def systems():
    return {n: example(n) for n in range(1, 11)}


@pytest.mark.parametrize("ex, section", list(_states()))
def test_stable_sequence_matches_the_java_section(systems, ex, section):
    sys_ = systems[ex]
    P, T = section["P"] * 1.0e5, section["T"]
    sequence = find_stability(sys_, build_tangents(sys_, P, T), P, T)
    names, X = _java(section["fields"])
    assert [ph.name for ph in sequence.phases()] == names
    assert [float(x) for x in sequence.X[1:]] == pytest.approx(X, abs=X_TOL)


@pytest.mark.parametrize("ex, P, T", sorted(JAVA_IS_WRONG))
def test_the_excluded_states_are_really_java_errors(systems, ex, P, T):
    """Each exclusion is re-derived, so an exclusion cannot hide a Python regression."""
    sys_ = systems[ex]
    sequence = find_stability(sys_, build_tangents(sys_, P * 1.0e5, T), P * 1.0e5, T)
    names = [ph.name for ph in sequence.phases()]
    if ex in (1, 5):
        # The gap Java loses is there 10 K either side, and here too.
        gap = next(ph for ph in sys_ if ph.name == names[0])
        assert names == [gap.name, gap.name]
        assert not gap.is_one_canyon(P * 1.0e5, T)
    else:
        compound = names[-1]
        liquid = next(ph for ph in sys_ if ph.name == "Liquid")
        solid = next(ph for ph in sys_ if ph.name == compound)
        assert compound != "Liquid"
        assert float(solid.G(1.0, P * 1.0e5, T)) < float(liquid.G(1.0, P * 1.0e5, T))
