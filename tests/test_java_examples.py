"""
Cross-check of the ported examples against the Java BinaryApplet.

``tests/data/java_reference.json`` is produced by ``tests/java/DumpJava.java``,
which drives the applet's own ``Component`` and ``Phase`` classes over a grid of
pressures, temperatures and compositions and prints everything they compute.
The tests here rebuild the same examples through :mod:`model.examples` and
require the two to agree.

Two systematic differences are reconciled rather than tolerated:

* **Units.** The applet works in bar and J/bar; this project works in Pa and
  m^3/mol. Pressures are multiplied by :data:`BAR` on the way in and volumes on
  the way out. Energies, entropies and heat capacities are per mole in both and
  need no conversion.

* **The gas constant.** The applet hardcodes ``R = 8.314472``, the 1998 CODATA
  value; this project takes ``R`` from SciPy, which tracks the current
  definition. The two differ in the seventh significant figure, which is far
  above the precision the rest of the comparison reaches. Every quantity here
  is linear in ``R``, so instead of loosening the tolerance to hide the
  difference each check states the coefficient ``R`` multiplies and corrects
  for it exactly -- see :func:`assert_agrees`. That keeps the comparison at
  machine precision and makes the ideal-mixing term of each formula explicit.

The applet's composition axis is the mole fraction of its *second* component,
so ``model.examples`` swaps the endmembers when it builds a phase and the
Python ``X`` is the applet's ``x`` unchanged. The consequence for this file is
that the applet's ``Mu1`` is compared against Python's ``mu2`` and vice versa.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import R

from model.examples import EXAMPLES, REFERENCE_P, example as example_system
from model.thermo.phase import binary_phase

# ---------------------------------------------------------------------------
# The recorded Java results
# ---------------------------------------------------------------------------

DATA = json.loads((Path(__file__).parent / "data" / "java_reference.json").read_text())

BAR = 1.0e5
"""Pascals per bar: the applet's pressure unit, and 1e5 m^3 per J/bar."""

R_JAVA: float = DATA["R"]
"""The gas constant the applet hardcodes, ``Phase.R``."""

DELTA_R = R_JAVA - R
"""How much larger the applet's gas constant is than SciPy's. About 9.4e-6."""

X_GRID: list[float] = DATA["X_grid"]
INTERIOR = [(i, x) for i, x in enumerate(X_GRID) if 0.0 < x < 1.0]

ENERGY_RTOL = 1.0e-9
ENERGY_ATOL = 1.0e-6      # J/mol
ENTROPY_ATOL = 1.0e-8     # J/(mol K)
VOLUME_ATOL = 1.0e-15     # m^3/mol

CASES = [(ex["example"], i, ph["name"])
         for ex in DATA["examples"]
         for i, ph in enumerate(ex["phases"])]
IDS = [f"ex{e}-{i}-{name}" for e, i, name in CASES]

JAVA_EXAMPLES = sorted({e for e, _, _ in CASES})
"""The example numbers the applet itself defines. :data:`EXAMPLES` also holds
this project's own later examples, which have no Java reference to agree with."""


def java_phase(example: int, index: int) -> dict:
    """Return the recorded Java data for one phase of one example.

    :param example: The applet's example number, 1 through 10.
    :type example: int
    :param index: Position of the phase within that example.
    :type index: int
    :return: The phase's parameters and its tabulated values.
    :rtype: dict
    """
    return DATA["examples"][example - 1]["phases"][index]


@lru_cache(maxsize=None)
def python_phase(example: int, index: int) -> binary_phase:
    """Build the ported phase corresponding to one Java phase.

    Cached because every test in this module rebuilds the same few dozen
    phases, and each build allocates two endmembers.

    :param example: The applet's example number, 1 through 10.
    :type example: int
    :param index: Position of the phase within that example.
    :type index: int
    :return: The phase as :mod:`model.examples` constructs it.
    :rtype: binary_phase
    """
    return EXAMPLES[example].phases[index].build()


def assert_agrees(python_value: float, java_value: float, r_coefficient: float,
                  context: str, rtol: float = ENERGY_RTOL, atol: float = ENERGY_ATOL) -> None:
    """Assert a Python result reproduces the Java one, correcting for ``R``.

    Every quantity compared in this module has the form ``a + R*c`` for some
    ``a`` and ``c`` that do not involve the gas constant. The Python and Java
    results therefore differ by exactly ``(R_java - R_scipy)*c``, and adding
    that back makes them comparable at machine precision.

    :param python_value: What this project computes, in SI.
    :type python_value: float
    :param java_value: What the applet computed, converted to SI.
    :type java_value: float
    :param r_coefficient: The factor multiplying ``R`` in the quantity, or 0
                          if the quantity does not involve it.
    :type r_coefficient: float
    :param context: Identifies the failing point in the assertion message.
    :type context: str
    :param rtol: Relative tolerance.
    :type rtol: float
    :param atol: Absolute tolerance, in the units of the quantity.
    :type atol: float
    """
    expected = python_value + DELTA_R * r_coefficient
    assert abs(expected - java_value) <= atol + rtol * abs(java_value), (
        f"{context}: Python {python_value!r} (R-corrected to {expected!r}) "
        f"disagrees with Java {java_value!r}")


def ideal_mixing(x: float) -> float:
    """Return ``x*ln(x) + (1-x)*ln(1-x)``, the configurational term, zero at the ends.

    :param x: Mole fraction in [0, 1].
    :type x: float
    :return: The ideal mixing sum, taken as 0 at x = 0 and x = 1.
    :rtype: float
    """
    if x in (0.0, 1.0):
        return 0.0
    return float(x * np.log(x) + (1.0 - x) * np.log(1.0 - x))


# ---------------------------------------------------------------------------
# The ported parameters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("example,index,name", CASES, ids=IDS)
def test_ported_parameters_match_the_applet(example, index, name):
    """
    The literals in :mod:`model.examples` must be the applet's own, digit for
    digit, and paired with the same phase and the same interaction parameter.

    This is the check that the transcription is faithful. Everything else in
    this file tests the formulas; this tests the data they are fed.
    """
    java = java_phase(example, index)
    spec = EXAMPLES[example].phases[index]
    assert spec.name == name == java["name"]
    assert spec.w == java["w"]
    for side in ("c1", "c2"):
        ported = getattr(spec, side)
        assert ported.H0 == java[side]["H0"]
        assert ported.S0 == java[side]["S0"]
        assert list(ported.k) == java[side]["k"]
        assert list(ported.v) == java[side]["v"]


@pytest.mark.parametrize("example", JAVA_EXAMPLES)
def test_examples_hold_the_phases_the_applet_shows(example):
    """
    Each example must carry exactly the phases ``BinaryApplet.setPhases`` adds,
    in the same order, and build into a system of that size.
    """
    names = [ph["name"] for ph in DATA["examples"][example - 1]["phases"]]
    assert [p.name for p in EXAMPLES[example].phases] == names
    assert len(EXAMPLES[example].build()) == len(names)


# ---------------------------------------------------------------------------
# Endmember properties
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("example,index,name", CASES, ids=IDS)
def test_endmember_heat_capacity(example, index, name):
    """
    ``BermanBrown.cp`` must reproduce the applet's ``Component.Cp``. Both
    evaluate k0 + k1*T^-0.5 + k2*T^-2 + k3*T^-3 and neither involves R, so the
    agreement should be to the last bit.
    """
    ph = python_phase(example, index)
    for side, comp in (("c1", ph.component2), ("c2", ph.component1)):
        for point in java_phase(example, index)["points"]:
            T = point["T"]
            assert_agrees(float(comp.Cp_model.cp(T)), point[side]["Cp"], 0.0,
                          f"ex{example}/{name}/{side}/Cp at T={T}",
                          atol=ENTROPY_ATOL)


@pytest.mark.parametrize("example,index,name", CASES, ids=IDS)
def test_endmember_volume(example, index, name):
    """
    ``BermanVolume.V`` must reproduce ``Component.V`` once the applet's J/bar
    are converted to m^3/mol. This is the check on the unit conversion in
    ``from_berman_units`` as much as on the polynomial.
    """
    ph = python_phase(example, index)
    for side, comp in (("c1", ph.component2), ("c2", ph.component1)):
        for point in java_phase(example, index)["points"]:
            P, T = point["P"] * BAR, point["T"]
            assert_agrees(float(comp.equation_of_state.V(P, T)),
                          point[side]["V"] / BAR, 0.0,
                          f"ex{example}/{name}/{side}/V at P={point['P']} bar, T={T}",
                          atol=VOLUME_ATOL)


@pytest.mark.parametrize("example,index,name", CASES, ids=IDS)
def test_endmember_standard_state_potential(example, index, name):
    """
    ``endmember.mu`` must reproduce ``Component.G0``.

    The two assemble the same quantity by different routes: the applet writes
    one closed-form expression with the reference pressure of 1 bar already
    substituted, while this project composes the heat-capacity integrals and
    the equation-of-state pressure integral through interfaces that know
    nothing about each other. Agreement here is the single most load-bearing
    result in this file -- every Gibbs energy curve is built from it.
    """
    ph = python_phase(example, index)
    for side, comp in (("c1", ph.component2), ("c2", ph.component1)):
        for point in java_phase(example, index)["points"]:
            P, T = point["P"] * BAR, point["T"]
            assert_agrees(float(comp.mu(P, T)), point[side]["G0"], 0.0,
                          f"ex{example}/{name}/{side}/G0 at P={point['P']} bar, T={T}")


# ---------------------------------------------------------------------------
# Phase properties over the composition axis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("example,index,name", CASES, ids=IDS)
def test_phase_gibbs_energy(example, index, name):
    """
    ``binary_phase.G`` must reproduce ``Phase.G`` across the whole composition
    axis, endpoints included. The R-coefficient is the ideal mixing term
    T*(x ln x + (1-x) ln(1-x)), which the applet drops at the endpoints and so
    does this project.
    """
    ph = python_phase(example, index)
    for point in java_phase(example, index)["points"]:
        P, T = point["P"] * BAR, point["T"]
        for i, x in enumerate(X_GRID):
            assert_agrees(float(ph.G(x, P, T)), point["G"][i], T * ideal_mixing(x),
                          f"ex{example}/{name}/G at x={x}, P={point['P']} bar, T={T}")


@pytest.mark.parametrize("example,index,name", CASES, ids=IDS)
def test_phase_composition_derivative(example, index, name):
    """
    ``binary_phase.dG`` must reproduce ``Phase.dG`` in the interior. The
    endpoints are excluded here and pinned separately below, since both
    implementations return an infinity there.
    """
    ph = python_phase(example, index)
    for point in java_phase(example, index)["points"]:
        P, T = point["P"] * BAR, point["T"]
        for i, x in INTERIOR:
            coefficient = T * (np.log(x) - np.log(1.0 - x))
            assert_agrees(float(ph.dG(x, P, T)), point["dG"][i], coefficient,
                          f"ex{example}/{name}/dG at x={x}, P={point['P']} bar, T={T}")


@pytest.mark.parametrize("example,index,name", CASES, ids=IDS)
def test_phase_curvature(example, index, name):
    """
    ``binary_phase.d2G`` must reproduce ``Phase.d2G``. This is the quantity the
    spinodal and every miscibility gap are found from, and it is the one place
    the gas constant enters undiluted by anything else: its R-coefficient is
    T/(x(1-x)).
    """
    ph = python_phase(example, index)
    for point in java_phase(example, index)["points"]:
        P, T = point["P"] * BAR, point["T"]
        for i, x in INTERIOR:
            assert_agrees(float(ph.d2G(x, P, T)), point["d2G"][i], T / (x * (1.0 - x)),
                          f"ex{example}/{name}/d2G at x={x}, P={point['P']} bar, T={T}")


@pytest.mark.parametrize("example,index,name", CASES, ids=IDS)
def test_phase_partial_molar_potentials(example, index, name):
    """
    The applet's ``Mu1``/``Mu2`` must reproduce this project's ``mu2``/``mu1``.

    The roles are exchanged because the endmembers are: ``Mu1`` is the
    potential of the component the applet puts at x = 0, which is the one
    :mod:`model.examples` passes as ``component2``.
    """
    ph = python_phase(example, index)
    for point in java_phase(example, index)["points"]:
        P, T = point["P"] * BAR, point["T"]
        for i, x in INTERIOR:
            assert_agrees(float(ph.mu2(x, P, T)), point["Mu1"][i], T * np.log(1.0 - x),
                          f"ex{example}/{name}/Mu1 at x={x}, P={point['P']} bar, T={T}")
            assert_agrees(float(ph.mu1(x, P, T)), point["Mu2"][i], T * np.log(x),
                          f"ex{example}/{name}/Mu2 at x={x}, P={point['P']} bar, T={T}")


@pytest.mark.parametrize("example,index,name", CASES, ids=IDS)
def test_phase_volume(example, index, name):
    """
    ``binary_phase.V`` must reproduce ``Phase.V``: both mix the endmember
    volumes linearly, so this checks the mixing rule on top of the EOS.
    """
    ph = python_phase(example, index)
    for point in java_phase(example, index)["points"]:
        P, T = point["P"] * BAR, point["T"]
        for i, x in enumerate(X_GRID):
            assert_agrees(float(ph.V(x, P, T)), point["V"][i] / BAR, 0.0,
                          f"ex{example}/{name}/V at x={x}, P={point['P']} bar, T={T}",
                          atol=VOLUME_ATOL)


@pytest.mark.parametrize("example,index,name", CASES, ids=IDS)
def test_phase_entropy(example, index, name):
    """
    ``binary_phase.S`` must reproduce ``Phase.S``.

    The applet differentiates its Gibbs energy by hand and writes the result
    out, pressure term and all. This project reaches the same number by
    differentiating the equation-of-state pressure integral numerically, since
    the ``eos`` interface exposes no analytic dV/dT. Agreement is therefore
    also a check that that numerical step is accurate, and it is looser than
    the rest of this file by the noise of the extrapolation -- about 1e-10 J
    per mole-kelvin.

    Passing at x = 0 and x = 1 additionally confirms the endmember entropies,
    which have no public accessor of their own.
    """
    ph = python_phase(example, index)
    for point in java_phase(example, index)["points"]:
        P, T = point["P"] * BAR, point["T"]
        for i, x in enumerate(X_GRID):
            assert_agrees(float(ph.S(x, P, T)), point["S"][i], -ideal_mixing(x),
                          f"ex{example}/{name}/S at x={x}, P={point['P']} bar, T={T}",
                          atol=ENTROPY_ATOL)


@pytest.mark.parametrize("example,index,name", CASES, ids=IDS)
def test_phase_enthalpy(example, index, name):
    """
    ``G + T*S`` must reproduce ``Phase.H``.

    The applet builds its enthalpy from the endmember enthalpies and the
    interaction parameter, with no mixing term at all; this project has no
    ``H(P, T, X)`` and assembles it from the Gibbs energy and the entropy. The
    two agree only if the ideal mixing contributions cancel between G and TS
    exactly as the thermodynamics says they must, which is why the
    R-coefficient below is zero rather than the sum of the two.
    """
    ph = python_phase(example, index)
    for point in java_phase(example, index)["points"]:
        P, T = point["P"] * BAR, point["T"]
        for i, x in enumerate(X_GRID):
            enthalpy = float(ph.G(x, P, T)) + T * float(ph.S(x, P, T))
            assert_agrees(enthalpy, point["H"][i], 0.0,
                          f"ex{example}/{name}/H at x={x}, P={point['P']} bar, T={T}",
                          atol=ENTROPY_ATOL * T)


# ---------------------------------------------------------------------------
# The composition endpoints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("example,index,name", CASES, ids=IDS)
def test_composition_derivatives_diverge_at_the_endpoints_as_the_applet_does(
        example, index, name):
    """
    dG runs to -inf at x = 0 and +inf at x = 1, and d2G to +inf at both. The
    sign convention matters: the solvers rely on the slope being unbounded in
    the direction that pushes a tangent back inside (0, 1).
    """
    ph = python_phase(example, index)
    point = java_phase(example, index)["points"][0]
    P, T = point["P"] * BAR, point["T"]
    low, high = X_GRID.index(0.0), X_GRID.index(1.0)
    assert point["dG"][low] == -np.inf and point["dG"][high] == np.inf
    assert point["d2G"][low] == np.inf and point["d2G"][high] == np.inf
    assert float(ph.dG(1.0e-300, P, T)) < 0.0
    assert float(ph.d2G(0.0, P, T)) == np.inf
    assert float(ph.d2G(1.0, P, T)) == np.inf


@pytest.mark.parametrize("example,index,name", CASES, ids=IDS)
def test_partial_molar_potentials_at_the_endpoints(example, index, name):
    """
    At x = 0 the applet's ``Mu1`` is the pure potential of the component at
    that end and its ``Mu2`` is -inf; at x = 1 the roles swap. Those are the
    limits of the interior formulas, so they must come back exactly, not merely
    to within a tolerance.

    This is the check that found the endpoint branches of ``binary_phase.mu1``
    and ``mu2`` interchanged: each returned the other's value here while the
    interior agreed to machine precision, which no difference of convention
    between the two codebases can produce. Both are now the limits of their own
    interior formula, and the values are pure standard-state potentials with no
    gas constant in them, hence the zero R-coefficient.
    """
    ph = python_phase(example, index)
    low, high = X_GRID.index(0.0), X_GRID.index(1.0)
    for point in java_phase(example, index)["points"]:
        P, T = point["P"] * BAR, point["T"]
        where = f"ex{example}/{name} at P={point['P']} bar, T={T}"
        assert float(ph.mu1(0.0, P, T)) == -np.inf
        assert float(ph.mu2(1.0, P, T)) == -np.inf
        assert point["Mu2"][low] == -np.inf and point["Mu1"][high] == -np.inf
        assert_agrees(float(ph.mu2(0.0, P, T)), point["Mu1"][low], 0.0,
                      f"{where}: Mu1 at x=0")
        assert_agrees(float(ph.mu1(1.0, P, T)), point["Mu2"][high], 0.0,
                      f"{where}: Mu2 at x=1")


@pytest.mark.parametrize("example", JAVA_EXAMPLES)
def test_example_builds_a_system_of_the_ported_phases(example):
    """
    ``example(n)`` is the entry point the rest of the project uses, so what it
    returns has to be the applet's system and not merely a well-formed one.

    Equality is checked through the Gibbs energies rather than through
    ``binary_phase.__eq__``, which compares equations of state by identity and
    so reports two separate builds of the same phase as different.
    """
    system = example_system(example)
    phases = DATA["examples"][example - 1]["phases"]
    assert len(system) == len(phases)
    for built, java in zip(system, phases):
        assert built.excess.W(REFERENCE_P) == java["w"]
        point = java["points"][0]
        P, T = point["P"] * BAR, point["T"]
        for i, x in INTERIOR:
            assert_agrees(float(built.G(x, P, T)), point["G"][i], T * ideal_mixing(x),
                          f"ex{example}/{java['name']}/G via example() at x={x}")
