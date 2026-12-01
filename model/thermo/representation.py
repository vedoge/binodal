"""
Establishes whether a thermodynamic potential and a set of state variables has the following properties:

* **naturalness** (:func:`is_natural`) -- To establish whether the differential of the thermodynamic potential when expressed in these variables is exact
* **tangency** (:func:`tangency_valid`) -- whether a common-tangent imposes thermodynamic equilibrium;
* **curvature** (:func:`stable_curvature`) -- check the convexity.

"""

from __future__ import annotations

import sys
from enum import Enum
from typing import Iterable, Literal

type var = Literal["X", "P", "T", "V", "S"]
type potential = Literal["G", "F", "H", "U"]

NATURAL: dict[str, frozenset[str]] = {
    "G": frozenset({"X", "P", "T"}),
    "F": frozenset({"X", "T", "V"}),
    "H": frozenset({"X", "S", "P"}),
    "U": frozenset({"X", "S", "V"}),
}

VARIABLES: frozenset[str] = frozenset({"X", "P", "T", "V", "S"})

LEVER_RULE: frozenset[str] = frozenset({"S", "V", "X"})
"""Variables a two-phase mixture partitions between its phases.

A mixture of fractions ``f`` and ``1 - f`` has ``V = f V^a + (1 - f) V^b``, and
likewise for entropy and composition. A potential is therefore *linear* in
these across a two-phase region, which is what makes the equilibrium a lower
convex envelope and a tangent construction the way to find it.
"""

INTENSIVE: frozenset[str] = frozenset({"P", "T"})

STABLE_CURVATURE: dict[tuple[str, str], int] = {
    ("G", "X"): +1, ("G", "P"): -1, ("G", "T"): -1,
    ("F", "X"): +1, ("F", "V"): +1, ("F", "T"): -1,
    ("H", "X"): +1, ("H", "S"): +1, ("H", "P"): -1,
    ("U", "X"): +1, ("U", "S"): +1, ("U", "V"): +1,
}
"""Sign the second derivative takes in a stable phase, per potential and
variable. Stability is convexity in the *extensive* natural variables and
concavity in the *intensive* ones.
"""


class representation(Enum):
    "Object cleanly storing state of a set of variables"
    NATURAL = "natural"
    DERIVED = "derived"
    INVALID = "invalid"


def _named(variables: Iterable[str]) -> tuple[str, ...]:
    """Normalise an iterable of variable names to a tuple.

    :param variables: Variable names.
    :type variables: Iterable[str]
    :return: The same names as a tuple.
    :rtype: tuple[str, ...]
    """
    return tuple(variables)


def is_natural(potential: potential, axes: Iterable[str],
               fixed: Iterable[str]) -> bool:
    """Test whether axes and fixed variables make up the natural set exactly.

    The union is what is tested, not the axes alone. That is what catches the
    plausible-looking request for ``F`` against ``V`` at fixed ``P``: pressure
    is not natural to the Helmholtz energy, so holding it fixed couples volume
    and temperature instead of pinning one of them, and the one-parameter
    family the figure claims to draw is not well posed.

    :param potential: Potential symbol, one of "G", "F", "H", "U".
    :type potential: potential
    :param axes: Variables that vary across the figure.
    :type axes: Iterable[str]
    :param fixed: Variables held fixed.
    :type fixed: Iterable[str]
    :return: True if the union is exactly the potential's natural variables.
    :rtype: bool
    :raises KeyError: If the potential is not one of the four.
    """
    return NATURAL[potential] == set(axes) | set(fixed)


def tangency_valid(potential: potential, axes: Iterable[str],
                   fixed: Iterable[str]) -> bool:
    """Test whether a common-tangent construction is meaningful here.

    Strictly stronger than :func:`is_natural`, and derived rather than
    enumerated. Split the natural variables by how a two-phase mixture treats
    them: the :data:`LEVER_RULE` variables are partitioned between the phases,
    so the potential is linear in them and the equilibrium really is a lower
    convex envelope -- these must be the axes. The :data:`INTENSIVE` ones are
    equal across phases, so they must be the fixed slices. Since the union
    must already be the natural set, this fixes the valid construction
    uniquely for each potential:

    =========  =================  =================  =========================
    Potential  Axes (lever rule)  Fixed (intensive)  Construction
    =========  =================  =================  =========================
    G          X                  P, T               tangent line in X
    F          V, X               T                  tangent plane in (V, X)
    H          S, X               P                  tangent plane in (S, X)
    U          S, V, X            --                 hyperplane; not plottable
    =========  =================  =================  =========================

    The equilibrium conditions then fall out of the tangent plane instead of
    being imposed on it: equal ``dF/dV`` *is* ``P^a = P^b``, equal ``dF/dX``
    *is* ``(mu_1 - mu_2)^a = (mu_1 - mu_2)^b``, and the shared intercept gives
    the rest. ``F`` against ``T`` and ``X`` fails exactly here -- pinning ``V``
    forces both phases to one molar volume, violating the volume lever rule and
    leaving no slope along which mechanical equilibrium could be expressed at
    all.

    ``U`` has no intensive natural variable to hold fixed, so it admits no
    two-dimensional tangent construction at any arity.

    :param potential: Potential symbol, one of "G", "F", "H", "U".
    :type potential: potential
    :param axes: Variables that vary across the figure.
    :type axes: Iterable[str]
    :param fixed: Variables held fixed.
    :type fixed: Iterable[str]
    :return: True if a tangent construction is the equilibrium condition here.
    :rtype: bool
    :raises KeyError: If the potential is not one of the four.
    """
    return (set(axes) <= LEVER_RULE
            and set(fixed) <= INTENSIVE
            and is_natural(potential, axes, fixed))


def stable_curvature(potential: potential, variable: var) -> int:
    """Return the sign a stable phase's second derivative takes.

    :param potential: Potential symbol, one of "G", "F", "H", "U".
    :type potential: potential
    :param variable: Variable to differentiate twice with respect to.
    :type variable: var
    :return: +1 where stability means convexity, -1 where it means concavity.
    :rtype: int
    :raises KeyError: If the variable is not natural to the potential, in
        which case the second derivative carries no stability meaning.
    """
    return STABLE_CURVATURE[(potential, variable)]


def classify(potential: potential, axes: Iterable[str],
             fixed: Iterable[str]) -> representation:
    """Classify a requested variable combination.

    Arity is part of well-formedness, not a separate concern: one free
    variable draws a curve and two draw a surface, while zero describes a
    single number and three a four-dimensional object that a static figure
    has no slider to show.

    :param potential: Potential symbol, one of "G", "F", "H", "U".
    :type potential: potential
    :param axes: Variables that vary across the figure.
    :type axes: Iterable[str]
    :param fixed: Variables held fixed.
    :type fixed: Iterable[str]
    :return: NATURAL, DERIVED or INVALID.
    :rtype: representation
    """
    axis_names, fixed_names = _named(axes), _named(fixed)
    named = axis_names + fixed_names

    if potential not in NATURAL:
        return representation.INVALID
    if any(name not in VARIABLES for name in named):
        return representation.INVALID
    if len(set(named)) != len(named):
        return representation.INVALID
    if len(axis_names) not in (1, 2):
        return representation.INVALID

    if is_natural(potential, axis_names, fixed_names):
        return representation.NATURAL
    return representation.DERIVED


def validate(potential: potential, axes: Iterable[str], fixed: Iterable[str],
             *, allow_derived: bool = False) -> representation:
    """Classify a combination and refuse the ones that cannot be drawn honestly.

    Validate diagram specificationd. ``INVALID`` 
    raises. ``DERIVED`` raises too unless the caller has said they know.

    :param potential: Potential symbol, one of "G", "F", "H", "U".
    :type potential: potential
    :param axes: Variables that vary across the figure.
    :type axes: Iterable[str]
    :param fixed: Variables held fixed.
    :type fixed: Iterable[str]
    :param allow_derived: Accept a derived representation rather than raising.
    :type allow_derived: bool
    :return: The classification, NATURAL or DERIVED.
    :rtype: representation
    :raises ValueError: If the combination is invalid, or derived without
        ``allow_derived``.
    """
    kind = classify(potential, axes, fixed)
    axis_names, fixed_names = _named(axes), _named(fixed)

    if kind is representation.INVALID:
        raise ValueError(
            f"{potential} against {axis_names} at fixed {fixed_names} is not a "
            "representation: check that the potential and variables are known, "
            "that no variable is named twice, and that one or two variables "
            "vary (zero is a number, three has no slider to show it on).")

    if kind is representation.DERIVED and not allow_derived:
        natural = sorted(NATURAL[potential])
        raise ValueError(
            f"{potential} against {axis_names} at fixed {fixed_names} is a "
            f"derived representation, not a fundamental relation: the natural "
            f"variables of {potential} are {natural}. Pass allow_derived=True "
            "to draw it anyway, and label it as derived.")

    return kind


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
