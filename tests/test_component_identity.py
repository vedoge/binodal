"""
``endmember.__eq__``: when two components describe the same standard state.

Component equality is not a convenience. ``binary_phase.__eq__`` compares its
two endmembers, and ``tangent_list.between`` compares phases -- so whether a
tangent is found for the phase a caller asks about resolves, at the bottom, to
this comparison. Two endmembers built from the same models and the same
reference state must compare equal even though they are distinct objects,
because the phase they belong to may have been constructed twice.

The comparison has three parts -- the EOS, the Cp model, and the four reference
state numbers -- and each has to be able to veto. The EOS and Cp models are
compared with ``==``, which for classes that define no ``__eq__`` is identity;
that is a real constraint on callers and the tests below record it.
"""

from __future__ import annotations

import numpy as np
import pytest

from model.thermo.component import endmember
from model.thermo.eos.van_der_waals import VanDerWaals
from model.thermo.heat_capacity.haas_fisher import HaasFisher

P0, T0 = 1.0e5, 298.15
REFERENCE = np.array([P0, T0, -1.0e5, 200.0])

# Index into the reference-state array, by the name the constructor gives it.
FIELDS = {"P0": 0, "T0": 1, "H0": 2, "S0": 3}


@pytest.fixture
def shared_models() -> tuple[VanDerWaals, HaasFisher]:
    """One EOS object and one Cp object, shared so identity comparison succeeds."""
    return VanDerWaals(0.1370, 3.87e-5), HaasFisher(30.0, -100.0, -1.0e5, 1.0e7)


def test_an_endmember_equals_itself(comp_a):
    """Equality is reflexive."""
    assert comp_a == comp_a


def test_two_endmembers_over_the_same_models_and_state_are_equal(shared_models):
    """
    Separately constructed endmembers sharing models and reference state are the
    same component.

    This is the case that matters downstream: a phase rebuilt from the same
    ingredients has to be recognised as the phase a tangent was stored against.
    """
    eos_model, cp_model = shared_models
    assert (endmember(eos_model, cp_model, REFERENCE.copy())
            == endmember(eos_model, cp_model, REFERENCE.copy()))


def test_equality_is_symmetric(shared_models):
    """
    The reference state is compared with ``np.isclose``, whose tolerance is not
    symmetric in its two arguments in general. Pinned here because an asymmetric
    equality would make phase lookup depend on argument order.
    """
    eos_model, cp_model = shared_models
    first = endmember(eos_model, cp_model, REFERENCE.copy())
    shifted = REFERENCE.copy()
    shifted[3] += 1.0e-12
    second = endmember(eos_model, cp_model, shifted)
    assert (first == second) == (second == first)


@pytest.mark.parametrize("field", list(FIELDS))
def test_a_different_reference_state_is_a_different_component(shared_models, field):
    """
    Any of the four reference-state numbers can veto equality.

    Parametrised over all four because each enters ``mu`` differently -- H0 as
    an offset, S0 through -T*S0, P0 and T0 as integration limits -- and a
    comparison that dropped one would equate components whose chemical
    potentials differ everywhere.
    """
    eos_model, cp_model = shared_models
    baseline = endmember(eos_model, cp_model, REFERENCE.copy())

    perturbed = REFERENCE.copy()
    perturbed[FIELDS[field]] *= 1.5
    assert baseline != endmember(eos_model, cp_model, perturbed)


def test_a_different_equation_of_state_is_a_different_component(shared_models):
    """A component is defined by its EOS, so swapping it makes a different one."""
    eos_model, cp_model = shared_models
    baseline = endmember(eos_model, cp_model, REFERENCE.copy())
    other = endmember(VanDerWaals(0.2303, 4.31e-5),
                      cp_model, REFERENCE.copy())
    assert baseline != other


def test_a_different_heat_capacity_model_is_a_different_component(shared_models):
    """Likewise for the Cp model."""
    eos_model, cp_model = shared_models
    baseline = endmember(eos_model, cp_model, REFERENCE.copy())
    other = endmember(eos_model, HaasFisher(
        35.0, -150.0, -2.0e5, 2.0e7), REFERENCE.copy())
    assert baseline != other


def test_models_are_compared_by_identity_not_by_coefficients(shared_models):
    """
    Two separately constructed EOS objects with identical coefficients do *not*
    compare equal, because neither EOS nor Cp defines ``__eq__``.

    Recorded rather than endorsed. It means callers must share model objects
    between endmembers they intend to be equal -- which the fixtures in this
    suite and in ``conftest`` do -- and it is the most likely reason for a
    phase lookup that mysteriously finds nothing.
    """
    _, cp_model = shared_models
    first = endmember(VanDerWaals(0.1370, 3.87e-5),
                      cp_model, REFERENCE.copy())
    second = endmember(VanDerWaals(0.1370, 3.87e-5),
                       cp_model, REFERENCE.copy())
    assert first != second


@pytest.mark.parametrize("other", [None, 5, "endmember", object(), np.array([1.0])],
                         ids=["NoneType", "int", "str", "plain-object", "ndarray"])
def test_comparison_against_a_non_endmember_defers_to_python(comp_a, other):
    """
    ``__eq__`` returns NotImplemented for anything that is not an endmember.

    Returning False outright would assert inequality against objects this class
    knows nothing about, and would suppress the reflected comparison Python
    would otherwise try.
    """
    assert comp_a.__eq__(other) is NotImplemented


def test_the_deferred_comparison_still_answers_false(comp_a):
    """
    Returning NotImplemented does not leave the caller without an answer: Python
    falls back to identity, and the ``!=`` a caller writes still works.
    """
    assert comp_a != object()
    assert comp_a is not None


def test_equal_components_make_equal_phases(shared_models):
    """
    Component equality propagates to phase equality, which is the reason it
    exists: ``tangent_list.between`` resolves a phase lookup through it.
    """
    from model.thermo.phase import binary_phase

    from tests.conftest import constant_excess

    eos_model, cp_model = shared_models
    first = endmember(eos_model, cp_model, REFERENCE.copy())
    second = endmember(eos_model, cp_model, REFERENCE.copy())
    assert first == second
    assert binary_phase(first, first, constant_excess(12000.0)) == binary_phase(
        second, second, constant_excess(12000.0))


@pytest.mark.parametrize("field", sorted(FIELDS))
@pytest.mark.parametrize("relative_shift", [0.0, 1.0e-9, 5.0e-6, 2.0e-5, 1.0e-3])
def test_reference_state_tolerance_is_numpys_default(shared_models, field, relative_shift):
    """
    The reference-state comparison moved off ``np.isclose`` for speed but keeps
    its default tolerances. Every field must be judged equal or unequal exactly
    as ``np.isclose`` would judge it, on both sides of the 1e-5 relative bound.
    """
    eos_model, cp_model = shared_models
    shifted = REFERENCE.copy()
    index = FIELDS[field]
    shifted[index] *= 1.0 + relative_shift
    first = endmember(eos_model, cp_model, REFERENCE.copy())
    second = endmember(eos_model, cp_model, shifted)
    expected = bool(np.isclose(REFERENCE[index], shifted[index]))
    assert (first == second) == expected
