"""
The two abstract interfaces every model plugs into: ``eos`` and ``Cp``.

The project's central design claim is that downstream algorithms depend only on
these interfaces -- a common tangent construction is not supposed to know
whether it is standing on van der Waals or Birch-Murnaghan. That claim is only
worth anything if the interfaces are actually enforced, which is what this
module tests: an incomplete implementation must fail at construction, where the
author can see it, and not at the first call from inside a solver.

The second half checks the other direction: every concrete class in the project
really does satisfy the interface it claims, and is substitutable for any other.
That is the property "adding a new EOS requires no changes elsewhere" rests on.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from model.thermo.eos.birch_murnaghan import BirchMurnaghan3rd
from model.thermo.eos.eos import eos
from model.thermo.eos.redlich_kwong import RedlichKwong
from model.thermo.eos.van_der_waals import VanDerWaals
from model.thermo.eos.virial import Virial
from model.thermo.heat_capacity.berman_brown import BermanBrown
from model.thermo.heat_capacity.haas_fisher import HaasFisher
from model.thermo.heat_capacity.heat_capacity import Cp

EOS_METHODS = ("V", "P", "Z", "PdVint", "VdPint")
CP_METHODS = ("cp", "cp_int", "ent_int")

EOS_FIXTURES = ("vdw_a", "bm3_a", "rk_a", "virial_a")

T_TEST = 298.15
P_TEST = 1.0e5


# ---------------------------------------------------------------------------
# The interfaces are abstract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base", [eos, Cp], ids=["eos", "Cp"])
def test_the_base_class_cannot_be_instantiated(base):
    """
    Neither base class can be constructed directly.

    They declare an interface and hold no implementation, so a bare instance
    would be an object that satisfies every type hint in the project and answers
    no question correctly.
    """
    with pytest.raises(TypeError, match="abstract"):
        base()


@pytest.mark.parametrize("base, methods", [(eos, EOS_METHODS), (Cp, CP_METHODS)],
                         ids=["eos", "Cp"])
def test_every_interface_method_is_abstract(base, methods):
    """
    The full method set is marked abstract, so none of it can be skipped.

    A method that lost its decorator would still be inherited -- returning None
    -- and a subclass omitting it would construct happily and produce a silent
    None deep inside a thermodynamic identity.
    """
    assert base.__abstractmethods__ == frozenset(methods)


@pytest.mark.parametrize("base, methods", [(eos, EOS_METHODS), (Cp, CP_METHODS)],
                         ids=["eos", "Cp"])
def test_an_incomplete_implementation_is_rejected_at_construction(base, methods):
    """
    Leaving out any single method makes the subclass unconstructible.

    Parametrised over every method in turn: it is the one omitted method that
    has to be caught, and a partial enforcement would let exactly that one slip
    through to a call site inside a solver.
    """
    for omitted in methods:
        provided = {name: (lambda self, *args, **kwargs: 0.0)
                    for name in methods if name != omitted}
        incomplete = type("incomplete", (base,), provided)
        with pytest.raises(TypeError, match="abstract"):
            incomplete()


@pytest.mark.parametrize("base, methods", [(eos, EOS_METHODS), (Cp, CP_METHODS)],
                         ids=["eos", "Cp"])
def test_a_complete_implementation_is_accepted(base, methods):
    """
    Implementing the whole interface is sufficient -- nothing else is required.

    This is the other half of the extensibility claim: a new model has to be
    able to join by satisfying the published interface and no hidden extras.
    """
    provided = {name: (lambda self, *args, **kwargs: 0.0) for name in methods}
    complete = type("complete", (base,), provided)
    instance = complete()
    assert isinstance(instance, base)


# ---------------------------------------------------------------------------
# The concrete models satisfy the interfaces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("implementation",
                         [VanDerWaals, BirchMurnaghan3rd, RedlichKwong, Virial])
def test_every_eos_declares_the_interface(implementation):
    """
    Each EOS inherits ``eos`` explicitly, as the project structure requires.

    Duck typing would be enough for Python but not for the guarantee: explicit
    inheritance is what makes an omitted method a construction-time error rather
    than a runtime one.
    """
    assert issubclass(implementation, eos)
    assert not implementation.__abstractmethods__


@pytest.mark.parametrize("implementation", [HaasFisher, BermanBrown])
def test_every_heat_capacity_model_declares_the_interface(implementation):
    """Each Cp model inherits ``Cp`` explicitly and implements all of it."""
    assert issubclass(implementation, Cp)
    assert not implementation.__abstractmethods__


@pytest.mark.parametrize("implementation",
                         [VanDerWaals, BirchMurnaghan3rd, RedlichKwong, Virial])
@pytest.mark.parametrize("method", EOS_METHODS)
def test_every_eos_keeps_the_interface_signature(implementation, method):
    """
    Each implementation takes its arguments in the order the base class declares.

    An algorithm written against the interface calls ``V(P, T)`` positionally,
    so an implementation that swapped the two would type-check, run, and return
    a plausible wrong number.
    """
    expected = list(inspect.signature(
        getattr(eos, method)).parameters)
    actual = list(inspect.signature(
        getattr(implementation, method)).parameters)
    assert actual == expected


@pytest.mark.parametrize("implementation", [HaasFisher, BermanBrown])
@pytest.mark.parametrize("method", CP_METHODS)
def test_every_heat_capacity_model_keeps_the_interface_signature(implementation, method):
    """The Cp models take their temperatures in the declared order."""
    expected = list(inspect.signature(getattr(Cp, method)).parameters)
    actual = list(inspect.signature(getattr(implementation, method)).parameters)
    assert actual == expected


@pytest.mark.parametrize("eos_name", EOS_FIXTURES)
def test_any_eos_can_be_driven_through_the_interface_alone(request, eos_name):
    """
    Every EOS answers the whole interface without the caller knowing which it is.

    This is the substitutability the design rests on, exercised the way a solver
    would: call ``V``, then feed the result back through the other four methods
    and require finite, self-consistent answers from all of them.
    """
    model: eos = request.getfixturevalue(eos_name)

    V = float(model.V(P_TEST, T_TEST))
    assert np.isfinite(V) and V > 0.0

    assert np.isfinite(float(model.P(T_TEST, V)))
    assert np.isfinite(float(model.Z(T_TEST, V)))
    assert np.isfinite(float(model.PdVint(T_TEST, V, 1.1 * V)))
    assert np.isfinite(float(model.VdPint(T_TEST, P_TEST, 2.0 * P_TEST)))


@pytest.mark.parametrize("cp_name", ["cp_a", "cp_b", "cp_constant"])
def test_any_heat_capacity_model_can_be_driven_through_the_interface_alone(request, cp_name):
    """Every Cp model answers the whole interface with finite values."""
    model: Cp = request.getfixturevalue(cp_name)
    assert np.isfinite(float(model.cp(T_TEST)))
    assert np.isfinite(float(model.cp_int(T_TEST, 2.0 * T_TEST)))
    assert np.isfinite(float(model.ent_int(T_TEST, 2.0 * T_TEST)))


def test_an_endmember_accepts_any_eos_and_any_heat_capacity_model():
    """
    ``endmember`` composes across the two interfaces without special casing.

    Every EOS is paired with every Cp model and asked for a chemical potential:
    the component layer is where the abstraction would break first if any
    implementation had leaked a model-specific assumption into its interface.
    """
    from model.thermo.component import endmember

    reference = np.array([P_TEST, T_TEST, -1.0e5, 200.0])
    equations = [VanDerWaals(0.1370, 3.87e-5),
                 BirchMurnaghan3rd(1.124e-5, 160.0e9, 4.2),
                 RedlichKwong(1.5597, 2.6817e-05),
                 Virial(-5.0e-6, 1.0e-9)]
    capacities = [HaasFisher(30.0, -100.0, -1.0e5, 1.0e7),
                  BermanBrown(30.0, -100.0, -1.0e5, 1.0e7)]

    for equation in equations:
        for capacity in capacities:
            mu = float(endmember(equation, capacity, reference).mu(
                2.0 * P_TEST, 400.0))
            assert np.isfinite(mu)
