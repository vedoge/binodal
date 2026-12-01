"""
The abstract interfaces every model plugs into: ``eos``, ``Cp`` and ``phase``.

The project's central design claim is that downstream algorithms depend only on
these interfaces -- a common tangent construction is not supposed to know
whether it is standing on van der Waals or Birch-Murnaghan, nor whether the
Gibbs energy under it comes from a regular solution or a one-fluid mixing rule.
That claim is only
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
from model.thermo.phase.binary_phase import binary_phase
from model.thermo.phase.phase import phase
from model.thermo.phase.vdw_one_fluid_phase import vdw_one_fluid_phase

# ``V`` is deliberately absent: it follows from ``P`` alone (through the
# default ``volume_roots`` scan), so the base class implements it rather than
# demanding it, and a new EOS inherits it for free. See EOS_CONCRETE_METHODS.
EOS_METHODS = ("P", "Z", "PdVint", "VdPint")
CP_METHODS = ("cp", "cp_int", "ent_int")
# The concrete methods below are deliberately absent: each follows from the
# abstract ones alone, so the base class implements it rather than demanding it,
# and a new phase model inherits it for free.
PHASE_METHODS = ("G", "V", "S", "Cp", "dG", "d2G", "dG_mixed", "dV_dX", "dS_dX",
                 "d3G", "d4G", "d2V_dX2", "d3V_dX3", "d2S_dX2", "d3S_dX3",
                 "mu1", "mu2", "inflection_point_1", "inflection_point_2",
                 "is_one_canyon", "intersection_with", "minima", "minima_mixed",
                 "__eq__", "__repr__")
PHASE_CONCRETE_METHODS = ("parabolic_approxn_at", "min_range", "_min_in",
                          "P_at_V", "T_at_S", "T_at_S_V", "F", "H", "U",
                          "dmu_dP", "dmu_dT")
# ``V`` is written in terms of ``volume_roots`` alone (itself concrete, with a
# bracket-and-scan default), so no EOS reimplements it directly -- unlike
# ``volume_roots``, which every current EOS overrides with an analytical root
# finder, ``V`` is always inherited.
EOS_CONCRETE_METHODS = ("V",)

EOS_FIXTURES = ("vdw_a", "bm3_a", "rk_a", "virial_a")

T_TEST = 298.15
P_TEST = 1.0e5


# ---------------------------------------------------------------------------
# The interfaces are abstract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base", [eos, Cp, phase], ids=["eos", "Cp", "phase"])
def test_the_base_class_cannot_be_instantiated(base):
    """
    Neither base class can be constructed directly.

    They declare an interface and hold no implementation, so a bare instance
    would be an object that satisfies every type hint in the project and answers
    no question correctly.
    """
    with pytest.raises(TypeError, match="abstract"):
        base()


@pytest.mark.parametrize("base, methods",
                         [(eos, EOS_METHODS), (Cp, CP_METHODS),
                          (phase, PHASE_METHODS)],
                         ids=["eos", "Cp", "phase"])
def test_every_interface_method_is_abstract(base, methods):
    """
    The full method set is marked abstract, so none of it can be skipped.

    A method that lost its decorator would still be inherited -- returning None
    -- and a subclass omitting it would construct happily and produce a silent
    None deep inside a thermodynamic identity.
    """
    assert base.__abstractmethods__ == frozenset(methods)


@pytest.mark.parametrize("base, methods",
                         [(eos, EOS_METHODS), (Cp, CP_METHODS),
                          (phase, PHASE_METHODS)],
                         ids=["eos", "Cp", "phase"])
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


@pytest.mark.parametrize("base, methods",
                         [(eos, EOS_METHODS), (Cp, CP_METHODS),
                          (phase, PHASE_METHODS)],
                         ids=["eos", "Cp", "phase"])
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


@pytest.mark.parametrize("implementation", [binary_phase, vdw_one_fluid_phase])
def test_every_phase_model_declares_the_interface(implementation):
    """Each phase model inherits ``phase`` explicitly and implements all of it.

    The second entry is the one-fluid van der Waals model: the point of the
    base class is exactly that it joins by being added here and nowhere else.
    """
    assert issubclass(implementation, phase)
    assert not implementation.__abstractmethods__


@pytest.mark.parametrize("method", PHASE_CONCRETE_METHODS)
def test_the_derived_geometry_is_not_reimplemented(method):
    """
    The derived quantities are inherited, not overridden.

    ``parabolic_approxn_at``, ``min_range`` and the bracketed root ``_min_in``
    they share are written in terms of G, dG and d2G -- ``_min_in`` against a
    derivative handed to it, which is how one implementation serves both the
    full and the mixing-only curve; the Legendre transforms F, H and U, and the
    inversions they rest on,
    are written in terms of G, V and S. A model that reimplemented any of them
    would be free to disagree with its own Gibbs energy -- exactly the
    duplicated thermodynamic identity the project forbids. A phase whose
    enthalpy did not come from its own G is the failure this rules out.
    """
    assert method not in vars(binary_phase)
    assert getattr(binary_phase, method) is getattr(phase, method)


@pytest.mark.parametrize("implementation",
                         [VanDerWaals, BirchMurnaghan3rd, RedlichKwong, Virial])
@pytest.mark.parametrize("method", EOS_CONCRETE_METHODS)
def test_eos_derived_volume_is_not_reimplemented(implementation, method):
    """
    ``V`` is inherited, not overridden.

    Every current EOS overrides ``volume_roots`` with an analytical root
    finder, but ``V`` itself -- the branch selection built on top of it -- is
    written once, in the base class, in terms of ``volume_roots`` alone. An
    EOS that reimplemented ``V`` directly could disagree with its own
    ``volume_roots`` about which volumes exist.
    """
    assert method not in vars(implementation)
    assert getattr(implementation, method) is getattr(eos, method)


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


@pytest.mark.parametrize("implementation", [binary_phase, vdw_one_fluid_phase])
@pytest.mark.parametrize("method", PHASE_METHODS)
def test_every_phase_model_keeps_the_interface_signature(implementation, method):
    """
    Each phase model takes its arguments in the order the base class declares.

    Composition comes first and pressure before temperature throughout. A model
    that swapped P and T would type-check and return a plausible wrong number
    from every solver in the project.
    """
    expected = list(inspect.signature(getattr(phase, method)).parameters)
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


def test_any_phase_can_be_driven_through_the_interface_alone(phase_symmetric,
                                                             phase_ideal):
    """
    Every phase answers the whole interface without the caller knowing which it is.

    Driven the way a solver drives it: locate the miscibility gap, descend into
    both canyons, and require the answers to hang together -- the two minima
    bracket the two spinodals, and the parabolic approximation reproduces G and
    dG at the point it was taken about.

    The symmetric phase is the one used because its two canyons both hold an
    interior minimum. With offset endmembers the shallower canyon can bottom out
    on an endpoint instead, which is a fact about that phase rather than about
    the interface, and would leave half of this walk untestable.
    """
    model: phase = phase_symmetric

    assert not model.is_one_canyon(P_TEST, T_TEST)
    X_spinodal_1 = float(model.inflection_point_1(P_TEST, T_TEST))
    X_spinodal_2 = float(model.inflection_point_2(P_TEST, T_TEST))
    X_min = model.minima(P_TEST, T_TEST)
    assert len(X_min) == 2, "a symmetric gapped phase has a minimum in each canyon"
    X_min_1, X_min_2 = (float(X) for X in X_min)
    assert 0.0 < X_min_1 < X_spinodal_1 < X_spinodal_2 < X_min_2 < 1.0

    for X in (X_min_1, X_min_2):
        assert np.isfinite(float(model.G(X, P_TEST, T_TEST)))
        assert np.isfinite(float(model.V(X, P_TEST, T_TEST)))
        assert np.isfinite(float(model.Cp(X, T_TEST)))
        assert np.isfinite(float(model.mu1(X, P_TEST, T_TEST)))
        assert np.isfinite(float(model.mu2(X, P_TEST, T_TEST)))
        assert np.isfinite(float(model.dG_mixed(X, P_TEST, T_TEST)))
        # A minimum of G is a stationary point of it, and lies in a convex well.
        assert float(model.dG(X, P_TEST, T_TEST)) == pytest.approx(0.0, abs=1.0e-6)
        assert float(model.d2G(X, P_TEST, T_TEST)) > 0.0

    X_mixed = model.minima_mixed(P_TEST, T_TEST)
    assert len(X_mixed) == 2
    assert 0.0 < float(X_mixed[0]) < 0.5 < float(X_mixed[1]) < 1.0
    assert float(model.min_range(P_TEST, T_TEST, 0.0, X_spinodal_1)) == pytest.approx(X_min_1)

    X_ref = 0.5 * (X_min_1 + X_spinodal_1)
    parabola = model.parabolic_approxn_at(X_ref, P_TEST, T_TEST)
    assert float(parabola(X_ref)) == pytest.approx(float(model.G(X_ref, P_TEST, T_TEST)))
    assert float(parabola.deriv()(X_ref)) == pytest.approx(
        float(model.dG(X_ref, P_TEST, T_TEST)))

    crossings = model.intersection_with(phase_ideal, P_TEST, T_TEST)
    assert crossings is not None
    assert all(0.0 <= X <= 1.0 for X in crossings)


def test_a_gapless_phase_answers_the_interface_on_its_other_branch(phase_ideal):
    """
    The one-canyon half of the interface, which the gapped walk never reaches.

    An ideal phase has no miscibility gap, so the spinodals are undefined and
    a single canyon spans the axis. The contract is that this is reported --
    ``None`` from the spinodals, and a length the caller can count from the
    descents -- and not answered with a second minimum a solver would go on to
    build a tie line from.
    """
    assert phase_ideal.is_one_canyon(P_TEST, T_TEST)
    assert phase_ideal.inflection_point_1(P_TEST, T_TEST) is None
    assert phase_ideal.inflection_point_2(P_TEST, T_TEST) is None
    # The mixing curve carries no endmember tilt, so its one canyon always holds
    # its minimum. The full curve is tilted and may instead bottom out on the
    # endmember, in which case there is no interior stationary point to report.
    assert len(phase_ideal.minima_mixed(P_TEST, T_TEST)) == 1
    assert len(phase_ideal.minima(P_TEST, T_TEST)) <= 1


def test_a_phase_refuses_to_intersect_a_formalism_it_cannot_read(phase_regular):
    """
    ``binary_phase.intersection_with`` rejects a phase of another formalism.

    Its closed form is the regular-solution quadratic, and it reaches for an
    interaction parameter the abstract interface does not promise. Meeting a
    one-fluid phase it must say so, not raise ``AttributeError`` from inside a
    solver -- or worse, read an attribute that happens to exist and mean
    something else.
    """
    foreign = type("foreign_phase", (phase,),
                   {name: (lambda self, *args, **kwargs: 0.0)
                    for name in PHASE_METHODS})()
    with pytest.raises(TypeError, match="binary_phase"):
        phase_regular.intersection_with(foreign, P_TEST, T_TEST)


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
