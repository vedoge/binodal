"""
The validity rules for thermodynamic representations
(``model.thermo.representation``).

Three claims are under test, one per check the module makes. That naturalness
is tested over the axes *and* the fixed variables together, since testing the
axes alone would wave through the ill-posed requests. That tangency is strictly
stronger than naturalness, and comes out of the lever rule rather than a
hand-written list. And that stability curvature is signed per variable rather
than assumed positive everywhere.
"""

from __future__ import annotations

import pytest

from model.thermo.representation import (INTENSIVE, LEVER_RULE, NATURAL,
                                         classify, is_natural,
                                         representation, stable_curvature,
                                         tangency_valid, validate)


class TestNaturalness:
    """Check 1: axes and fixed variables together must be the natural set."""

    @pytest.mark.parametrize("potential, axes, fixed", [
        ("G", ("X",), ("P", "T")),
        ("G", ("P", "T"), ("X",)),
        ("F", ("T", "V"), ("X",)),
        ("F", ("V", "X"), ("T",)),
        ("H", ("S", "X"), ("P",)),
        ("U", ("S", "V"), ("X",)),
    ])
    def test_the_natural_combinations_are_accepted(self, potential, axes, fixed):
        assert is_natural(potential, axes, fixed)
        assert classify(potential, axes, fixed) is representation.NATURAL

    def test_F_against_V_at_fixed_P_is_not_natural(self):
        """The case that testing the axes alone would have let through.

        Pressure is not natural to the Helmholtz energy, so holding it fixed
        couples V and T rather than pinning one, and the one-parameter family
        the figure claims to draw is ill posed. The axes on their own (V) look
        perfectly natural, which is exactly why the union is what is tested.
        """
        assert not is_natural("F", ("V",), ("P",))
        assert classify("F", ("V",), ("P",)) is representation.DERIVED

    def test_G_against_V_is_derived(self):
        assert classify("G", ("V",), ("T", "X")) is representation.DERIVED


class TestTangency:
    """Check 2: tangency is stronger than naturalness, and is derived."""

    @pytest.mark.parametrize("potential, axes, fixed", [
        ("G", ("X",), ("P", "T")),
        ("F", ("V", "X"), ("T",)),
        ("H", ("S", "X"), ("P",)),
    ])
    def test_the_valid_constructions_are_accepted(self, potential, axes, fixed):
        assert tangency_valid(potential, axes, fixed)

    def test_F_against_T_and_X_is_natural_but_carries_no_tangent(self):
        """Natural, yet no tangent construction exists on it.

        Pinning V forces both phases to one molar volume, violating the volume
        lever rule, so there is no slope along which mechanical equilibrium
        could even be expressed. This pair -- natural but not tangent-valid --
        is the whole reason the two checks are separate.
        """
        assert is_natural("F", ("T", "X"), ("V",))
        assert not tangency_valid("F", ("T", "X"), ("V",))

    def test_G_against_P_and_T_is_natural_but_carries_no_tangent(self):
        """Both axes are intensive, so nothing is partitioned to lever over."""
        assert is_natural("G", ("P", "T"), ("X",))
        assert not tangency_valid("G", ("P", "T"), ("X",))

    def test_U_admits_no_two_dimensional_tangent_construction(self):
        """U has no intensive natural variable, so nothing can be held fixed."""
        for axes, fixed in [(("S", "V"), ("X",)), (("S", "X"), ("V",)),
                            (("V", "X"), ("S",))]:
            assert not tangency_valid("U", axes, fixed)

    def test_the_lever_rule_and_intensive_sets_are_disjoint(self):
        """A variable is either partitioned between phases or shared, not both."""
        assert not (LEVER_RULE & INTENSIVE)

    def test_tangency_implies_naturalness(self):
        """The predicate really is strictly stronger, not merely different."""
        variables = ["X", "P", "T", "V", "S"]
        for potential in NATURAL:
            for axis in variables:
                for held in variables:
                    if axis == held:
                        continue
                    if tangency_valid(potential, (axis,), (held,)):
                        assert is_natural(potential, (axis,), (held,))


class TestCurvature:
    """Check 3: stability is convexity in extensive, concavity in intensive."""

    @pytest.mark.parametrize("potential, variable", [
        ("G", "X"), ("F", "X"), ("F", "V"), ("H", "S"),
        ("U", "S"), ("U", "V"), ("H", "X"), ("U", "X"),
    ])
    def test_extensive_variables_are_convex(self, potential, variable):
        assert stable_curvature(potential, variable) == +1

    @pytest.mark.parametrize("potential, variable", [
        ("G", "P"), ("G", "T"), ("F", "T"), ("H", "P"),
    ])
    def test_intensive_variables_are_concave(self, potential, variable):
        assert stable_curvature(potential, variable) == -1

    def test_every_natural_pair_has_a_curvature_sign(self):
        for potential, variables in NATURAL.items():
            for variable in variables:
                assert stable_curvature(potential, variable) in (+1, -1)

    def test_a_variable_outside_the_natural_set_has_no_sign(self):
        """Curvature in a non-natural variable carries no stability meaning."""
        with pytest.raises(KeyError):
            stable_curvature("G", "V")


class TestArity:
    """Zero and three free variables are rejected; one and two are drawable."""

    def test_zero_axes_is_invalid(self):
        assert classify("G", (), ("X", "P", "T")) is representation.INVALID

    def test_three_axes_is_invalid(self):
        assert classify("G", ("X", "P", "T"), ()) is representation.INVALID

    def test_one_axis_is_a_curve(self):
        assert classify("G", ("X",), ("P", "T")) is representation.NATURAL

    def test_two_axes_is_a_surface(self):
        assert classify("F", ("T", "V"), ("X",)) is representation.NATURAL


class TestMalformedRequests:
    """Unknown names and repeated variables are not representations."""

    def test_an_unknown_potential_is_invalid(self):
        assert classify("Q", ("X",), ("P", "T")) is representation.INVALID

    def test_an_unknown_variable_is_invalid(self):
        assert classify("G", ("rho",), ("P", "T")) is representation.INVALID

    def test_a_repeated_variable_is_invalid(self):
        assert classify("G", ("X",), ("X", "P")) is representation.INVALID


class TestValidate:
    """The gate: INVALID always raises, DERIVED raises unless allowed."""

    def test_a_natural_request_passes(self):
        assert validate("G", ("X",), ("P", "T")) is representation.NATURAL
        assert validate("F", ("T", "V"), ("X",)) is representation.NATURAL

    def test_a_derived_request_is_refused_by_default(self):
        with pytest.raises(ValueError, match="derived representation"):
            validate("G", ("V",), ("T", "X"))

    def test_a_derived_request_passes_when_allowed(self):
        assert validate("G", ("V",), ("T", "X"),
                        allow_derived=True) is representation.DERIVED

    def test_an_invalid_request_raises_even_when_derived_is_allowed(self):
        with pytest.raises(ValueError, match="not a representation"):
            validate("G", ("X", "P", "T"), (), allow_derived=True)
