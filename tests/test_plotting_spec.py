"""
Diagram specifications and the units rule (``plotting.spec``).

Headless throughout: nothing here needs a Wolfram kernel, or even the
``wolframclient`` library, because a specification is plain data validated
against :mod:`model.thermo.representation`.

Two things are worth pinning. That unit conversion round-trips and happens only
at the display boundary, since the project's SI rule is otherwise only a
convention that a single careless line could break. And that every
specification validates on construction, so there is no path to a figure that
skips the representation check.
"""

from __future__ import annotations

import numpy as np
import pytest

from model.thermo.representation import representation
from plotting.spec import (BAR, DEFAULTS, KELVIN, PA, Axis, MapSpec,
                           PotentialSpec, SectionSpec, Slice, StateSpec, Unit,
                           pad_range, parse)


class TestUnits:
    """Display units convert at the boundary and nowhere else."""

    def test_bar_round_trips_through_si(self):
        assert BAR.to_display(1.0e5) == pytest.approx(1.0)
        assert BAR.to_si(1.0) == pytest.approx(1.0e5)

    def test_conversion_is_its_own_inverse(self):
        for value in (1.0, 1.0e5, 2.0e9):
            assert BAR.to_si(BAR.to_display(value)) == pytest.approx(value)

    def test_an_si_unit_is_the_identity(self):
        assert PA.to_display(1234.0) == pytest.approx(1234.0)
        assert KELVIN.to_si(298.15) == pytest.approx(298.15)

    def test_a_range_is_stored_in_si_and_shown_in_its_unit(self):
        """The stored bounds stay SI however the axis is labelled."""
        axis = Axis("P", 1.0e5, 2.0e9, unit=BAR)
        assert axis.lo == 1.0e5
        assert axis.hi == 2.0e9
        assert axis.display_range() == pytest.approx((1.0, 20000.0))

    def test_samples_are_si(self):
        axis = Axis("P", 1.0e5, 3.0e5, n=3, unit=BAR)
        assert axis.samples() == pytest.approx([1.0e5, 2.0e5, 3.0e5])


class TestAxis:
    """Sampling, scales, and the ranges an axis refuses."""

    def test_linear_sampling(self):
        assert Axis("T", 0.0, 10.0, n=11).samples() == pytest.approx(
            np.linspace(0.0, 10.0, 11))

    def test_log_sampling(self):
        samples = Axis("P", 1.0, 1000.0, n=4, scale="log").samples()
        assert samples == pytest.approx([1.0, 10.0, 100.0, 1000.0])

    def test_a_descending_range_is_rejected(self):
        with pytest.raises(ValueError, match="ascending"):
            Axis("T", 10.0, 1.0)

    def test_a_single_sample_is_rejected(self):
        with pytest.raises(ValueError, match="two samples"):
            Axis("T", 1.0, 10.0, n=1)

    def test_a_log_axis_reaching_zero_is_rejected(self):
        with pytest.raises(ValueError, match="strictly positive"):
            Axis("P", 0.0, 10.0, scale="log")


class TestPadRange:
    """The Java ``fitGraph`` rule, including its degenerate case."""

    def test_an_eighth_of_the_span_is_added_at_each_end(self):
        assert pad_range(0.0, 8.0) == pytest.approx((-1.0, 9.0))

    def test_a_flat_range_is_widened_about_its_own_value(self):
        lo, hi = pad_range(5.0, 5.0)
        assert lo < 5.0 < hi

    def test_a_flat_range_at_zero_still_widens(self):
        lo, hi = pad_range(0.0, 0.0)
        assert lo < 0.0 < hi


class TestPotentialSpec:
    """Every specification validates its representation on construction."""

    def test_a_natural_representation_is_accepted(self):
        spec = PotentialSpec(potential="G", axes=(DEFAULTS["X"],),
                             value=DEFAULTS["G"],
                             fixed=(Slice("P", 1.0e5), Slice("T", 1000.0)))
        assert spec.kind is representation.NATURAL
        assert spec.tangency

    def test_a_natural_representation_without_a_tangent_construction(self):
        """G against P and T is natural, but nothing is partitioned to lever over."""
        spec = PotentialSpec(potential="G",
                             axes=(DEFAULTS["P"], DEFAULTS["T"]),
                             value=DEFAULTS["G"], fixed=(Slice("X", 0.5),))
        assert spec.kind is representation.NATURAL
        assert not spec.tangency

    def test_a_derived_representation_is_refused_by_default(self):
        with pytest.raises(ValueError, match="derived representation"):
            PotentialSpec(potential="G",
                          axes=(Axis("V", 1.0e-6, 1.0e-3),),
                          value=DEFAULTS["G"],
                          fixed=(Slice("T", 1000.0), Slice("X", 0.5)))

    def test_a_derived_representation_is_stamped_when_allowed(self):
        spec = PotentialSpec(potential="G",
                             axes=(Axis("V", 1.0e-6, 1.0e-3),),
                             value=DEFAULTS["G"],
                             fixed=(Slice("T", 1000.0), Slice("X", 0.5)),
                             allow_derived=True)
        assert spec.kind is representation.DERIVED
        assert not spec.tangency
        assert "derived" in spec.caption

    def test_the_caption_names_the_slices(self):
        spec = PotentialSpec(potential="G", axes=(DEFAULTS["X"],),
                             value=DEFAULTS["G"],
                             fixed=(Slice("P", 1.0e5, unit=BAR),
                                    Slice("T", 1000.0)))
        assert "P = 1 bar" in spec.caption
        assert "T = 1000 K" in spec.caption


class TestStateSpec:
    """The dependent variable is load-bearing."""

    def test_temperature_cannot_be_the_dependent_variable(self):
        with pytest.raises(ValueError, match="Temperature cannot be"):
            StateSpec(dependent="T",
                      axes=(Axis("P", 1.0e5, 1.0e6),),
                      value=Axis("T", 300.0, 1000.0))

    def test_pressure_as_the_dependent_variable_is_accepted(self):
        spec = StateSpec(dependent="P",
                         axes=(Axis("V", 1.0e-6, 1.0e-3, scale="log"),),
                         value=Axis("P", 1.0e5, 1.0e6))
        assert spec.dependent == "P"


class TestSectionSpec:
    """A section sweeps one intensive variable and fixes the other."""

    def test_a_temperature_sweep_at_fixed_pressure(self):
        spec = SectionSpec(sweep=DEFAULTS["T"], composition=DEFAULTS["X"],
                           fixed=Slice("P", 1.0e5))
        assert spec.sweep.var == "T"

    def test_sweeping_and_fixing_the_same_variable_is_rejected(self):
        with pytest.raises(ValueError, match="sweep and fix the same"):
            SectionSpec(sweep=DEFAULTS["T"], composition=DEFAULTS["X"],
                        fixed=Slice("T", 1000.0))

    def test_a_non_composition_second_axis_is_rejected(self):
        with pytest.raises(ValueError, match="composition"):
            SectionSpec(sweep=DEFAULTS["T"],
                        composition=Axis("V", 1.0e-6, 1.0e-3),
                        fixed=Slice("P", 1.0e5))


class TestMapSpec:
    """A map carries a marching step rather than a sample count."""

    def test_a_map_is_built_from_a_resolution(self):
        spec = MapSpec(x=DEFAULTS["T"], y=DEFAULTS["P"], resolution=(1.0, 1.0e5))
        assert spec.resolution == (1.0, 1.0e5)
        assert "univariant" in spec.families

    def test_a_non_positive_step_is_rejected(self):
        with pytest.raises(ValueError, match="positive"):
            MapSpec(x=DEFAULTS["T"], y=DEFAULTS["P"], resolution=(0.0, 1.0e5))


class TestParse:
    """The request grammar dispatches onto the four families."""

    def test_G_X_is_a_potential_curve(self):
        spec = parse("G-X")
        assert isinstance(spec, PotentialSpec)
        assert tuple(axis.var for axis in spec.axes) == ("X",)
        assert {slice_.var for slice_ in spec.fixed} == {"P", "T"}
        assert spec.tangency

    def test_G_P_T_is_a_potential_surface(self):
        spec = parse("G-P-T")
        assert isinstance(spec, PotentialSpec)
        assert tuple(axis.var for axis in spec.axes) == ("P", "T")
        assert {slice_.var for slice_ in spec.fixed} == {"X"}

    def test_F_T_V_is_a_potential_surface(self):
        spec = parse("F-T-V")
        assert isinstance(spec, PotentialSpec)
        assert tuple(axis.var for axis in spec.axes) == ("T", "V")
        assert {slice_.var for slice_ in spec.fixed} == {"X"}

    def test_P_T_is_a_map(self):
        assert isinstance(parse("P-T"), MapSpec)

    @pytest.mark.parametrize("name", ["T-X", "P-X"])
    def test_the_sections(self, name):
        spec = parse(name)
        assert isinstance(spec, SectionSpec)
        assert spec.sweep.var == name.split("-")[0]

    def test_P_T_V_is_a_state_diagram(self):
        spec = parse("P-T-V")
        assert isinstance(spec, StateSpec)
        assert spec.dependent == "P"

    def test_parsing_is_case_insensitive(self):
        assert isinstance(parse("g-x"), PotentialSpec)

    def test_an_empty_name_is_rejected(self):
        with pytest.raises(ValueError, match="Empty diagram name"):
            parse("")

    def test_an_unknown_name_is_rejected(self):
        with pytest.raises(ValueError, match="does not name a diagram"):
            parse("Q-Z")

    def test_a_potential_with_no_axes_is_rejected(self):
        with pytest.raises(ValueError, match="no axes"):
            parse("G")

    def test_F_T_X_parses_but_carries_no_tangent_construction(self):
        """Natural, and still not somewhere a tangent means anything."""
        spec = parse("F-T-X")
        assert spec.kind is representation.NATURAL
        assert not spec.tangency


class TestDefaults:
    """The applet's canonical panel ranges, held in one place."""

    def test_the_panel_ranges_are_the_applet_values(self):
        assert DEFAULTS["P"].display_range() == pytest.approx((1.0, 20000.0))
        assert DEFAULTS["T"].lo == pytest.approx(298.15)
        assert DEFAULTS["T"].hi == pytest.approx(4000.0)
        assert (DEFAULTS["X"].lo, DEFAULTS["X"].hi) == (0.0, 1.0)

    def test_gibbs_energy_is_the_autoscaling_panel(self):
        assert DEFAULTS["G"].autoscale
        assert not DEFAULTS["T"].autoscale
