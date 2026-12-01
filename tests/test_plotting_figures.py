"""
Turning a diagram specification and model output into a
:class:`~plotting.drawing.drawing` (``plotting.figures``).

Needs neither ``wolframclient`` nor ``matplotlib``: :mod:`plotting.figures`
imports no renderer, so every assertion here is made directly on the
renderer-neutral record -- curve counts, :class:`~plotting.drawing.Family`
tags, dashing, and that values are already in *display* units (a pressure
near ``1e-2``-``2e4`` bar, not ``1e3``-``2e9`` Pa).
"""

from __future__ import annotations

import numpy as np
import pytest

from model.curves.track import Point, Track
from model.examples import example
from model.solvers import sweep_isobaric_section
from model.solvers.section import tie_line
from plotting import figures
from plotting.drawing import Family
from plotting.spec import Axis, DEFAULTS, MapSpec, PotentialSpec, Slice, parse


def _gx_spec(P: float = 1.0e5, T: float = 700.0) -> PotentialSpec:
    """Build a plain G-X spec at a given state point."""
    return PotentialSpec(
        potential="G", axes=(DEFAULTS["X"],), value=DEFAULTS["G"],
        fixed=(Slice("P", P), Slice("T", T)))


class TestPotentialCurveFigure:
    """The G-X panel: phase curves plus their common tangent(s)."""

    def test_rejects_a_potential_other_than_g(self):
        # F's natural variables are X, T, V, so this is a valid (natural)
        # spec -- just not the one potential_curve_figure draws.
        spec = PotentialSpec(potential="F", axes=(DEFAULTS["X"],),
                             value=Axis("F", -1.0e6, 1.0e6, autoscale=True),
                             fixed=(Slice("T", 700.0),
                                    Slice("V", 2.0e-5)))
        with pytest.raises(NotImplementedError):
            figures.potential_curve_figure(spec, example(1))

    def test_rejects_more_than_one_axis(self):
        spec = PotentialSpec(potential="G", axes=(DEFAULTS["X"], DEFAULTS["P"]),
                             value=DEFAULTS["G"], fixed=(Slice("T", 700.0),))
        with pytest.raises(NotImplementedError):
            figures.potential_curve_figure(spec, example(1))

    def test_draws_one_curve_per_phase(self):
        sys = example(6)  # three phases
        d = figures.potential_curve_figure(_gx_spec(), sys)
        phase_curves = [c for c in d.curves if c.family is Family.PHASE]
        assert len(phase_curves) == len(sys)

    def test_composition_values_are_in_display_units(self):
        sys = example(6)
        d = figures.potential_curve_figure(_gx_spec(), sys)
        for c in d.curves:
            assert c.x.min() >= 0.0 and c.x.max() <= 1.0

    def test_a_tangent_is_drawn_when_one_exists(self):
        # Example 1 has a single self-tangent (miscibility gap) at low T.
        sys = example(1)
        d = figures.potential_curve_figure(_gx_spec(T=300.0), sys)
        assert any(c.family is Family.TANGENT for c in d.curves)

    def test_metastable_false_omits_metastable_curves(self):
        sys = example(6)
        with_meta = figures.potential_curve_figure(_gx_spec(T=1200.0), sys, metastable=True)
        without_meta = figures.potential_curve_figure(_gx_spec(T=1200.0), sys, metastable=False)
        n_with = sum(1 for c in with_meta.curves if c.family is Family.METASTABLE)
        n_without = sum(1 for c in without_meta.curves if c.family is Family.METASTABLE)
        assert n_with >= n_without
        assert n_without == 0

    def test_metastable_curves_are_dashed(self):
        sys = example(6)
        d = figures.potential_curve_figure(_gx_spec(T=1200.0), sys, metastable=True)
        for c in d.curves:
            if c.family is Family.METASTABLE:
                assert c.dashed
            else:
                assert not c.dashed

    def test_empty_system_raises(self):
        from model.thermo.system import binary_system
        with pytest.raises(ValueError):
            figures.potential_curve_figure(_gx_spec(), binary_system())


class TestSectionFigure:
    """The T-X / P-X panels: field edges from a real section sweep."""

    def test_draws_the_boundaries_of_a_real_sweep(self):
        spec = parse("T-X")
        sys = example(2)  # continuous solution, one simple two-phase loop
        sec = sweep_isobaric_section(sys, spec.fixed.value,
                                     (spec.sweep.lo, spec.sweep.hi), 25)
        d = figures.section_figure(spec, sec)
        assert len(d.curves) > 0
        assert all(c.family is Family.COINCIDENCE for c in d.curves)

    def test_temperature_values_are_in_kelvin_not_something_else(self):
        spec = parse("T-X")
        sys = example(2)
        sec = sweep_isobaric_section(sys, spec.fixed.value,
                                     (spec.sweep.lo, spec.sweep.hi), 25)
        d = figures.section_figure(spec, sec)
        for c in d.curves:
            assert c.y.min() >= 200.0 and c.y.max() <= 5000.0

    def test_a_sweep_with_no_boundaries_still_builds(self):
        spec = parse("T-X")
        from model.thermo.system import binary_system
        sec = sweep_isobaric_section(binary_system(*[example(1)[0]]),
                                     spec.fixed.value,
                                     (spec.sweep.lo, spec.sweep.hi), 5)
        # Must not raise, whatever edges (if any) a single-phase sweep finds.
        figures.section_figure(spec, sec)


class TestTieLineSample:
    """Thinning a section's chords down to a drawable number of steps.

    The only genuinely new algorithm tie lines introduce, and the only place a
    plausible-looking implementation is wrong: a sweep's steps are *not*
    evenly spaced, because ``section._refine`` inserts extra ones wherever a
    field edge begins, so striding the step index piles the chords onto those
    refinements. These tests are written to fail such a stride.

    Driven by a stub rather than a real sweep: ``_tie_line_sample`` reads
    nothing but ``sec.tie_lines()``, and a stub is what lets the step spacing
    be made pathological on purpose.
    """

    class _stub:
        """A stand-in section holding chords at chosen swept values."""

        def __init__(self, values, per_step=1):
            self._lines = [tie_line(X1=0.2, X2=0.8, value=v, phases=(0, 1))
                           for v in values for _ in range(per_step)]

        def tie_lines(self):
            return list(self._lines)

    # Ten steps spread over the axis, then thirty crammed into its last
    # hundredth -- the shape `_refine` leaves behind when a field opens near
    # the top of a sweep.
    _SPREAD = [float(v) for v in range(10)]
    _CLUSTER = [9.0 + 0.001 * (i + 1) for i in range(30)]

    def test_selection_does_not_pile_onto_a_refinement_cluster(self):
        """Evenly spaced *targets*, not an evenly spaced index.

        Three quarters of the steps here sit inside the top hundredth of the
        axis. An every-k-th stride would therefore draw most of its chords
        there and leave the rest of the axis bare; picking the step nearest
        each of five evenly spaced targets cannot.
        """
        sec = self._stub(self._SPREAD + self._CLUSTER)
        chosen = {line.value for line in figures._tie_line_sample(sec, 5)}

        assert len(chosen) == 5
        from_cluster = [v for v in chosen if v > 9.0]
        assert len(from_cluster) <= 2, (
            f"{len(from_cluster)} of 5 chords fell in the refinement cluster; "
            "the selection is following the step index, not the swept value")
        # And the low end of the axis is still represented.
        assert min(chosen) == pytest.approx(0.0)

    def test_the_full_swept_range_is_spanned(self):
        sec = self._stub(self._SPREAD + self._CLUSTER)
        chosen = sorted({line.value for line in figures._tie_line_sample(sec, 6)})
        assert chosen[0] == pytest.approx(0.0)
        assert chosen[-1] == pytest.approx(max(self._CLUSTER))

    def test_a_selected_step_contributes_every_one_of_its_chords(self):
        """Steps are selected whole, so a three-phase step is never half-drawn."""
        sec = self._stub(self._SPREAD, per_step=3)
        sample = figures._tie_line_sample(sec, 4)
        counts: dict[float, int] = {}
        for line in sample:
            counts[line.value] = counts.get(line.value, 0) + 1
        assert set(counts.values()) == {3}

    def test_a_count_at_or_above_the_step_count_keeps_everything(self):
        sec = self._stub(self._SPREAD)
        assert len(figures._tie_line_sample(sec, 10)) == 10
        assert len(figures._tie_line_sample(sec, 99)) == 10

    def test_a_non_positive_count_draws_nothing(self):
        sec = self._stub(self._SPREAD)
        assert figures._tie_line_sample(sec, 0) == []
        assert figures._tie_line_sample(sec, -1) == []

    def test_an_empty_section_samples_to_nothing(self):
        assert figures._tie_line_sample(self._stub([]), 5) == []


class TestSectionFigureTieLines:
    """Drawing the chords, and not drawing them unless asked."""

    def _section(self, n: int = 41):
        spec = parse("T-X")
        sec = sweep_isobaric_section(example(2), spec.fixed.value,
                                     (spec.sweep.lo, spec.sweep.hi), n)
        return spec, sec

    def test_the_chords_are_off_unless_asked_for(self):
        """An additive change: the default figure is the one drawn before.

        ``TestSectionFigure.test_draws_a_curve_per_boundary`` asserts every
        curve is a COINCIDENCE, so it would already catch chords appearing by
        default; this states the same contract where a reader of the tie-line
        code will look for it.
        """
        spec, sec = self._section()
        d = figures.section_figure(spec, sec)
        assert not any(c.family is Family.TIE_LINE for c in d.curves)

    def test_asking_for_them_adds_tie_line_curves(self):
        spec, sec = self._section()
        plain = figures.section_figure(spec, sec)
        drawn = figures.section_figure(spec, sec, tie_lines=True)
        chords = [c for c in drawn.curves if c.family is Family.TIE_LINE]
        assert chords
        # The edges are untouched: chords are added, nothing is replaced.
        edges = [c for c in drawn.curves if c.family is Family.COINCIDENCE]
        assert len(edges) == len(plain.curves)

    def test_each_chord_is_a_two_point_horizontal_segment(self):
        """Horizontal because both phases share the section's temperature."""
        spec, sec = self._section()
        d = figures.section_figure(spec, sec, tie_lines=True)
        for c in (c for c in d.curves if c.family is Family.TIE_LINE):
            assert len(c.x) == len(c.y) == 2
            assert c.y[0] == c.y[1]

    def test_chords_are_drawn_before_the_edges_they_span(self):
        """So an edge overdraws a chord meeting it, not the other way round."""
        spec, sec = self._section()
        d = figures.section_figure(spec, sec, tie_lines=True)
        families = [c.family for c in d.curves]
        last_chord = max(i for i, f in enumerate(families)
                         if f is Family.TIE_LINE)
        first_edge = min(i for i, f in enumerate(families)
                         if f is Family.COINCIDENCE)
        assert last_chord < first_edge

    def test_the_count_caps_how_many_steps_are_drawn(self):
        spec, sec = self._section()
        d = figures.section_figure(spec, sec, tie_lines=True, tie_line_count=3)
        chords = [c for c in d.curves if c.family is Family.TIE_LINE]
        assert len({float(c.y[0]) for c in chords}) <= 3

    def test_the_chords_are_in_display_units(self):
        """Temperature in kelvin, composition a mole fraction."""
        spec, sec = self._section()
        d = figures.section_figure(spec, sec, tie_lines=True)
        for c in (c for c in d.curves if c.family is Family.TIE_LINE):
            assert 200.0 <= c.y[0] <= 5000.0
            assert 0.0 <= c.x.min() and c.x.max() <= 1.0

    def test_a_chord_spans_the_field_its_edges_bound(self):
        """The drawn chord's feet land on the drawn edges, in display units.

        The model-side version of this invariant is in
        ``tests/test_section.py``; this one checks that the figure does not
        lose it in the unit conversion or the subsampling.
        """
        spec, sec = self._section()
        d = figures.section_figure(spec, sec, tie_lines=True)
        edge_points = {(float(x), float(y))
                       for c in d.curves if c.family is Family.COINCIDENCE
                       for x, y in zip(c.x, c.y)}
        for c in (c for c in d.curves if c.family is Family.TIE_LINE):
            for x, y in zip(c.x, c.y):
                assert (float(x), float(y)) in edge_points


class TestMapFigure:
    """The P-T panel: traced tracks, filtered and coloured by family."""

    def _tracks(self) -> dict[str, list[Track]]:
        stable_track = Track(points=[Point(1.0e5, 300.0), Point(1.0e6, 800.0)],
                             stable=[True, True])
        mixed_track = Track(points=[Point(1.0e5, 1500.0), Point(1.0e6, 1600.0),
                                    Point(1.0e6, 1700.0)],
                            stable=[True, False, False])
        return {
            "univariant": [stable_track],
            "coincidence": [mixed_track],
            "critical": [],
        }

    def test_each_included_family_is_drawn(self):
        spec = parse("P-T")
        d = figures.map_figure(spec, self._tracks())
        families = {c.family for c in d.curves}
        assert Family.UNIVARIANT in families
        assert Family.COINCIDENCE in families

    def test_a_family_left_out_of_spec_families_is_not_drawn(self):
        spec = MapSpec(x=DEFAULTS["T"], y=DEFAULTS["P"],
                       resolution=(1.0, 1.0e5), families=frozenset({"coincidence"}))
        d = figures.map_figure(spec, self._tracks())
        families = {c.family for c in d.curves}
        assert Family.UNIVARIANT not in families
        assert Family.COINCIDENCE in families

    def test_a_metastable_run_is_dashed(self):
        spec = MapSpec(x=DEFAULTS["T"], y=DEFAULTS["P"], resolution=(1.0, 1.0e5),
                       families=frozenset({"coincidence"}))
        d = figures.map_figure(spec, self._tracks())
        assert any(c.dashed for c in d.curves)

    def test_pressure_values_are_in_bar_not_pascal(self):
        spec = parse("P-T")
        d = figures.map_figure(spec, self._tracks())
        for c in d.curves:
            # spec.y is P (vertical); values must be in bar, not Pa.
            assert c.y.min() >= 1.0e-2 and c.y.max() <= 2.0e4

    def test_marker_is_carried_in_x_y_display_order(self):
        spec = parse("P-T")
        d = figures.map_figure(spec, self._tracks(), marker=(1.0e5, 1000.0))
        assert d.marker is not None
        T_disp, P_disp = d.marker
        assert T_disp == pytest.approx(1000.0)  # x axis is T, in K
        assert P_disp == pytest.approx(1.0)     # y axis is P, in bar

    def test_no_marker_means_no_marker(self):
        spec = parse("P-T")
        d = figures.map_figure(spec, self._tracks())
        assert d.marker is None

    def test_empty_tracks_still_build(self):
        spec = parse("P-T")
        d = figures.map_figure(spec, {})
        assert d.curves == ()


class TestMapTraceWindow:
    """The P-first reordering the tracer functions require."""

    def test_window_and_resolution_are_reordered_p_first(self):
        spec = MapSpec(x=DEFAULTS["T"], y=DEFAULTS["P"], resolution=(10.0, 2.0e6))
        window, resolution = figures.map_trace_window(spec)
        assert window == (spec.y.lo, spec.x.lo, spec.y.hi, spec.x.hi)
        assert resolution == (2.0e6, 10.0)


class TestSectionFigureThreePhaseLines:
    """A section's three-phase reactions are drawn as horizontal univariants."""

    def test_example_8_draws_its_two_isotherms(self):
        spec = parse("T-X")
        sec = sweep_isobaric_section(example(8), 1.0e9,
                                     (spec.sweep.lo, spec.sweep.hi), 41)
        d = figures.section_figure(spec, sec)
        lines = [c for c in d.curves if c.family is Family.UNIVARIANT]
        assert [c.label for c in lines] == ["A + B + C", "A + Liquid + C"]
        for c in lines:
            assert len(c.x) == 2 and c.y[0] == c.y[1]
            # Both span the whole axis: A and C are all but pure endmembers.
            assert c.x[0] == pytest.approx(0.0, abs=1.0e-6)
            assert c.x[1] == pytest.approx(1.0, abs=1.0e-6)
