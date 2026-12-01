"""
Isobaric and isothermal sections (``model.solvers.section``).

The sweep itself is a loop over an existing solver, so what is worth testing is
the three things the module exists to get right: that every step builds its own
tangents, that no two steps share a tangent object, and that the per-step
results are stitched into field edges by assemblage identity rather than by
composition proximity.

Example 2 is the worked case used throughout. Its T-x section is a single
two-phase loop between the two phases, which is small enough to reason about by
hand and large enough to exercise the stitching. It also carries the regression
for the T = 1375 K solver stall, which used to tear that loop into four
half-edges; the gap tolerance that once papered over it is now tested on a
sweep punctured on purpose.
"""

from __future__ import annotations

import numpy as np
import pytest

from model.examples import example
from model.solvers import build_tangents, find_stability
from model.solvers.section import (_assemblage, _transitions, boundary,
                                   section, section_step,
                                   sweep_isobaric_section,
                                   sweep_isothermal_section)
from model.solvers.stable_sequence import stable_sequence
from model.thermo.system import binary_system

P_BAR = 1.0e5
T_SPAN = (500.0, 2000.0)
N_STEPS = 25


@pytest.fixture(scope="module")
def sys_2():
    """The two-phase system of the applet's example 2."""
    return example(2)


@pytest.fixture(scope="module")
def section_2(sys_2):
    """A T-x section of example 2 across a range holding its whole loop."""
    return sweep_isobaric_section(sys_2, P_BAR, T_SPAN, N_STEPS)


class TestSweepShape:
    """The sweep records what it solved, in order."""

    def test_the_swept_axis_is_ascending(self, section_2):
        values = section_2.values()
        assert np.all(np.diff(values) > 0.0)

    def test_the_span_is_covered(self, section_2):
        values = section_2.values()
        assert values[0] == pytest.approx(T_SPAN[0])
        assert values[-1] == pytest.approx(T_SPAN[1])

    def test_the_fixed_variable_is_recorded_on_every_step(self, section_2):
        assert section_2.swept == "T"
        assert section_2.fixed == P_BAR
        assert all(step.P == P_BAR for step in section_2.steps)

    def test_an_isothermal_sweep_fixes_temperature_instead(self, sys_2):
        sec = sweep_isothermal_section(sys_2, 1200.0, (1.0e5, 2.0e9), 10)
        assert sec.swept == "P"
        assert all(step.T == 1200.0 for step in sec.steps)
        assert np.all(np.diff(sec.values()) > 0.0)


class TestTangentsAreBuiltPerStep:
    """Hazard one: ``find_stability`` does not build tangents itself."""

    def test_a_two_phase_step_has_more_than_one_segment(self, section_2):
        """If tangents had been omitted, every step would be single-segment."""
        assert any(len(step.sequence) > 1 for step in section_2.steps)

    def test_omitting_tangents_would_have_hidden_the_two_phase_field(self, sys_2):
        """The failure mode being guarded against, shown directly.

        Handed no tangents, ``find_stability`` returns a single-segment
        sequence that reads as "one phase is stable everywhere" rather than as
        "nobody looked" -- at a state point where the sweep does find a
        two-phase field.
        """
        T = 1500.0
        assert len(find_stability(sys_2, None, P_BAR, T)) == 1
        built = find_stability(sys_2, build_tangents(sys_2, P_BAR, T),
                               P_BAR, T)
        assert len(built) > 1


class TestTangentsAreNotSharedBetweenSteps:
    """Hazard two: ``find_stability`` rewrites ``stable`` on what it is given."""

    def test_no_tangent_object_appears_in_two_steps(self, section_2):
        seen: dict[int, int] = {}
        for i, step in enumerate(section_2.steps):
            for tangent in step.sequence.tangents():
                assert id(tangent) not in seen, (
                    "a tangent object is shared between steps "
                    f"{seen.get(id(tangent))} and {i}; its stable flag would "
                    "carry whichever step ran last")
                seen[id(tangent)] = i

    def test_every_recorded_tangent_is_stable_in_its_own_step(self, section_2):
        """A sequence's tangents are the ones its own walk selected."""
        for step in section_2.steps:
            for tangent in step.sequence.tangents():
                assert tangent.stable
                assert tangent.P == step.P
                assert tangent.T == step.T


class TestAssemblageIdentity:
    """Hazard three: edges are matched on what is stable, not on where."""

    def test_a_phase_is_named_by_its_index(self, sys_2):
        assert _assemblage(sys_2, sys_2[0]) == (0,)
        assert _assemblage(sys_2, sys_2[1]) == (1,)

    def test_a_coexistence_is_named_by_both_phases(self, section_2, sys_2):
        for step in section_2.steps:
            for tangent in step.sequence.tangents():
                assert _assemblage(sys_2, tangent) == (
                    _assemblage(sys_2, tangent.ph1)[0],
                    _assemblage(sys_2, tangent.ph2)[0])
                return
        pytest.fail("no coexistence found to name")

    def test_transitions_are_keyed_by_what_lies_either_side(self, sys_2):
        """Built by hand, so the expected keys can be written down."""
        sequence = stable_sequence(P_BAR, 1000.0)
        sequence.add(sys_2[0], 0.0)
        sequence.add(sys_2[1], 0.4)
        found = _transitions(sys_2, sequence)
        assert found == {((((0,), (1,))), 0): 0.4}

    def test_repeated_transitions_between_the_same_pair_stay_distinct(self, sys_2):
        """Two edges between the same assemblages must not collapse into one."""
        sequence = stable_sequence(P_BAR, 1000.0)
        sequence.add(sys_2[0], 0.0)
        sequence.add(sys_2[1], 0.3)
        sequence.add(sys_2[0], 0.6)
        sequence.add(sys_2[1], 0.8)
        found = _transitions(sys_2, sequence)
        assert len(found) == 3
        assert found[(((0,), (1,)), 0)] == pytest.approx(0.3)
        assert found[(((0,), (1,)), 1)] == pytest.approx(0.8)
        assert found[(((1,), (0,)), 0)] == pytest.approx(0.6)


class TestBoundaries:
    """The stitched field edges."""

    def test_example_2_has_the_two_edges_of_one_loop(self, section_2):
        edges = section_2.boundaries()
        assert len(edges) == 2

    def test_each_edge_separates_a_phase_from_a_coexistence(self, section_2):
        for edge in section_2.boundaries():
            assert len(edge.left) + len(edge.right) == 3, (
                "a loop edge runs between a single phase and a two-phase field")

    def test_an_edge_keeps_one_identity_along_its_whole_length(self, section_2):
        """What is stable either side does not change partway along an edge."""
        for edge in section_2.boundaries():
            assert isinstance(edge.left, tuple)
            assert isinstance(edge.right, tuple)
            assert len(edge.X) == len(edge.value)

    def test_edges_are_ordered_by_the_swept_variable(self, section_2):
        for edge in section_2.boundaries():
            assert np.all(np.diff(np.array(edge.value)) > 0.0)

    def test_compositions_stay_on_the_axis(self, section_2):
        for edge in section_2.boundaries():
            assert all(0.0 <= X <= 1.0 for X in edge.X)

    def test_the_two_edges_bound_a_field(self, section_2):
        """At a shared temperature the coexistence spans between them."""
        lower, upper = section_2.boundaries()
        shared = set(lower.value) & set(upper.value)
        assert shared, "the two edges should be solved at common temperatures"
        for T in sorted(shared)[:5]:
            X_lower = lower.X[lower.value.index(T)]
            X_upper = upper.X[upper.value.index(T)]
            assert X_lower < X_upper


class TestTheSolveDoesNotDropOut:
    """T = 1375 K in example 2: the regression this module's gap tolerance
    was originally introduced to hide.

    The tangent solve used to stall at exactly that temperature while
    converging a ten-millionth of a kelvin either side, which cut the loop's
    two edges into four half-edges. The cause was the composition clamp in
    the since-removed seeded solve (``common_tangent.solve_equilibrium``): it made the residual constant outside
    (0, 1), so a Powell step that overshot the domain landed on a plateau with
    a zero Jacobian and MINPACK gave up. Solving in logit coordinates removes
    the plateau, so the edge no longer blinks out and nothing has to be carried
    across a hole.
    """

    def test_the_knife_edge_temperature_solves(self, sys_2):
        assert any(t.valid for t in build_tangents(sys_2, P_BAR, 1375.0))

    def test_it_is_continuous_with_its_neighbours(self, sys_2):
        """The recovered tangent is the one the neighbouring solves find, not
        some other root the solver happened to land on."""
        def feet(T):
            valid = [t for t in build_tangents(sys_2, P_BAR, T) if t.valid]
            assert len(valid) == 1
            return valid[0].x1, valid[0].x2

        below, at, above = feet(1374.9999), feet(1375.0), feet(1375.0001)
        for i in (0, 1):
            assert below[i] == pytest.approx(at[i], abs=1.0e-6)
            assert above[i] == pytest.approx(at[i], abs=1.0e-6)

    def test_the_loop_is_whole_without_any_gap_tolerance(self, section_2):
        """Two edges, cut at every dropout -- because there are none."""
        assert len(section_2.boundaries(max_gap=0)) == 2

    def test_both_edges_run_unbroken_over_the_same_steps(self, section_2):
        """The loop's two edges cover one contiguous run of the sweep.

        A dropout would show up either as extra edges -- covered above -- or as
        the two edges disagreeing about which steps they span.
        """
        lower, upper = section_2.boundaries(max_gap=0)
        assert lower.value == upper.value
        solved = sorted(section_2.values())
        first = solved.index(lower.value[0])
        assert list(lower.value) == solved[first:first + len(lower)]


class TestGapTolerance:
    """The stitcher's defence against a step that is missing anyway.

    No longer load-bearing for example 2, but the mechanism still has to work:
    a sweep can legitimately skip a state point that will not solve. The
    dropout is made here by removing a step rather than by relying on the model
    to fail, so the test states what the stitcher does instead of pinning a
    defect in the solver.
    """

    @staticmethod
    @pytest.fixture(scope="class")
    def punctured(section_2):
        """Example 2's section with one interior step robbed of its edges.

        A dropout is a step that *is* in the sweep and yet reports no
        transition -- what a failed tangent solve leaves behind. Deleting the
        step instead would not reproduce it: the stitcher would simply never
        see it, and the steps either side would be adjacent.
        """
        steps = list(section_2.steps)
        empty = next(step for step in steps
                     if not _transitions(section_2.system, step.sequence))
        carried = [i for i, step in enumerate(steps)
                   if _transitions(section_2.system, step.sequence)]
        middle = carried[len(carried) // 2]
        steps[middle] = section_step(P=steps[middle].P, T=steps[middle].T,
                                     sequence=empty.sequence)
        return section(system=section_2.system, swept=section_2.swept,
                       fixed=section_2.fixed, steps=tuple(steps))

    def test_cutting_at_every_dropout_fragments_the_loop(self, punctured):
        assert len(punctured.boundaries(max_gap=0)) == 4

    def test_the_default_carries_the_edge_across(self, punctured):
        assert len(punctured.boundaries()) == 2

    def test_no_point_is_invented_across_the_gap(self, punctured):
        """Bridging joins the edge; it does not fabricate data in the hole."""
        solved = set(punctured.values())
        for edge in punctured.boundaries():
            assert set(edge.value) <= solved


class TestRefinement:
    """Field edges end where the field does, not where the grid does."""

    def test_refinement_extends_the_edge_past_the_grid(self, sys_2):
        coarse = sweep_isobaric_section(sys_2, P_BAR, T_SPAN, N_STEPS,
                                        refine=False)
        fine = sweep_isobaric_section(sys_2, P_BAR, T_SPAN, N_STEPS,
                                      refine=True)
        coarse_start = min(edge.value[0] for edge in coarse.boundaries())
        fine_start = min(edge.value[0] for edge in fine.boundaries())
        assert fine_start < coarse_start, (
            "the refined tip should sit below the first grid step that caught "
            "the field")

    def test_an_unrefined_sweep_stays_on_its_grid(self, sys_2):
        coarse = sweep_isobaric_section(sys_2, P_BAR, T_SPAN, N_STEPS,
                                        refine=False)
        grid = set(np.linspace(*T_SPAN, N_STEPS))
        assert all(any(abs(v - g) < 1.0e-9 for g in grid)
                   for v in coarse.values())

    def test_refinement_adds_steps_rather_than_moving_them(self, sys_2):
        coarse = sweep_isobaric_section(sys_2, P_BAR, T_SPAN, N_STEPS,
                                        refine=False)
        fine = sweep_isobaric_section(sys_2, P_BAR, T_SPAN, N_STEPS,
                                      refine=True)
        assert len(fine) > len(coarse)
        for value in coarse.values():
            assert np.any(np.isclose(fine.values(), value))


class TestValidation:
    """Malformed sweeps are refused rather than half-run."""

    def test_an_empty_system_is_rejected(self):
        with pytest.raises(ValueError, match="no phases"):
            sweep_isobaric_section(binary_system(), P_BAR, T_SPAN, 5)

    def test_a_descending_range_is_rejected(self, sys_2):
        with pytest.raises(ValueError, match="ascending"):
            sweep_isobaric_section(sys_2, P_BAR, (2000.0, 500.0), 5)

    def test_a_single_step_is_rejected(self, sys_2):
        with pytest.raises(ValueError, match="at least two steps"):
            sweep_isobaric_section(sys_2, P_BAR, T_SPAN, 1)


class TestTypes:
    """The dataclasses carry what they claim to."""

    def test_a_boundary_reports_its_length(self):
        edge = boundary(X=(0.1, 0.2), value=(300.0, 400.0),
                        left=(0,), right=(0, 1))
        assert len(edge) == 2
        assert "left=(0,)" in repr(edge)

    def test_a_section_reports_its_sweep(self, section_2):
        assert "swept='T'" in repr(section_2)

    def test_a_step_carries_its_state_point(self, section_2):
        step = section_2.steps[0]
        assert isinstance(step, section_step)
        assert step.sequence.P == step.P
        assert step.sequence.T == step.T

    def test_a_section_holds_whole_sequences(self, section_2):
        """Not pre-extracted boundaries: see the module docstring."""
        assert all(isinstance(step.sequence, stable_sequence)
                   for step in section_2.steps)
        assert isinstance(section_2, section)


class TestTieLines:
    """The two-phase chords read back out of a completed sweep.

    Deliberately *not* tested here: that the chords' feet are
    thermodynamically right. They are a stable tangent's ``x1`` and ``x2``,
    which ``tests/test_java_diagrams.py`` already checks against the applet's
    own per-temperature ``[ph1, ph2, x1, x2]`` dump for all ten examples.
    Asserting it again here would duplicate a green test rather than cover
    anything new.

    What is worth testing is the claim :class:`tie_line`'s docstring makes but
    nothing else enforces: that the chords and the field edges cannot
    disagree. They are read by two independent paths over the same sequence --
    ``tangents()`` walks the coexistence segments, ``_transitions`` walks every
    segment start -- so the agreement is a real invariant, not a tautology.
    """

    def test_every_foot_is_also_a_field_edge_point(self, sys_2, section_2):
        """Both feet of every chord appear among that step's transitions.

        Exact equality, not approximate: both paths read the same float off
        the same tangent, so any drift means one of them has started deriving
        the composition rather than reading it.
        """
        checked = 0
        for step in section_2.steps:
            edges = set(_transitions(sys_2, step.sequence).values())
            for tangent in step.sequence.tangents():
                assert float(tangent.x1) in edges
                assert float(tangent.x2) in edges
                checked += 1
        assert checked > 0, "the fixture swept no two-phase field at all"

    def test_a_chord_lies_at_one_value_of_the_swept_variable(self, section_2):
        """Both feet share a temperature, since both phases share the section's."""
        values = section_2.values()
        for line in section_2.tie_lines():
            assert line.value in set(values)

    def test_the_feet_are_ordered_and_in_range(self, section_2):
        for line in section_2.tie_lines():
            assert 0.0 <= line.X1 <= line.X2 <= 1.0

    def test_each_chord_names_two_phases_of_the_system(self, sys_2, section_2):
        """A miscibility gap repeats one index rather than reporting one phase."""
        for line in section_2.tie_lines():
            assert len(line.phases) == 2
            assert all(0 <= i < len(sys_2) for i in line.phases)

    def test_a_sweep_with_no_coexistence_yields_no_chords(self, sys_2):
        """A one-phase system has nothing to tie, and says so with an empty list."""
        lone = binary_system(*[sys_2[0]])
        sec = sweep_isobaric_section(lone, P_BAR, T_SPAN, 5)
        assert sec.tie_lines() == []


P_10KBAR = 1.0e9
T_FULL = (298.15, 4000.0)


@pytest.fixture(scope="module")
def sys_8():
    """The four-phase system of the applet's example 8."""
    return example(8)


@pytest.fixture(scope="module")
def section_8(sys_8):
    """Example 8's T-x section at 10 kbar, through two three-phase reactions.

    Compound B (X = 1/2) breaks down to A + C on heating, below the A + C +
    Liquid eutectic: the applet's "Region I".
    """
    return sweep_isobaric_section(sys_8, P_10KBAR, T_FULL, 41)


class TestThreePhaseLines:
    """Three-phase reactions are located, and their edges end on them."""

    def test_both_reactions_of_example_8_are_found(self, sys_8, section_8):
        names = [tuple(sys_8[i].name for i in line.phases)
                 for line in section_8.three_phase_lines()]
        assert names == [("A", "B", "C"), ("A", "Liquid", "C")]

    def test_they_lie_where_the_java_applet_puts_them(self, section_8):
        """``tests/data/java_diagrams.json``: its A-B-C univariant passes
        745.70 K at 9999 bar, and its A-C-Liquid one 1299.00 K at 10000.5 bar."""
        values = [line.value for line in section_8.three_phase_lines()]
        assert values == pytest.approx([745.7, 1299.0], abs=0.5)

    def test_each_line_is_a_point_of_its_univariant_curve(self, sys_8, section_8):
        """Checked against the independent three-phase error field: one line
        is tangent to all three Gibbs curves there."""
        from model.solvers import univariant
        for line in section_8.three_phase_lines():
            field = univariant(*(sys_8[i] for i in line.phases))
            assert field.error(P_10KBAR, line.value) < 1.0

    def test_the_feet_are_ordered_and_in_range(self, section_8):
        for line in section_8.three_phase_lines():
            assert 0.0 <= line.X[0] <= line.X[1] <= line.X[2] <= 1.0

    def test_edges_on_both_sides_reach_the_reaction(self, section_8):
        """Refinement keeps both bracketing steps, so the edges that end at a
        reaction and those that begin there both meet its line."""
        for line in section_8.three_phase_lines():
            tol = 1.0e-4 * line.value
            ending = [e for e in section_8.boundaries()
                      if abs(e.value[-1] - line.value) < tol]
            starting = [e for e in section_8.boundaries()
                        if abs(e.value[0] - line.value) < tol]
            assert ending and starting

    def test_a_system_without_a_reaction_has_none(self, section_2):
        assert section_2.three_phase_lines() == []

    def test_an_unrefined_sweep_locates_them_on_its_grid(self, sys_8):
        coarse = sweep_isobaric_section(sys_8, P_10KBAR, T_FULL, 41,
                                        refine=False)
        grid = np.linspace(*T_FULL, 41)
        lines = coarse.three_phase_lines()
        assert lines
        for line in lines:
            assert np.any(np.isclose(grid, line.value))


@pytest.fixture(scope="module")
def pool():
    """A small process pool for the parallel-sweep tests."""
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=2) as pool:
        yield pool


class TestParallelSweep:
    """A sweep fanned out across a process pool returns exactly the serial section.

    Regression against the serial sweep for a two-phase (example 2) and a
    four-phase system with three-phase reactions (example 8), at both a fixed
    pressure and a fixed temperature.
    """

    @staticmethod
    def _signature(sec):
        return ([(s.P, s.T, [(_assemblage(sec.system, g.stable), float(g.X))
                             for g in s.sequence]) for s in sec.steps],
                sec.skipped)

    @staticmethod
    def _window(number):
        from model.examples import EXAMPLES
        from plotting.spec import example_window

        spec = EXAMPLES[number]
        T_axis, P_axis, P, T = example_window(spec.T_range, spec.P_range, spec.state)
        return example(number), (T_axis.lo, T_axis.hi), (P_axis.lo, P_axis.hi), P, T

    @pytest.mark.parametrize("number", [2, 8])
    def test_isobaric_matches_serial(self, pool, number):
        sys_, T_span, _, P, _ = self._window(number)
        serial = sweep_isobaric_section(sys_, P, T_span, 41)
        parallel = sweep_isobaric_section(sys_, P, T_span, 41, executor=pool)
        assert len(serial.steps) > 41, "no refinement happened to compare"
        assert self._signature(parallel) == self._signature(serial)

    @pytest.mark.parametrize("number", [2, 8])
    def test_isothermal_matches_serial(self, pool, number):
        sys_, _, P_span, _, T = self._window(number)
        serial = sweep_isothermal_section(sys_, T, P_span, 41)
        parallel = sweep_isothermal_section(sys_, T, P_span, 41, executor=pool)
        assert len(serial.steps) > 41, "no refinement happened to compare"
        assert self._signature(parallel) == self._signature(serial)

    def test_returned_steps_hold_the_callers_own_phases(self, pool, sys_2):
        """Not a worker's copies, which _phase_index would match to nothing."""
        sec = sweep_isobaric_section(sys_2, P_BAR, T_SPAN, 11, executor=pool)
        assert sec.system is sys_2
        for step in sec.steps:
            for seg in step.sequence:
                held = ((seg.stable.ph1, seg.stable.ph2)
                        if hasattr(seg.stable, "ph1") else (seg.stable,))
                assert all(any(ph is own for own in sys_2) for ph in held)
