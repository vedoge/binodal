"""
``model.solvers.solver``: the scan that builds every candidate tangent in a
system, and the hull that would select among them.

``build_tangents`` is the only way into this module: given a system it returns
every tangent a hull construction could later choose from. It walks the phase
pairs, seeds a solve for each candidate, and accumulates whatever converges.
``convex_hull``, the selection stage that follows, delegates to
``stable_sequence.find_stability`` and is exercised here only at the join.

The scan is the layer where the abstractions meet, so the tests are mostly about
the joins rather than about any one calculation: that the pair walk visits each
unordered pair once, that a seed is a composition on every branch it can take,
and that a phase with a miscibility gap yields the tangent bridging it. The
individual tangents are checked in ``tests/test_common_tangent_geometry.py``.

Two properties are worth stating up front because they are what make the scan's
answers checkable at all. A self-tangent's contact compositions do not depend on
the endmember potentials -- writing G as a linear term plus a mixing term, the
linear part cancels from both common-tangent conditions -- so a tilted phase and
a symmetric one over the same mixing model must produce the *same* tie line. And
that tie line is independently computable from ``minima_mixed``, which is where
the assertions below get their expected values from.

All quantities are SI (see CLAUDE.md).
"""

from __future__ import annotations

import numpy as np
import pytest

from model.solvers.slope_tangent import slope_tangents
from model.solvers.solver import build_tangents, convex_hull
from config import TOLERANCE
from model.solvers.common_tangent import common_tangent
from model.solvers.stable_sequence import stable_sequence
from model.solvers.tangent_list import tangent_list
from model.thermo.phase import binary_phase
from model.thermo.system import binary_system
from tests.conftest import W_REGULAR, constant_excess

P_TEST = 1.0e5
T_GAP = 400.0     # W_REGULAR > 2RT: the regular phase has a miscibility gap here


@pytest.fixture
def two_phase_system(phase_ideal, phase_regular) -> binary_system:
    """
    An ideal and a regular solution over the same endmembers.

    The two G curves differ only by the excess term, which is the simplest
    system in which a genuine cross-phase tangent could exist.
    """
    return binary_system(phase_ideal, phase_regular)


# ---------------------------------------------------------------------------
# What the scan does today
# ---------------------------------------------------------------------------


def test_scanning_an_empty_system_produces_no_tangents():
    """
    A system with no phases yields an empty tangent_list.

    The trivial input still has to fall through the nested scan and return the
    accumulator, rather than raising on an empty iteration.
    """
    result = build_tangents(binary_system(), P_TEST, T_GAP)
    assert isinstance(result, tangent_list)
    assert len(result) == 0


def test_the_scan_returns_a_tangent_list_not_a_plain_list(phase_regular):
    """
    The accumulator is a tangent_list, so the caller can go on to query it with
    ``between`` and merge it with ``+=``.
    """
    result = build_tangents(binary_system(phase_regular), P_TEST, T_GAP)
    assert isinstance(result, tangent_list)


def test_the_hull_consumes_what_the_scan_produces(two_phase_system):
    """
    The scan's output feeds the hull construction without translation.

    ``build_tangents`` and ``convex_hull`` are the two halves of the equilibrium
    calculation and are tested separately -- the walk itself is covered in
    ``tests/test_stable_sequence.py`` -- so what matters here is that the join
    holds: whatever the scan returns is accepted as-is and comes back as a
    stable_sequence.
    """
    tangents = build_tangents(two_phase_system, P_TEST, T_GAP)
    result = convex_hull(two_phase_system, tangents, P_TEST, T_GAP)
    assert isinstance(result, stable_sequence)




def test_a_pairwise_scan_returns_tangents_between_two_phases(phase_ideal,
                                                             phase_regular):
    """A scan over two distinct phases returns a tangent_list."""
    result = slope_tangents(phase_ideal, phase_regular, P_TEST, T_GAP)
    assert isinstance(result, tangent_list)


def test_scanning_a_two_phase_system_completes(two_phase_system):
    """
    The public entry point completes on the simplest non-trivial system.

    ``build_tangents`` is the only way in, and it used to raise a TypeError on
    any system holding two distinct phases.
    """
    result = build_tangents(two_phase_system, P_TEST, T_GAP)
    assert isinstance(result, tangent_list)


def test_a_self_tangent_scan_returns_a_tangent_list(phase_ideal):
    """A self-tangent scan returns a tangent_list, empty when there is no gap to bridge."""
    result = slope_tangents(phase_ideal, phase_ideal, P_TEST, T_GAP)
    assert isinstance(result, tangent_list)
    assert len(result) == 0, "a convex phase has no miscibility gap to bridge"


def test_a_phase_with_a_miscibility_gap_yields_a_self_tangent(phase_symmetric):
    """
    A phase with two canyons has a tangent bridging them, and the scan finds it.

    The scan used to skip exactly these phases, because its guard was inverted.
    """
    system = binary_system(phase_symmetric)
    tangents = build_tangents(system, P_TEST, T_GAP)
    assert len(tangents) == 1
    assert tangents[0].valid


def test_the_self_tangent_lands_on_the_mixing_minima(phase_symmetric):
    """
    The tie line the scan reports is the one independently computable from
    ``minima_mixed``.

    This is the check that the scan found the *right* tangent and not merely a
    converged one: the expected compositions come from the phase's own mixing
    model, with no reference to the solver.
    """
    tangent = build_tangents(binary_system(phase_symmetric), P_TEST, T_GAP)[0]
    x1, x2 = phase_symmetric.minima_mixed(P_TEST, T_GAP)
    assert float(tangent.x1) == pytest.approx(float(x1), abs=1.0e-6)
    assert float(tangent.x2) == pytest.approx(float(x2), abs=1.0e-6)


def test_a_tilted_phase_has_a_gap_its_stationary_points_do_not_show(phase_regular):
    """
    A phase can have a miscibility gap while its upper canyon has no stationary
    point, and the two must not be conflated.

    ``phase_regular``'s endmembers differ enough that the upper stationary point
    runs off the end of the composition axis, so ``minima`` reports one entry,
    yet the curve is plainly concave at X = 0.5 and ``is_one_canyon`` agrees
    there is a gap. Seeding the scan from the stationary points therefore used
    to drop this phase's tie line entirely, which is why the seeds come from the
    mixing minima -- two entries here -- instead.
    """
    assert float(phase_regular.d2G(0.5, P_TEST, T_GAP)) < 0.0
    assert not phase_regular.is_one_canyon(P_TEST, T_GAP)

    assert len(phase_regular.minima(P_TEST, T_GAP)) == 1
    assert len(phase_regular.minima_mixed(P_TEST, T_GAP)) == 2

    assert len(build_tangents(binary_system(phase_regular), P_TEST, T_GAP)) == 1


def test_a_tilted_phase_has_the_same_self_tangent_as_a_symmetric_one(
        phase_symmetric, phase_regular):
    """
    An endmember potential difference does not move the tie line.

    G is a linear term plus a mixing term, and the linear part contributes
    equally to both common-tangent conditions, so it cancels from each. Two
    phases sharing a mixing model therefore report the same coexistence
    compositions however differently their endmembers sit.

    This is the strongest available check on the seeding: the two phases reach
    the same answer from visibly different curves, and the answer is fixed by
    the mixing model alone rather than by anything the solver chose.
    """
    symmetric = build_tangents(binary_system(phase_symmetric), P_TEST, T_GAP)[0]
    tilted = build_tangents(binary_system(phase_regular), P_TEST, T_GAP)[0]
    assert float(tilted.x1) == pytest.approx(float(symmetric.x1), abs=1.0e-6)
    assert float(tilted.x2) == pytest.approx(float(symmetric.x2), abs=1.0e-6)


def test_the_tilted_phase_tangent_is_a_genuine_common_tangent(phase_regular):
    """
    The tie line found for the tilted phase satisfies the common-tangent
    conditions on its own terms, not merely by matching the symmetric phase.

    Both ends sit strictly inside the composition axis and the residual is
    within TOLERANCE, so what the scan returns for a tilted phase is a real
    coexistence rather than an artefact of the seeds.
    """
    tangent = build_tangents(binary_system(phase_regular), P_TEST, T_GAP)[0]
    assert tangent.valid
    assert 0.0 < float(tangent.x1) < float(tangent.x2) < 1.0
    assert float(tangent.E()) <= TOLERANCE


def test_the_scan_visits_each_phase_pair_once(phase_symmetric, phase_ideal):
    """
    A tangent is the same tangent whichever way round its pair is taken, so the
    scan covers the upper triangle and reports each one once.

    Checked by adding a phase that contributes no tangents of its own: the count
    must not move, and in particular the self-tangent must not be duplicated by
    the pair walk revisiting the diagonal.
    """
    alone = build_tangents(binary_system(phase_symmetric), P_TEST, T_GAP)
    with_spectator = build_tangents(
        binary_system(phase_symmetric, phase_ideal), P_TEST, T_GAP)
    stable = [t for t in with_spectator if t.valid]
    assert len(alone) == 1
    assert len(stable) == 1


def test_duplicate_phases_are_not_collapsed_into_one(phase_symmetric):
    """
    Two entries holding equal phases are still two entries.

    The diagonal is selected by index rather than by comparing phases, because
    ``binary_phase.__eq__`` compares by value: an equality-based test would
    route the off-diagonal pair to the self-tangent branch and report the same
    tangent twice.
    """
    system = binary_system(phase_symmetric, phase_symmetric)
    stable = [t for t in build_tangents(system, P_TEST, T_GAP) if t.valid]
    assert len(stable) == 2, "one self-tangent per entry, and no third from the pair"


def test_the_scan_runs_over_a_system_whose_curves_cross(comp_a, comp_b):
    """
    An ideal and a regular solution over the same endmembers scan to completion.

    This is the end-to-end statement of what ``build_tangents`` is for: given a
    system, hand back every tangent a hull construction could choose from. The
    scan used to raise a TypeError on any two-phase system, so completing at all
    is the property under test; which tangents it should contain is covered by
    the self-tangent tests above.
    """
    system = binary_system(binary_phase(comp_a, comp_b, constant_excess(0.0)),
                           binary_phase(comp_a, comp_b, constant_excess(W_REGULAR)))
    tangents = build_tangents(system, P_TEST, T_GAP)
    assert isinstance(tangents, tangent_list)


def test_every_reported_tangent_is_well_formed(phase_symmetric, phase_regular):
    """
    Whatever the scan returns, each entry is a usable tangent object.

    A candidate that converged has both ends strictly inside (0, 1) and a
    residual within TOLERANCE; one that did not carries the sentinel in both
    ends. Nothing in between should reach the caller, since a hull construction
    reads these without re-solving them.
    """
    from config import TOLERANCE
    from model.solvers.common_tangent import NO_COMMON_TANGENT

    system = binary_system(phase_symmetric, phase_regular)
    for tangent in build_tangents(system, P_TEST, T_GAP):
        if tangent.valid:
            assert 0.0 < float(tangent.x1) < 1.0
            assert 0.0 < float(tangent.x2) < 1.0
            assert float(tangent.x1) < float(tangent.x2)
            assert float(tangent.E()) <= TOLERANCE
        else:
            assert tangent.x1 == NO_COMMON_TANGENT
            assert tangent.x2 == NO_COMMON_TANGENT


def test_a_gapped_phase_that_yields_no_tangent_is_reported(phase_symmetric, monkeypatch):
    """
    If a phase has a gap but no tangent bridging it can be found, the scan says
    so rather than returning an empty list.

    An empty list is the answer for a phase with no gap, so returning one here
    would silently lose an equilibrium the diagram needs. The guard cannot be
    reached through the slope solver on this phase -- a gap always has its tie
    line between its two canyons -- so the canyon-pair search is made to come
    back empty, and the message is checked for the state needed to diagnose a
    real occurrence.
    """
    import model.solvers.solver as solver_module
    monkeypatch.setattr(solver_module, "_tangents", lambda A, B, P, T: [])

    with pytest.raises(ValueError, match=f"No common tangent was found.*P={P_TEST}, T={T_GAP}"):
        build_tangents(binary_system(phase_symmetric), P_TEST, T_GAP)


def test_a_scan_above_the_critical_temperature_finds_no_self_tangent(phase_symmetric):
    """
    Above Tc the gap has closed, so there is no tie line to report.

    The complement of the miscibility-gap test: the guard has to be right in
    both directions, and an inverted one passes one of these two while failing
    the other.
    """
    T_no_gap = 1200.0  # W_REGULAR < 2RT here
    assert phase_symmetric.is_one_canyon(P_TEST, T_no_gap)
    tangents = build_tangents(binary_system(phase_symmetric), P_TEST, T_no_gap)
    assert len(tangents) == 0


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------


def test_the_liquid_rich_b_liquid_tie_line_is_found():
    """Regression: a solution's tie line to the far flank of a line compound.

    Example 7's B is a line compound: convex across the whole axis, with a
    Gibbs minimum at X = 0.5 a few thousandths wide. Liquid has a tie line to
    each flank of it, which is a double root of the slope solver's intercept
    mismatch; the seeded solve this replaced used to slide onto the B-poor one
    and lose the Liquid-rich tie line, with the Liquid field beyond it.
    """
    from model.examples import example

    P, T = 1.0e5, 898.15
    phases = {ph.name: ph for ph in example(7)}
    tangents = slope_tangents(phases["B"], phases["Liquid"], P, T)
    rich = [t for t in tangents if t.ph1 is phases["B"]]
    assert len(rich) == 1
    # The Java applet's section at this state: B-Liquid 0.50046 to 0.72173.
    assert float(rich[0].x1) == pytest.approx(0.5004584, abs=1.0e-6)
    assert float(rich[0].x2) == pytest.approx(0.7217323, abs=1.0e-6)


class TestSeedingRecoversDroppedFields:
    """Two stability fields the single-seed scan was losing entirely.

    Both are line-compound systems, and in both the compound's own field is a
    few thousandths of the axis wide or less -- narrow enough that losing it
    changes the diagram's topology rather than its precision. The expected
    compositions below are cross-checked against a 200001-point brute-force
    lower convex hull of the same system, which is independent of the tangent
    construction entirely.
    """

    P = 1.0e5

    def _sequence(self, ex, T):
        """Build the system once: tangents must refer to its own phases."""
        from model.examples import example
        sys_ = example(ex)
        return convex_hull(sys_, build_tangents(sys_, self.P, T), self.P, T)

    def test_example_7_recovers_phase_b_at_1000_K(self):
        """Was 3 fields, with B absent from the axis altogether.

        The tangent that carries B has its Liquid contact at 0.3066 and its B
        contact at 0.4975 -- Liquid on the left -- which is the orientation
        the old seeding could not produce.
        """
        sequence = self._sequence(7, 1000.0)
        assert len(sequence) == 7
        assert [ph.name for ph in sequence.phases()] == [
            "A", "Liquid", "B", "Liquid"]
        X = sequence.X
        assert X[3] == pytest.approx(0.306555, abs=1.0e-4)
        assert X[4] == pytest.approx(0.497452, abs=1.0e-4)
        assert X[6] == pytest.approx(0.691176, abs=1.0e-4)

    def test_example_8_recovers_phase_b_at_800_K(self):
        """Was 3 fields, and the Liquid onset was in the wrong place.

        B's own window here is about 7e-6 wide -- below the resolution of the
        brute-force grid -- so what is checked is that B is present and in the
        right order, plus the Liquid onset, which the grid does resolve: it
        sits at 0.6804, where the old scan put it at 0.6315.

        The Liquid-C tie line and C's field at X = 1 close the sequence. C's
        tangency foot lies near ``1 - X = 1e-32``, beyond float64, and was
        missing until pinned tangents; the Java applet's section at 798.15 K
        has the tie line from 0.8256.
        """
        sequence = self._sequence(8, 800.0)
        assert len(sequence) == 7
        assert [ph.name for ph in sequence.phases()] == ["A", "B", "Liquid", "C"]
        assert sequence.X[4] == pytest.approx(0.680422, abs=1.0e-3)
        assert sequence.X[5] == pytest.approx(0.8257, abs=1.0e-3)

    def test_the_liquid_onset_of_example_8_matches_a_brute_force_hull(self):
        """The one number here that an independent method can confirm.

        Sampling every phase on a dense grid, taking the pointwise minimum and
        walking its lower convex hull uses no part of the tangent solver, so
        agreement is evidence about the answer rather than about the code.
        """
        import numpy as np

        from model.examples import example

        T = 800.0
        sys_ = example(8)
        X = np.linspace(0.0, 1.0, 200001)
        lowest = np.full(X.size, np.inf)
        for ph in sys_:
            lowest = np.minimum(
                lowest, np.array([float(ph.G(x, self.P, T)) for x in X]))

        hull = []
        for point in zip(X, lowest):
            while len(hull) >= 2:
                (x0, y0), (x1, y1) = hull[-2], hull[-1]
                if (y1 - y0) * (point[0] - x1) >= (point[1] - y1) * (x1 - x0):
                    hull.pop()
                else:
                    break
            hull.append(point)

        # The Liquid field opens where the hull leaves its last tie line, i.e.
        # at the vertex beyond the compound at X = 1/2.
        onset = min(x for x, _ in hull if x > 0.55)
        assert onset == pytest.approx(0.680422, abs=1.0e-3)

