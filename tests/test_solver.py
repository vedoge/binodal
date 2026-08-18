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

from model.solvers.solver import (_get_guess, _pairwise_tangents,
                                  _self_tangent, build_tangents, convex_hull)
from config import TOLERANCE
from model.solvers.common_tangent import common_tangent
from model.solvers.stable_sequence import stable_sequence
from model.solvers.tangent_list import tangent_list
from model.thermo.phase import binary_phase
from model.thermo.system import binary_system
from tests.conftest import W_REGULAR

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


# ---------------------------------------------------------------------------
# _get_guess: seeding a tangent solve
# ---------------------------------------------------------------------------


def test_a_convex_checkpoint_seeds_itself(phase_ideal, phase_regular):
    """
    Where the phase is locally convex the checkpoint is already a usable seed.

    An ideal solution is convex everywhere, so ``d2G > 0`` holds and the
    checkpoint is returned unchanged -- there is no canyon to walk into.
    """
    assert _get_guess(phase_ideal, phase_regular, 0.5, P_TEST, T_GAP) == 0.5


def test_a_concave_checkpoint_seeds_into_the_lower_canyon(phase_regular, phase_ideal):
    """
    Inside the unstable interval the checkpoint is not a seed, and the guess
    moves to the middle of the canyon the tangent contact belongs in.

    Entered when the phase is concave there and its dG is the greater of the
    two, which at X = 0.5 is a tie -- and the comparison is ``>=``, so the tie
    takes this branch. The greater slope at the crossing means this phase is the
    lower curve to the *left* of it, so the contact is on that side and the seed
    belongs in the lower canyon (0, IP1).
    """
    spinodal = phase_regular.inflection_point_1(P_TEST, T_GAP)
    guess = _get_guess(phase_regular, phase_ideal, 0.5, P_TEST, T_GAP)
    assert guess == pytest.approx(0.5 * spinodal)
    assert 0.0 < guess < spinodal, "the seed must clear the spinodal"


def test_the_seed_is_inside_the_composition_range(phase_regular, phase_ideal):
    """
    Whatever branch is taken, a seed has to be a composition -- the tangent
    solve clamps it into (0, 1) and will not recover from anything else.
    """
    for checkpoint in (0.2, 0.5):
        guess = _get_guess(phase_regular, phase_ideal,
                           checkpoint, P_TEST, T_GAP)
        assert guess is not None and 0.0 <= guess <= 1.0


def test_the_seed_is_a_composition_on_every_branch(phase_regular, phase_ideal):
    """
    The remaining branch -- concave phase whose dG is the *smaller* of the two
    -- also produces a composition.

    Reached at X = 0.6, where the regular phase is still inside its spinodal
    region (upper spinodal ~ 0.834) and its dG has fallen below the ideal
    phase's, since the two differ by W(1 - 2X). This branch used to fall off the
    end of the function and return None.
    """
    guess = _get_guess(phase_regular, phase_ideal, 0.6, P_TEST, T_GAP)
    assert guess is not None and 0.0 <= guess <= 1.0


def test_the_two_concave_branches_seed_opposite_canyons(phase_regular, phase_ideal):
    """
    The two concave branches are mirror images and must seed different sides.

    Which canyon a seed belongs in is decided by comparing slopes at the
    crossing, so the two branches have to send the solve to opposite ends --
    a completion that returned the same side for both would make one of the two
    tangent contacts unreachable.
    """
    lower = _get_guess(phase_regular, phase_ideal, 0.5, P_TEST, T_GAP)
    upper = _get_guess(phase_regular, phase_ideal, 0.6, P_TEST, T_GAP)
    assert lower < 0.5 < upper


def test_a_concave_seed_is_one_of_the_two_mirror_points(phase_symmetric, phase_ideal):
    """
    The two concave branches return reflections of one another.

    One returns the middle of the lower canyon (0, IP1), the other the middle of
    the upper canyon (IP2, 1). For a phase symmetric about X = 0.5 the spinodals
    satisfy x1 = 1 - x2, so those two values are mirror images -- which is the
    check that the completed branch is the correct reflection of the existing one
    and not merely some composition that happens to be in range.

    Both candidates must also lie *outside* the spinodal interval. That is the
    property with physical content: a seed left on the concave stretch is a
    composition no tangent foot can occupy, and the solve either walks back out
    of it or converges on the trivial x1 == x2.

    Which of the two fires at a given checkpoint depends on the slope
    comparison, and that in turn depends on the endmember offsets of both
    phases, so the assertion is on the pair of candidates rather than on a
    particular checkpoint producing a particular one.
    """
    x1 = phase_symmetric.inflection_point_1(P_TEST, T_GAP)
    x2 = phase_symmetric.inflection_point_2(P_TEST, T_GAP)
    assert x1 == pytest.approx(1.0 - x2, abs=1.0e-12), "fixture must be symmetric"

    candidates = (0.5 * x1, 0.5 * (1.0 + x2))
    assert candidates[0] == pytest.approx(1.0 - candidates[1], abs=1.0e-12)
    assert candidates[0] < x1, "the lower seed must clear the spinodal"
    assert candidates[1] > x2, "the upper seed must clear the spinodal"

    for checkpoint in (0.5, 0.6, 0.7):
        assert float(phase_symmetric.d2G(checkpoint, P_TEST, T_GAP)) < 0.0, (
            "checkpoint must be inside the unstable interval to reach these branches")
        guess = _get_guess(phase_symmetric, phase_ideal,
                           checkpoint, P_TEST, T_GAP)
        assert min(abs(guess - c) for c in candidates) < 1.0e-12


def test_a_pairwise_scan_returns_tangents_between_two_phases(phase_ideal,
                                                             phase_regular):
    """A scan over two distinct phases returns a tangent_list."""
    result = _pairwise_tangents(phase_ideal, phase_regular, P_TEST, T_GAP)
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
    """``_self_tangent`` returns a tangent_list, empty when there is no gap to bridge."""
    result = _self_tangent(phase_ideal, P_TEST, T_GAP)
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
    system = binary_system(binary_phase(comp_a, comp_b, 0.0),
                           binary_phase(comp_a, comp_b, W_REGULAR))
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
    reached with the seeds the scan uses -- the mixing minima are the analytic
    answer for this solution model, so the solve converges on them immediately
    -- so the seeds are collapsed onto a single point to force it, and the
    message is checked for the parameters needed to diagnose a real occurrence.
    """
    monkeypatch.setattr(type(phase_symmetric), "minima_mixed",
                        lambda self, P, T: np.array([0.5, 0.5]))

    with pytest.raises(ValueError, match="No common tangent was found"):
        build_tangents(binary_system(phase_symmetric), P_TEST, T_GAP)


def test_a_gap_whose_mixing_curve_has_no_two_feet_is_reported(phase_symmetric,
                                                              monkeypatch):
    """
    A gap the mixing curve cannot corroborate is an error, not an empty answer.

    ``_self_tangent`` unpacks two feet from ``minima_mixed`` and has already
    returned for the phase with no gap, so a shorter array means the phase is
    disagreeing with itself. Seeding a solve on one foot would converge on the
    trivial x1 == x2, and returning nothing would lose a two-phase field the
    diagram needs, so the length is guarded and the state named in the message.
    """
    assert not phase_symmetric.is_one_canyon(P_TEST, T_GAP)
    monkeypatch.setattr(type(phase_symmetric), "minima_mixed",
                        lambda self, P, T: np.array([0.5]))

    with pytest.raises(ValueError, match=f"P={P_TEST}, T={T_GAP}"):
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
