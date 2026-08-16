"""
``Track`` and ``Point``: the polyline a traced univariant curve is stored in.

A track is the output side of curve tracing -- an ordered list of (P, T)
vertices with a parallel stability flag per vertex. Two invariants carry the
weight. The two lists must stay the same length and the same order, since a
point's stability is looked up by its index; and ``contains`` must answer the
duplicate-seed question exactly, because it is what stops a curve reached from
one boundary of the diagram from being traced a second time from the opposite
boundary.

The tolerance ``contains`` takes is rectangular and per-axis, which is the right
shape for a (P, T) box whose two axes differ by five orders of magnitude in SI
units. The tests below pin that it is a box and not a disc.
"""

from __future__ import annotations

import pytest

from model.curves.track import Point, Track


@pytest.fixture
def track() -> Track:
    """A three-point track with a metastable middle vertex."""
    result = Track(phases=("solid", "liquid"))
    result.add(1.0e5, 300.0)
    result.add(2.0e5, 400.0, stable=False)
    result.add(3.0e5, 500.0)
    return result


# ---------------------------------------------------------------------------
# Point
# ---------------------------------------------------------------------------


def test_point_exposes_pressure_and_temperature_by_name():
    """A Point is read by field name at the call sites that build tracks."""
    point = Point(1.0e5, 300.0)
    assert point.P == 1.0e5 and point.T == 300.0


def test_point_unpacks_in_pressure_temperature_order():
    """
    Being a NamedTuple, a Point also unpacks positionally, and the order is
    (P, T) -- the same order every method in the model takes them in.
    """
    P, T = Point(1.0e5, 300.0)
    assert (P, T) == (1.0e5, 300.0)


def test_points_compare_by_value():
    """Tuple equality, so two vertices at the same state compare equal."""
    assert Point(1.0e5, 300.0) == Point(1.0e5, 300.0)
    assert Point(1.0e5, 300.0) != Point(1.0e5, 301.0)


# ---------------------------------------------------------------------------
# Construction and accumulation
# ---------------------------------------------------------------------------


def test_a_new_track_is_empty():
    """A default-constructed track has no points, no flags, and no phase tag."""
    fresh = Track()
    assert len(fresh) == 0
    assert fresh.points == [] and fresh.stable == [] and fresh.phases == ()


def test_default_containers_are_not_shared_between_tracks():
    """
    Each track gets its own lists.

    The dataclass uses ``default_factory`` for both; a bare mutable default
    would make every track append into the same list, silently merging curves.
    """
    first, second = Track(), Track()
    first.add(1.0e5, 300.0)
    assert len(second) == 0


def test_add_appends_a_point_and_a_flag(track):
    """Every added point contributes one vertex and one stability flag."""
    assert len(track) == 3
    assert len(track.points) == len(track.stable) == 3


def test_points_are_stored_in_the_order_they_were_added(track):
    """
    A track is a polyline, so order is its content: reordering the vertices
    would redraw the curve.
    """
    assert track.points == [Point(1.0e5, 300.0),
                            Point(2.0e5, 400.0),
                            Point(3.0e5, 500.0)]


def test_points_are_stable_by_default(track):
    """
    A point is stable unless the caller says otherwise -- metastability is
    established later, by comparison against the rest of the diagram.
    """
    assert track.stable == [True, False, True]


def test_stability_flags_stay_aligned_with_their_points(track):
    """
    The flag at index i belongs to the point at index i.

    Nothing else ties the two lists together, so this alignment is the whole
    contract of the parallel-array design.
    """
    for i, point in enumerate(track.points):
        assert track.stable[i] == (point.T != 400.0)


def test_phases_tag_is_carried_through(track):
    """
    The phase tag is opaque to Track but is what downstream drawing and
    de-duplication key on, so it must survive construction unchanged.
    """
    assert track.phases == ("solid", "liquid")


# ---------------------------------------------------------------------------
# Access
# ---------------------------------------------------------------------------


def test_point_returns_the_vertex_at_an_index(track):
    """``point(i)`` is the indexed read the tracer uses to walk a curve."""
    assert track.point(0) == Point(1.0e5, 300.0)
    assert track.point(2) == Point(3.0e5, 500.0)


def test_point_accepts_a_negative_index(track):
    """
    Negative indexing works, which is how a tracer extends a curve from the end
    it most recently reached.
    """
    assert track.point(-1) == Point(3.0e5, 500.0)


def test_point_raises_past_the_end(track):
    """An out-of-range index raises, as the docstring promises."""
    with pytest.raises(IndexError):
        track.point(3)


def test_iteration_yields_points_not_flags(track):
    """Iterating a track walks its vertices; the flags are read by index."""
    assert list(track) == track.points


def test_iteration_can_be_restarted(track):
    """``__iter__`` hands back a fresh iterator, so a track can be walked twice."""
    assert list(track) == list(track)


def test_len_counts_points(track):
    """Length is the vertex count."""
    assert len(track) == 3


def test_repr_reports_the_size_and_the_phase_tag(track):
    """
    The repr identifies which curve a track is and how far it got, which is what
    a tracer's diagnostics need from it.
    """
    text = repr(track)
    assert "n=3" in text and "solid" in text and "liquid" in text


# ---------------------------------------------------------------------------
# contains: duplicate-seed suppression
# ---------------------------------------------------------------------------


def test_contains_finds_an_exact_vertex(track):
    """A point already on the track is contained at any tolerance."""
    assert track.contains(2.0e5, 400.0, 0.0, 0.0)


def test_contains_accepts_a_point_inside_the_tolerance_box(track):
    """A near miss within tolerance on both axes counts as already traced."""
    assert track.contains(2.0e5 + 500.0, 400.0 + 1.0, 1.0e3, 5.0)


def test_contains_is_inclusive_at_the_tolerance_boundary(track):
    """
    The comparison is ``<=``, so a point exactly at the tolerance is inside.

    Worth pinning: an exclusive boundary would let a seed sitting precisely one
    step away from a traced vertex start a duplicate curve.
    """
    assert track.contains(2.0e5 + 1.0e3, 400.0 + 5.0, 1.0e3, 5.0)


def test_contains_rejects_a_point_outside_the_box(track):
    """A point beyond tolerance on both axes is a genuinely new seed."""
    assert not track.contains(9.0e5, 900.0, 1.0e3, 5.0)


def test_contains_requires_both_axes_to_match(track):
    """
    The tolerance is a rectangle, not a radius: matching in P alone or in T
    alone is not a match.

    Pressures are ~1e5 and temperatures ~1e2 in SI, so a Euclidean tolerance
    would be dominated by the pressure axis and would treat almost every
    same-pressure seed as a duplicate.
    """
    assert not track.contains(2.0e5, 900.0, 1.0e3, 5.0)
    assert not track.contains(9.0e5, 400.0, 1.0e3, 5.0)


def test_contains_scans_the_whole_track(track):
    """Any vertex may match, not just the first or the last."""
    assert track.contains(1.0e5, 300.0, 1.0, 1.0)
    assert track.contains(3.0e5, 500.0, 1.0, 1.0)


def test_contains_is_symmetric_about_a_vertex(track):
    """
    The tolerance applies in both directions, so approaching a vertex from
    either side is the same match. This is the case the duplicate-seed guard
    actually faces: the second trace arrives from the opposite boundary.
    """
    assert track.contains(2.0e5 - 500.0, 400.0 - 1.0, 1.0e3, 5.0)
    assert track.contains(2.0e5 + 500.0, 400.0 + 1.0, 1.0e3, 5.0)


def test_an_empty_track_contains_nothing():
    """
    An empty track matches no seed at any tolerance -- the first trace of a
    curve must never be suppressed.
    """
    assert not Track().contains(1.0e5, 300.0, 1.0e9, 1.0e9)
