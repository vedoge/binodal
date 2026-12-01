"""
Interior seeding of the P-T curve tracers.

The seed scan samples the window edges and ``interior_divisions - 1`` interior
isobars and isotherms, so a curve lying inside the window is found as long as it
crosses one of those lines. Tested on analytic error fields, where the expected
track is known exactly, for both the marching and the continuation tracer:

* a circle strictly inside the window is found as one closed track, and is not
  found by an edge-only scan;
* an arc with both ends inside the window is found as one track, running from
  one end, through its seed, to the other;
* a curve crossing the window boundary is traced exactly as an edge-only scan
  traces it;
* a circle small enough to fit inside one cell of the scan grid is missed, which
  is the documented limit.

Then the scan grid itself: the edges come first and exactly as before, and the
interior lines sit at the quarters of each axis.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pytest
from numpy.typing import NDArray

from model.curves.continuation import continuation_tracer
from model.curves.curve_tracer import CurveTracer
from model.curves.track import Track

# A 100 x 100 window at 400 x 400 pixels, in arbitrary units: the tracers only
# see numbers, so the geometry is easiest to read without Pa and K.
WINDOW = (0.0, 0.0, 100.0, 100.0)
RESOLUTION = (0.25, 0.25)
TOL = 1.0e-3
SLOPE = 1.0
"""Error per unit distance from the curve: a V-shaped zero, as a real field's."""

# Wholly inside the window, and crossing the interior lines P = 50 and T = 50
# twice each without touching any of them tangentially.
CENTRE, RADIUS = (42.0, 55.0), 15.0


def _circle_error(centre: tuple[float, float], radius: float):
    """Error field vanishing on a circle: the distance from it, scaled."""
    def error(P: float, T: float) -> float:
        return SLOPE * abs(float(np.hypot(P - centre[0], T - centre[1])) - radius)
    return error


def _arc_error(P: float, T: float) -> float:
    """Error field vanishing on the circle's arc left of ``P = CENTRE[0] + RADIUS/2``.

    The distance to the arc: to the circle where the nearest point of the circle
    lies on the arc, to the nearer end of the arc otherwise.
    """
    dP, dT = P - CENTRE[0], T - CENTRE[1]
    rho = float(np.hypot(dP, dT))
    if rho > 0.0 and CENTRE[0] + RADIUS * dP / rho <= _ARC_P_END:
        return SLOPE * abs(rho - RADIUS)
    return SLOPE * min(float(np.hypot(P - _ARC_P_END, T - T_end)) for T_end in _ARC_T_ENDS)


_ARC_P_END = CENTRE[0] + 0.5 * RADIUS
_ARC_T_ENDS = tuple(CENTRE[1] + s * RADIUS * np.sqrt(0.75) for s in (-1.0, 1.0))


class _circle_equations:
    """The circle ``|(P, T) - centre| = radius`` as continuation equations.

    One equation in P and T and no composition unknowns, like
    :class:`~model.solvers.coincidence.degenerate_equations`. With ``P_end``
    set, the curve ends physically where P exceeds it, which cuts the circle to
    the arc :func:`_arc_error` vanishes on.
    """

    energy_scale = 1.0

    def __init__(self, centre: tuple[float, float], radius: float,
                 P_end: Optional[float] = None):
        self.centre, self.radius, self.P_end = centre, radius, P_end

    def seed(self, P: float, T: float) -> NDArray[np.float64]:
        return np.empty(0)

    def F(self, P: float, T: float, u: NDArray[np.float64]) -> NDArray[np.float64]:
        rho = float(np.hypot(P - self.centre[0], T - self.centre[1]))
        return np.array([SLOPE * (rho - self.radius)])

    def jacobian(self, P: float, T: float, u: NDArray[np.float64]):
        dP, dT = P - self.centre[0], T - self.centre[1]
        rho = float(np.hypot(dP, dT))
        return (np.array([SLOPE * dP / rho]), np.array([SLOPE * dT / rho]),
                np.zeros((1, 0)))

    def energy_rows(self) -> NDArray[np.bool_]:
        return np.ones(1, dtype=bool)

    def stop_reason(self, P: float, T: float, u: NDArray[np.float64]) -> Optional[str]:
        if self.P_end is not None and P > self.P_end:
            return "end of arc"
        return None

    def update(self, P: float, T: float, u: NDArray[np.float64]) -> None:
        return None

    def record(self, P: float, T: float, u: NDArray[np.float64]) -> tuple[float, float]:
        return (P, T)


def _trace(method: str, error, equations=None, **kwargs) -> list[Track]:
    """Trace a field with the marching or the continuation tracer."""
    if method == "march":
        return CurveTracer(error, WINDOW, RESOLUTION, tol=TOL, **kwargs).trace()
    return continuation_tracer(error, equations, WINDOW, RESOLUTION, tol=TOL,
                               **kwargs).trace()


def _radii(track: Track, centre: tuple[float, float]) -> NDArray[np.float64]:
    """Distance of every vertex of a track from a centre."""
    return np.array([np.hypot(p.P - centre[0], p.T - centre[1]) for p in track])


@pytest.mark.parametrize("method", ["march", "continuation"])
def test_a_circle_inside_the_window_is_missed_by_the_edge_scan(method):
    tracks = _trace(method, _circle_error(CENTRE, RADIUS),
                    _circle_equations(CENTRE, RADIUS), interior_divisions=1)
    assert tracks == []


@pytest.mark.parametrize("method", ["march", "continuation"])
def test_a_circle_inside_the_window_is_traced_once_and_closed(method):
    (track,) = _trace(method, _circle_error(CENTRE, RADIUS),
                      _circle_equations(CENTRE, RADIUS))
    assert track.point(0) == track.point(-1)
    assert np.allclose(_radii(track, CENTRE), RADIUS, atol=2 * TOL / SLOPE + 1e-6)
    # Once round, not twice: the arc length between vertices adds up to the
    # circumference, to within a pixel's worth of chord shortfall.
    P, T = np.array(track.points).T
    length = float(np.sum(np.hypot(np.diff(P), np.diff(T))))
    assert length == pytest.approx(2 * np.pi * RADIUS, rel=0.02)
    # And it goes all the way round: every direction from the centre is covered.
    angles = np.sort(np.arctan2(T - CENTRE[1], P - CENTRE[0]))
    assert np.max(np.diff(angles)) < 4 * RESOLUTION[0] / RADIUS


@pytest.mark.parametrize("method", ["march", "continuation"])
def test_an_arc_ending_inside_the_window_is_traced_end_to_end(method):
    (track,) = _trace(method, _arc_error,
                      _circle_equations(CENTRE, RADIUS, P_end=_ARC_P_END))
    assert np.allclose(_radii(track, CENTRE), RADIUS, atol=2 * TOL / SLOPE + 1e-6)
    ends = sorted([track.point(0).T, track.point(-1).T])
    # Each leg stops within a step of its end of the arc.
    step = 2 * RESOLUTION[0]
    assert ends[0] == pytest.approx(_ARC_T_ENDS[0], abs=step)
    assert ends[1] == pytest.approx(_ARC_T_ENDS[1], abs=step)
    assert all(p.P <= _ARC_P_END + step for p in track)
    # One ordered polyline: temperature is monotone along the left arc's two
    # halves, so the angle from the centre is monotone along the whole track.
    angles = np.unwrap([np.arctan2(p.T - CENTRE[1], p.P - CENTRE[0]) for p in track])
    turns = np.diff(angles)
    assert np.all(turns > 0) or np.all(turns < 0)


class _line_equations:
    """The line ``T = 0.5 P + 20`` as continuation equations."""

    energy_scale = 1.0

    def seed(self, P, T):
        return np.empty(0)

    def F(self, P, T, u):
        return np.array([SLOPE * (T - 0.5 * P - 20.0)])

    def jacobian(self, P, T, u):
        return np.array([-0.5 * SLOPE]), np.array([SLOPE]), np.zeros((1, 0))

    def energy_rows(self):
        return np.ones(1, dtype=bool)

    def stop_reason(self, P, T, u):
        return None

    def update(self, P, T, u):
        return None

    def record(self, P, T, u):
        return (P, T)


@pytest.mark.parametrize("method", ["march", "continuation"])
def test_a_curve_crossing_the_edges_is_traced_as_by_the_edge_scan(method):
    def error(P, T):
        return SLOPE * abs(T - 0.5 * P - 20.0) / np.hypot(1.0, 0.5)
    edge_only = _trace(method, error, _line_equations(), interior_divisions=1)
    default = _trace(method, error, _line_equations())
    assert len(edge_only) == len(default) == 1
    assert default[0].points == edge_only[0].points


@pytest.mark.parametrize("method", ["march", "continuation"])
def test_a_circle_inside_one_cell_is_missed(method):
    """The documented limit: a curve inside one of the 16 cells meets no line."""
    centre, radius = (12.5, 12.5), 5.0
    assert _trace(method, _circle_error(centre, radius),
                  _circle_equations(centre, radius)) == []


def test_the_scan_grid_is_the_old_edge_grid_then_the_quarter_lines():
    tracer = CurveTracer(lambda P, T: 0.0, WINDOW, RESOLUTION)
    grid = tracer.scan_grid()
    assert len(grid) == 10
    assert tracer.edge_grid() == grid[:4]
    assert [line[0][0] for line in grid[:2]] == [0.0, 100.0]
    assert [line[0][1] for line in grid[2:4]] == [0.0, 100.0]
    assert {line[0][0] for line in grid[4:7]} == {25.0, 50.0, 75.0}
    assert all(len({P for P, _ in line}) == 1 for line in grid[4:7])
    assert {line[0][1] for line in grid[7:]} == {25.0, 50.0, 75.0}
    assert all(len({T for _, T in line}) == 1 for line in grid[7:])
    assert len(CurveTracer(lambda P, T: 0.0, WINDOW, RESOLUTION,
                           interior_divisions=1).scan_grid()) == 4


def test_interior_divisions_below_one_is_rejected():
    with pytest.raises(ValueError):
        CurveTracer(lambda P, T: 0.0, WINDOW, RESOLUTION, interior_divisions=0)


def test_track_reversed_and_extend_keep_stability_parallel():
    track = Track()
    track.add(1.0, 2.0, stable=True)
    track.add(3.0, 4.0, stable=False)
    back = track.reversed()
    assert [tuple(p) for p in back] == [(3.0, 4.0), (1.0, 2.0)]
    assert back.stable == [False, True]
    back.extend(track)
    assert len(back) == 4 and back.stable == [False, True, True, False]
