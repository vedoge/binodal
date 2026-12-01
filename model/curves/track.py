from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Iterator, NamedTuple

import numpy as np

type num = np.number[Any]


class Point(NamedTuple):
    """A single point in (P, T) phase diagram space.

    :ivar P: Pressure in Pa.
    :ivar T: Temperature in K.
    """

    P: num
    T: num


@dataclass
class Track:
    """Traced curve in (P, T) phase diagram space.

    An ordered polyline of Points produced by CurveTracer. Each point carries
    a parallel stability flag for later downgrading of metastable points.
    The ``phases`` field is an opaque tag (e.g., tuple of defining phases) for
    downstream drawing and de-duplication.

    :ivar points: Ordered list of (P, T) vertices.
    :ivar stable: Per-point stability flag (True by default); parallel to points.
    :ivar phases: Opaque phase identifier for this track.
    """

    points: list[Point] = field(default_factory=list)
    stable: list[bool] = field(default_factory=list)
    phases: tuple = ()

    def add(self, P: num, T: num, stable: bool = True) -> None:
        """Append a point to the track.

        :param P: Pressure in Pa.
        :type P: num
        :param T: Temperature in K.
        :type T: num
        :param stable: Whether point is globally stable (default: True).
        :type stable: bool
        """
        self.points.append(Point(P, T))
        self.stable.append(stable)

    def reversed(self) -> Track:
        """Return a copy of the track with its points in the opposite order.

        :return: New track running from this one's last point to its first,
                 with the stability flags reversed alongside and the same tag.
        :rtype: Track
        """
        return Track(self.points[::-1], self.stable[::-1], self.phases)

    def extend(self, other: Track) -> None:
        """Append every point of another track, in its order, to this one.

        Used to join the two legs traced from an interior seed. The other
        track's tag is not taken; this track keeps its own.

        :param other: Track whose points and stability flags are appended.
        :type other: Track
        """
        self.points.extend(other.points)
        self.stable.extend(other.stable)

    def point(self, i: int) -> Point:
        """Get the i-th point in the track.

        :param i: Index in points list.
        :type i: int
        :return: Point at index i.
        :rtype: Point
        :raises IndexError: If i is out of range.
        """
        return self.points[i]

    def contains(self, P: num, T: num, atol_P: num, atol_T: num) -> bool:
        """Check if any point lies within rectangular tolerance of (P, T).

        Used to suppress duplicate seeds. A curve reached from one boundary
        should not be retraced from the opposite boundary.

        :param P: Query pressure in Pa.
        :type P: num
        :param T: Query temperature in K.
        :type T: num
        :param atol_P: Pressure tolerance (half-width).
        :type atol_P: num
        :param atol_T: Temperature tolerance (half-width).
        :type atol_T: num
        :return: True if a point lies in the (P±atol_P, T±atol_T) region.
        :rtype: bool
        """
        for pt in self.points:
            if abs(P - pt.P) <= atol_P and abs(T - pt.T) <= atol_T:
                return True
        return False

    def __len__(self) -> int:
        """Return number of points in track.

        :return: Number of points.
        :rtype: int
        """
        return len(self.points)

    def __iter__(self) -> Iterator[Point]:
        """Iterate over points in track.

        :return: Iterator over Point objects.
        :rtype: Iterator[Point]
        """
        return iter(self.points)

    def __repr__(self) -> str:
        """Return string representation of track.

        :return: String with point count and phase identifier.
        :rtype: str
        """
        return f"Track(n={len(self.points)}, phases={self.phases})"


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
