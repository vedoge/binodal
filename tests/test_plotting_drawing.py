"""
The renderer-neutral styling layer (``plotting.drawing``).

Imports nothing but NumPy and ``plotting.spec``, so this suite needs neither
``wolframclient`` nor ``matplotlib`` and runs everywhere.
"""

from __future__ import annotations

import numpy as np

from plotting.drawing import (COLOUR, Family, axis_label, curve, drawing, drawing3d,
                              surface)
from plotting.spec import BAR, KELVIN, Axis


class TestFamily:
    """Every family carries exactly one colour, defined exactly once."""

    def test_every_family_has_a_colour(self):
        for family in Family:
            assert family in COLOUR

    def test_colours_are_hex_strings(self):
        for value in COLOUR.values():
            assert isinstance(value, str)
            assert value.startswith("#")
            assert len(value) == 7

    def test_tangent_and_coincidence_share_a_colour(self):
        assert COLOUR[Family.TANGENT] == COLOUR[Family.COINCIDENCE]

    def test_univariant_and_stable_share_a_colour(self):
        assert COLOUR[Family.UNIVARIANT] == COLOUR[Family.STABLE]


class TestAxisLabel:
    """Labels name the variable and its display unit."""

    def test_names_the_variable_and_unit(self):
        assert axis_label(Axis("T", 298.15, 4000.0, unit=KELVIN)) == "T (K)"
        assert axis_label(Axis("P", 1.0e5, 2.0e9, unit=BAR)) == "P (bar)"

    def test_a_dimensionless_axis_is_labelled_bare(self):
        assert axis_label(Axis("X", 0.0, 1.0)) == "X"

    def test_an_explicit_label_wins(self):
        axis = Axis("X", 0.0, 1.0, label="Mole Fraction")
        assert axis_label(axis) == "Mole Fraction"


class TestCurveAndDrawing:
    """The plain records a figure is assembled from."""

    def test_a_curve_holds_its_arrays_and_family(self):
        x = np.array([0.0, 0.5, 1.0])
        y = np.array([1.0, 2.0, 3.0])
        c = curve(x, y, Family.PHASE)
        assert np.array_equal(c.x, x)
        assert np.array_equal(c.y, y)
        assert c.family is Family.PHASE
        assert c.dashed is False

    def test_a_drawing_holds_its_curves_and_axes(self):
        x_axis = Axis("X", 0.0, 1.0)
        y_axis = Axis("G", -1.0, 1.0, autoscale=True)
        c = curve(np.array([0.0, 1.0]), np.array([0.0, 1.0]), Family.PHASE)
        d = drawing((c,), x_axis, y_axis, caption="a caption")
        assert d.curves == (c,)
        assert d.x_axis is x_axis
        assert d.y_axis is y_axis
        assert d.caption == "a caption"
        assert d.marker is None

    def test_an_empty_drawing_is_allowed(self):
        d = drawing((), Axis("X", 0.0, 1.0), Axis("G", -1.0, 1.0))
        assert d.curves == ()

    def test_a_marker_is_an_xy_pair(self):
        d = drawing((), Axis("T", 298.15, 4000.0), Axis("P", 1.0e5, 2.0e9),
                    marker=(1000.0, 1.0e6))
        assert d.marker == (1000.0, 1.0e6)

    def test_curves_with_array_fields_do_not_raise_on_construction(self):
        """A regression guard: array-valued fields must not derive equality."""
        c1 = curve(np.array([1.0, 2.0]), np.array([3.0, 4.0]), Family.PHASE)
        c2 = curve(np.array([1.0, 2.0]), np.array([3.0, 4.0]), Family.PHASE)
        # Identity, not value equality -- dataclass eq is disabled for curve.
        assert c1 is not c2


def _overhanging_drawing3d() -> drawing3d:
    """A 3-D drawing with one surface inside its fixed V window and one running far past it.

    The overhang mimics the Helmholtz hull's low-pressure vapour feet
    (:func:`plotting.figures3d.helmholtz_surface_figure`), which sit at
    volumes an order of magnitude beyond the default ``V`` window and carry
    free energies far below anything inside it.
    """
    V_axis = Axis("V", 1.0e-6, 1.0e-3)
    X_axis = Axis("X", 0.0, 1.0)
    F_axis = Axis("F", -1.0e6, 1.0e6, autoscale=True)
    V, X = np.meshgrid(np.linspace(1.0e-5, 1.0e-3, 3), np.linspace(0.0, 1.0, 3))
    inside = surface(V, X, np.full_like(V, -100.0), label="phase", colour="#000000", key=0)
    V_out, X_out = np.meshgrid(np.linspace(1.0e-4, 1.0e-2, 3), np.linspace(0.0, 1.0, 3))
    Z_out = np.where(V_out > 1.0e-3, -1.0e4, -50.0)
    overhang = surface(V_out, X_out, Z_out, label="hull", colour="#000000", key="hull")
    return drawing3d((inside, overhang), (), V_axis, X_axis, F_axis)


class TestFramed:
    """drawing3d.framed keeps only points a backend will actually show."""

    def test_points_past_a_fixed_axis_are_dropped(self):
        V, X, Z = _overhanging_drawing3d().framed()
        assert V.max() <= 1.0e-3
        assert Z.min() == -100.0

    def test_an_autoscaled_axis_does_not_filter(self):
        d = _overhanging_drawing3d()
        _, _, Z = d.framed()
        assert Z.min() < -99.0 and Z.max() == -50.0

    def test_an_empty_drawing_gathers_nothing(self):
        d = drawing3d((), (), Axis("V", 1.0e-6, 1.0e-3), Axis("X", 0.0, 1.0),
                      Axis("F", -1.0, 1.0, autoscale=True))
        assert all(c.size == 0 for c in d.framed())
