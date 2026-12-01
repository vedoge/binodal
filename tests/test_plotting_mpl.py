"""
The matplotlib backend (``plotting.backends.mpl``).

``matplotlib.use("Agg")`` up front, and every figure is built directly with
``Figure()`` -- never ``pyplot`` -- so this suite needs no display and no Tk.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from plotting.backends import mpl
from plotting.drawing import COLOUR, Family, curve, drawing
from plotting.spec import Axis, pad_range


def _axes():
    fig = Figure()
    return fig, fig.add_subplot(111)


class TestScaling:
    """Log/linear scale follows the axis, not a matplotlib default."""

    def test_a_log_axis_is_set_log(self):
        _, ax = _axes()
        d = drawing((), Axis("P", 1.0e5, 2.0e9, scale="log"), Axis("X", 0.0, 1.0))
        mpl.draw(d, ax)
        assert ax.get_xscale() == "log"
        assert ax.get_yscale() == "linear"

    def test_a_linear_axis_is_set_linear(self):
        _, ax = _axes()
        d = drawing((), Axis("T", 298.15, 4000.0), Axis("X", 0.0, 1.0))
        mpl.draw(d, ax)
        assert ax.get_xscale() == "linear"
        assert ax.get_yscale() == "linear"


class TestLimits:
    """Fixed axes keep their own range; autoscaling axes are padded to data."""

    def test_a_fixed_axis_keeps_its_display_range(self):
        _, ax = _axes()
        x_axis = Axis("T", 298.15, 4000.0)
        y_axis = Axis("X", 0.0, 1.0)
        mpl.draw(drawing((), x_axis, y_axis), ax)
        assert ax.get_xlim() == pytest.approx(x_axis.display_range())
        assert ax.get_ylim() == pytest.approx(y_axis.display_range())

    def test_an_autoscaling_axis_is_padded_to_the_data(self):
        _, ax = _axes()
        x_axis = Axis("X", 0.0, 1.0)
        y_axis = Axis("G", -1.0e6, 1.0e6, autoscale=True)
        c = curve(np.array([0.0, 1.0]), np.array([-100.0, 300.0]), Family.PHASE)
        mpl.draw(drawing((c,), x_axis, y_axis), ax)
        expected = pad_range(-100.0, 300.0)
        assert ax.get_ylim() == pytest.approx(expected)

    def test_an_empty_autoscaling_axis_falls_back_to_its_display_range(self):
        """No data to pad to: must not raise (guards the all-NaN slice trap)."""
        _, ax = _axes()
        x_axis = Axis("X", 0.0, 1.0)
        y_axis = Axis("G", -1.0e6, 1.0e6, autoscale=True)
        mpl.draw(drawing((), x_axis, y_axis), ax)
        assert ax.get_ylim() == pytest.approx(y_axis.display_range())


class TestCurves:
    """Every curve round-trips onto the Axes, styled by family."""

    def test_curve_coordinates_round_trip(self):
        _, ax = _axes()
        x, y = np.array([0.0, 0.5, 1.0]), np.array([1.0, 2.0, 3.0])
        c = curve(x, y, Family.PHASE)
        mpl.draw(drawing((c,), Axis("X", 0.0, 1.0), Axis("G", 0.0, 4.0)), ax)
        assert len(ax.lines) == 1
        xy = ax.lines[0].get_xydata()
        assert np.allclose(xy[:, 0], x)
        assert np.allclose(xy[:, 1], y)

    def test_a_dashed_curve_gets_a_dashed_linestyle(self):
        _, ax = _axes()
        c = curve(np.array([0.0, 1.0]), np.array([0.0, 1.0]),
                  Family.METASTABLE, dashed=True)
        mpl.draw(drawing((c,), Axis("X", 0.0, 1.0), Axis("G", 0.0, 1.0)), ax)
        assert ax.lines[0].get_linestyle() == "--"

    def test_a_curve_is_coloured_by_its_family(self):
        _, ax = _axes()
        c = curve(np.array([0.0, 1.0]), np.array([0.0, 1.0]), Family.UNIVARIANT)
        mpl.draw(drawing((c,), Axis("X", 0.0, 1.0), Axis("G", 0.0, 1.0)), ax)
        import matplotlib.colors as mcolors
        assert mcolors.same_color(ax.lines[0].get_color(), COLOUR[Family.UNIVARIANT])

    def test_an_empty_drawing_still_draws_a_framed_empty_axes(self):
        _, ax = _axes()
        mpl.draw(drawing((), Axis("X", 0.0, 1.0), Axis("G", -1.0, 1.0)), ax)
        assert len(ax.lines) == 0
        for spine in ax.spines.values():
            assert spine.get_visible()


class TestMarker:
    def test_a_marker_adds_one_point(self):
        _, ax = _axes()
        d = drawing((), Axis("T", 298.15, 4000.0), Axis("P", 1.0e5, 2.0e9),
                    marker=(1000.0, 1.0e6))
        mpl.draw(d, ax)
        marker_lines = [ln for ln in ax.lines if ln.get_marker() == "o"]
        assert len(marker_lines) == 1
        xy = marker_lines[0].get_xydata()
        assert xy[0, 0] == pytest.approx(1000.0)
        assert xy[0, 1] == pytest.approx(1.0e6)

    def test_no_marker_adds_no_point(self):
        _, ax = _axes()
        mpl.draw(drawing((), Axis("X", 0.0, 1.0), Axis("G", -1.0, 1.0)), ax)
        assert not any(ln.get_marker() == "o" for ln in ax.lines)


class TestRedrawStyling:
    """ax.clear() re-reads rcParams; styling must survive a second draw."""

    def test_box_aspect_survives_a_second_draw(self):
        _, ax = _axes()
        d = drawing((), Axis("X", 0.0, 1.0), Axis("G", -1.0, 1.0))
        mpl.draw(d, ax)
        mpl.draw(d, ax)
        assert ax.get_box_aspect() == 1

    def test_minor_ticks_survive_a_second_draw(self):
        """ax.clear() wipes minor ticks; draw() must re-enable them every time."""
        _, ax = _axes()
        d = drawing((), Axis("X", 0.0, 1.0), Axis("G", -1.0, 1.0))
        mpl.draw(d, ax)
        mpl.draw(d, ax)
        assert len(ax.xaxis.get_minor_locator()()) > 0


class TestFigure:
    """The standalone-figure builder used by plotting.cli and ad hoc checks."""

    def test_builds_a_figure_with_one_drawn_axes(self):
        d = drawing((), Axis("X", 0.0, 1.0), Axis("G", -1.0, 1.0))
        fig = mpl.figure(d)
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1

    def test_never_touches_pyplot(self):
        """mpl.py imports no pyplot -- checked structurally, not by string search
        (its own docstring names ``pyplot`` in prose)."""
        import ast
        import inspect

        tree = ast.parse(inspect.getsource(mpl))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module)
        assert not any("pyplot" in root for root in roots)


class TestDraw3dClipping:
    """A surface running past a fixed 3-D axis is clipped, not drawn off the box."""

    def _draw(self):
        from tests.test_plotting_drawing import _overhanging_drawing3d

        fig = Figure()
        ax = fig.add_subplot(111, projection="3d")
        mpl.draw3d(_overhanging_drawing3d(), ax)
        return ax

    def test_a_fixed_axis_keeps_its_display_range(self):
        assert self._draw().get_xlim() == pytest.approx((1.0e-6, 1.0e-3))

    def test_the_autoscaled_axis_ignores_clipped_points(self):
        assert self._draw().get_zlim() == pytest.approx(pad_range(-100.0, -50.0))

    def test_every_mesh_is_clipped_to_the_axes(self):
        assert all(c._axlim_clip for c in self._draw().collections)


class TestDraw3dStrips:
    """A strip is drawn with every tie line it carries, never decimated."""

    def test_every_row_of_a_strip_is_drawn(self):
        from plotting.drawing import drawing3d, strip

        rows = 16
        X = np.column_stack([np.linspace(0.0, 0.5, rows), np.linspace(0.5, 1.0, rows)])
        Y = np.column_stack([np.zeros(rows), np.ones(rows)])
        Z = X**2 + Y
        st = strip(X, Y, Z, label="gap", colour="#000000", key=(0, 0))
        d = drawing3d((), (st,), Axis("X", 0.0, 1.0), Axis("T", 0.0, 1.0),
                      Axis("G", -1.0, 1.0, autoscale=True))
        fig = Figure()
        ax = fig.add_subplot(111, projection="3d")
        mpl.draw3d(d, ax)
        FigureCanvasAgg(fig).draw()  # a 3-D collection projects its faces only on draw
        (poly,) = ax.collections
        assert len(poly.get_paths()) == rows - 1


class TestDraw3dDragDetail:
    """Every surface has a hidden coarse copy that a drag swaps in."""

    def _draw(self, n: int = 101):
        from plotting.drawing import drawing3d, surface

        X, Y = np.meshgrid(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n))
        s = surface(X, Y, X * Y, label="a", colour="#000000", key=0)
        d = drawing3d((s,), (), Axis("X", 0.0, 1.0), Axis("T", 0.0, 1.0),
                      Axis("G", -1.0, 1.0, autoscale=True))
        fig = Figure()
        ax = fig.add_subplot(111, projection="3d")
        lod = mpl.draw3d(d, ax)
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        return ax, lod, canvas

    def _visible_faces(self, ax) -> int:
        return sum(len(c.get_paths()) for c in ax.collections if c.get_visible())

    def test_the_fine_copy_shows_at_rest(self):
        ax, _, _ = self._draw()
        assert self._visible_faces(ax) == 100 * 100

    def test_the_coarse_copy_replaces_it_while_dragging(self):
        ax, lod, canvas = self._draw()
        assert lod.set_coarse(True)
        canvas.draw()
        assert 0 < self._visible_faces(ax) <= mpl._DRAG_RCOUNT ** 2

    def test_releasing_restores_the_fine_copy(self):
        ax, lod, canvas = self._draw()
        lod.set_coarse(True)
        assert lod.set_coarse(False)
        canvas.draw()
        assert self._visible_faces(ax) == 100 * 100

    def test_a_swap_that_changes_nothing_reports_so(self):
        _, lod, _ = self._draw()
        assert not lod.set_coarse(False)
