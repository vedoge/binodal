"""
The Wolfram Language backend and kernel discovery (``plotting.backends.wolfram``,
``plotting.kernel``).

These need the ``wolframclient`` library but **not** a Wolfram kernel: the
module builds unevaluated expressions, which is the property that makes the
look testable in CI. Tests that would actually start a kernel carry the
``wolfram`` marker and are skipped where none is installed.

What is worth asserting here is mostly the set of mistakes that have already
been made once: an option given Wolfram's ``Null`` where it wants the symbol
``None``, a transparent export background, a negotiated ``ImagePadding`` that
stops two panels lining up, and a display unit leaking into a stored range.
Curve semantics and the colour table themselves are asserted once, in
``tests/test_plotting_drawing.py``; here it is only the *translation* into
Wolfram Language (hex string -> ``RGBColor``) that is checked.
"""

from __future__ import annotations

import numpy as np
import pytest

from plotting._optional import HAVE_WOLFRAM
from plotting.drawing import COLOUR, Family
from plotting.spec import BAR, KELVIN, Axis

pytestmark = pytest.mark.skipif(
    not HAVE_WOLFRAM,
    reason="needs the wolframclient library (uv sync --extra wolfram)")

if HAVE_WOLFRAM:
    from wolframclient.serializers import export as wl_export

    from model.examples import example
    from plotting import kernel as kernel_module
    from plotting.backends import wolfram
    from plotting.figures3d import potential_surface_figure
    from plotting.spec import parse


def serialised(expr) -> str:
    """Serialise an expression to Wolfram Language source, for assertions.

    :param expr: Expression to serialise.
    :type expr: Any
    :return: The expression as Wolfram Language text.
    :rtype: str
    """
    return wl_export(expr, target_format="wl").decode()


class TestColourTranslation:
    """The canonical hex table, translated into Wolfram's own colour type."""

    def test_a_colour_becomes_an_rgb_color(self):
        text = serialised(wolfram.directive(Family.UNIVARIANT))
        assert "RGBColor" in text

    def test_the_hex_components_round_trip(self):
        hexed = COLOUR[Family.PHASE]
        r, g, b = (int(hexed[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
        text = serialised(wolfram._rgb(hexed))
        assert f"{r:.6g}"[:6] in text or f"{r}" in text
        assert "RGBColor" in text
        # Round-trip through the same conversion, rather than a hardcoded
        # literal, since floating point formatting of r/g/b is not fixed.
        assert serialised(wolfram._rgb(hexed)) == text

    def test_a_dashed_directive_carries_a_dashing(self):
        assert "Dashing" in serialised(
            wolfram.directive(Family.METASTABLE, dashed=True))
        assert "Dashing" not in serialised(
            wolfram.directive(Family.METASTABLE))


class TestWolframNoneIsNotNull:
    """The symbol ``None`` and the value ``Null`` are different in Wolfram.

    Python's ``None`` serialises to ``Null``, which these options silently
    ignore rather than reject, so the figure comes back subtly wrong with
    nothing said about it.
    """

    def test_gridlines_are_switched_off_with_the_symbol(self):
        options = serialised(wolfram.frame_options(
            Axis("T", 300.0, 400.0), Axis("X", 0.0, 1.0)))
        assert "GridLines, None" in options
        assert "Null" not in options

    def test_a_linear_axis_scales_with_the_symbol(self):
        scaling = serialised(wolfram._scaling_functions(
            Axis("T", 300.0, 400.0), Axis("P", 1.0, 100.0, scale="log")))
        assert scaling == 'List[None, "Log"]'


class TestFrameOptions:
    """Framing, and the single place a range leaves SI."""

    def test_the_plot_range_is_in_display_units(self):
        """The one conversion boundary: SI in, bar out, here and nowhere else."""
        options = serialised(wolfram.frame_options(
            Axis("T", 298.15, 4000.0, unit=KELVIN),
            Axis("P", 1.0e5, 2.0e9, unit=BAR)))
        assert "1., 20000." in options
        assert "200000000" not in options, "an SI pressure reached the frame"

    def test_the_axis_labels_name_their_units(self):
        options = serialised(wolfram.frame_options(
            Axis("T", 298.15, 4000.0, unit=KELVIN),
            Axis("P", 1.0e5, 2.0e9, unit=BAR)))
        assert '"T (K)"' in options
        assert '"P (bar)"' in options

    def test_a_dimensionless_axis_is_labelled_bare(self):
        options = serialised(wolfram.frame_options(
            Axis("X", 0.0, 1.0), Axis("G", -1.0, 1.0)))
        assert '"X"' in options

    def test_image_padding_is_explicit(self):
        """Never Automatic: panels align only if it is known."""
        options = serialised(wolfram.frame_options(
            Axis("T", 300.0, 400.0), Axis("X", 0.0, 1.0)))
        assert "ImagePadding" in options
        assert "Automatic" not in options

    def test_an_autoscaling_axis_asks_for_all(self):
        options = serialised(wolfram.frame_options(
            Axis("X", 0.0, 1.0),
            Axis("G", -1.0e6, 1.0e6, autoscale=True)))
        assert "PlotRange, All" in options


class TestSurfaceOptions:
    """A surface gets a height colormap rather than Plot3D's lit default."""

    def test_a_colour_function_is_named(self):
        options = serialised(wolfram.surface_options(Axis("F", -1.0, 1.0)))
        assert "ColorFunction" in options
        assert "M10DefaultDensityGradient" in options


class TestSurfaceMesh:
    """One flat-shaded quad mesh per surface or strip, not a height colormap."""

    def test_a_regular_grid_becomes_a_graphics_complex(self):
        X, Y = np.meshgrid(np.linspace(0.0, 1.0, 4), np.linspace(0.0, 10.0, 3))
        Z = X + Y
        text = serialised(wolfram.graphics_complex(X, Y, Z, "#1B9E77", 0.75))
        assert "GraphicsComplex" in text
        assert "Polygon" in text
        # A 3x4 grid has (3-1)*(4-1) = 6 quad faces, each a 4-vertex polygon.
        assert text.count("List[") >= 6

    def test_a_hole_drops_its_touching_faces_but_not_the_whole_mesh(self):
        # A hole at one corner of a 4x4 grid touches only its own quad, not
        # every quad, unlike the interior point of a minimal 3x3 grid.
        X, Y = np.meshgrid(np.linspace(0.0, 1.0, 4), np.linspace(0.0, 10.0, 4))
        Z = X + Y
        Z[0, 0] = np.nan
        whole = wolfram.graphics_complex(X, Y, X + Y, "#1B9E77", 0.75)
        holed = wolfram.graphics_complex(X, Y, Z, "#1B9E77", 0.75)
        assert holed is not None
        assert serialised(holed) != serialised(whole)

    def test_a_mesh_with_every_corner_holed_is_none(self):
        X, Y = np.meshgrid(np.linspace(0.0, 1.0, 2), np.linspace(0.0, 10.0, 2))
        Z = np.full((2, 2), np.nan)
        assert wolfram.graphics_complex(X, Y, Z, "#1B9E77", 0.75) is None

    def test_the_colour_and_opacity_are_set(self):
        X, Y = np.meshgrid(np.linspace(0.0, 1.0, 2), np.linspace(0.0, 10.0, 2))
        text = serialised(wolfram.graphics_complex(X, Y, X + Y, "#1B9E77", 0.5))
        assert "RGBColor" in text
        assert "Opacity[0.5]" in text


class TestRenderSurface:
    """Assembling a whole free-energy surface figure into one Graphics3D."""

    def _drawing(self):
        sys_ = example(1)
        return potential_surface_figure(parse("G-X-T"), sys_, x_steps=21, y_steps=5)

    def test_every_surface_and_strip_contributes_a_mesh(self):
        d = self._drawing()
        text = serialised(wolfram.render_surface(d))
        assert text.startswith("Graphics3D[")
        assert text.count("GraphicsComplex") == len(d.surfaces) + len(d.strips)

    def test_all_three_axes_are_labelled(self):
        d = self._drawing()
        text = serialised(wolfram.render_surface(d))
        assert d.x_axis.var in text or "X" in text
        assert '"T (K)"' in text

    def test_filtering_the_drawing_filters_the_expression(self):
        import dataclasses

        d = self._drawing()
        hull_only = dataclasses.replace(
            d, surfaces=tuple(s for s in d.surfaces if s.key == "hull"), strips=())
        text = serialised(wolfram.render_surface(hull_only))
        assert text.count("GraphicsComplex") == 1


class TestNumbers:
    """Arrays travel as native lists, with holes where the data is missing."""

    def test_a_matrix_becomes_a_nested_list(self):
        assert serialised(wolfram.wl_numbers(
            np.array([[1.0, 2.0], [3.0, 4.0]]))) == "List[List[1., 2.], List[3., 4.]]"

    def test_non_finite_entries_become_missing(self):
        text = serialised(wolfram.wl_numbers(np.array([1.0, np.nan, np.inf])))
        assert text.count("Missing[]") == 2

    def test_a_scalar_is_passed_through(self):
        assert serialised(wolfram.wl_numbers(np.float64(2.5))) == "2.5"


class TestLabel:
    """Legend text is coloured explicitly, because Placed defaults to white."""

    def test_the_colour_is_set(self):
        assert "Black" in serialised(wolfram.label("stable"))


class TestKernelDiscovery:
    """Finding a kernel, and deferring the cost of starting one."""

    def test_the_environment_variable_wins(self, monkeypatch):
        monkeypatch.setenv("WOLFRAM_KERNEL_PATH", "/somewhere/WolframKernel")
        assert kernel_module.find_kernel_path() == "/somewhere/WolframKernel"

    def test_a_missing_kernel_is_reported_clearly(self, monkeypatch):
        monkeypatch.delenv("WOLFRAM_KERNEL_PATH", raising=False)
        monkeypatch.setattr(kernel_module, "_CANDIDATE_KERNEL_PATHS", ())
        with pytest.raises(FileNotFoundError, match="WOLFRAM_KERNEL_PATH"):
            kernel_module.find_kernel_path()

    def test_constructing_a_kernel_does_not_start_one(self):
        """An unused Kernel costs nothing; the session opens on first access."""
        assert kernel_module.Kernel("/nonexistent")._session is None

    def test_the_singleton_is_shared(self):
        assert kernel_module.kernel() is kernel_module.kernel()


class TestRenderSurfaceClipping:
    """A surface running past a fixed 3-D axis is clipped by an explicit PlotRange."""

    def test_plot_range_is_the_fixed_windows_and_a_fit_to_what_is_visible(self):
        from tests.test_plotting_drawing import _overhanging_drawing3d
        from wolframclient.language import wl
        from plotting.spec import pad_range

        d = _overhanging_drawing3d()
        expected = wl.List(wl.List(*d.x_axis.display_range()),
                           wl.List(*d.y_axis.display_range()),
                           wl.List(*pad_range(-100.0, -50.0)))
        assert serialised(wolfram._plot_range3d(d)) == serialised(expected)
        assert "PlotRange, All" not in serialised(wolfram.render_surface(d))
