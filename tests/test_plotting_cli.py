"""
``plotting.cli``: rendering one diagram of one example through either backend.

The mpl half needs neither a kernel nor a display -- ``binodal`` in "mpl" mode
never touches Tk, only ``matplotlib.figure.Figure.savefig``. The wolfram half
needs a real local kernel (not just the ``wolframclient`` library), carries
the ``wolfram`` marker, and is skipped without one.

This is also the one place :meth:`plotting.kernel.Kernel.export` itself gets
exercised: after this migration, the live applet never touches a kernel at
all, so nothing else in the suite calls it end to end.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from model.examples import EXAMPLES
from plotting._optional import HAVE_WOLFRAM
from plotting.cli import _drawing, _windowed, binodal
from plotting.spec import DEFAULTS, example_window, parse


class TestMplRenderer:
    """The default renderer: no kernel, no display."""

    def test_renders_a_gx_diagram_to_a_png(self, tmp_path: Path):
        out = binodal("G-X", 1, tmp_path / "gx.png")
        assert out.exists()
        assert out.stat().st_size > 0

    def test_renders_a_section_diagram(self, tmp_path: Path):
        out = binodal("T-X", 2, tmp_path / "tx.png", renderer="mpl")
        assert out.exists()
        assert out.stat().st_size > 0

    def test_an_unknown_renderer_is_rejected(self, tmp_path: Path):
        with pytest.raises(ValueError):
            binodal("G-X", 1, tmp_path / "gx.png", renderer="svg")  # type: ignore[arg-type]


class TestExampleWindow:
    """Every diagram opens on the example's own window and state, as the applet does.

    Example 11 is the regression case: its physics lives at 80-220 K and
    1-100 bar, entirely outside the applet's default window, so a figure
    drawn over the defaults is blank.
    """

    def _window(self, number: int):
        ex = EXAMPLES[number]
        return example_window(ex.T_range, ex.P_range, ex.state)

    def test_an_example_without_ranges_keeps_the_defaults(self):
        T_axis, P_axis, P, T = self._window(1)
        assert (T_axis, P_axis) == (DEFAULTS["T"], DEFAULTS["P"])
        assert P == pytest.approx(0.5 * (P_axis.lo + P_axis.hi))
        assert T == pytest.approx(0.5 * (T_axis.lo + T_axis.hi))

    def test_the_map_spans_the_example_window(self):
        window = self._window(11)
        spec = _windowed(parse("P-T"), *window)
        assert (spec.x.lo, spec.x.hi) == EXAMPLES[11].T_range
        assert (spec.y.lo, spec.y.hi) == EXAMPLES[11].P_range

    def test_a_section_sweeps_the_window_at_the_state_point(self):
        window = self._window(11)
        tx = _windowed(parse("T-X"), *window)
        px = _windowed(parse("P-X"), *window)
        P, T = EXAMPLES[11].state
        assert (tx.sweep.lo, tx.sweep.hi) == EXAMPLES[11].T_range
        assert tx.fixed.value == P
        assert (px.sweep.lo, px.sweep.hi) == EXAMPLES[11].P_range
        assert px.fixed.value == T

    def test_a_surface_takes_the_window_and_the_state_point(self):
        window = self._window(11)
        spec = _windowed(parse("G-X-T"), *window)
        T_axis = next(a for a in spec.axes if a.var == "T")
        assert (T_axis.lo, T_axis.hi) == EXAMPLES[11].T_range
        assert spec.fixed[0].value == EXAMPLES[11].state[0]

    def test_the_example_11_section_is_not_blank(self):
        window = self._window(11)
        d = _drawing(_windowed(parse("T-X"), *window), EXAMPLES[11].build())
        assert d.curves


@pytest.mark.wolfram
@pytest.mark.skipif(not HAVE_WOLFRAM,
                    reason="needs the wolframclient library (uv sync --extra wolfram)")
class TestWolframRenderer:
    """Static publication export, through a real local kernel."""

    def test_renders_a_gx_diagram_to_a_png(self, tmp_path: Path):
        out = binodal("G-X", 1, tmp_path / "gx.png", renderer="wolfram")
        assert out.exists()
        assert out.stat().st_size > 0
