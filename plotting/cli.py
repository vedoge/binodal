"""
Render one diagram of one worked example to an image file.

A thin verification harness over :mod:`plotting.figures`, secondary to the
figure functions themselves: it exists so a figure can be inspected as a PNG
without going through the Tkinter control panel, and so this project's own
``PROJECT_STRUCTURE.md`` reference to a ``binodal`` renderer is not aspirational.

Two renderers are available: ``mpl`` (the default, matching the live applet)
and ``wolfram`` (static publication export, unchanged from before this
project embedded matplotlib). Only the four diagram families
:mod:`plotting.figures` draws are supported -- G-X, T-X, P-X and P-T -- not
the full generality of :func:`plotting.spec.parse`.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import Literal

from model.examples import EXAMPLES, ExampleKey
from model.solvers import (sweep_isobaric_section, sweep_isothermal_section,
                           trace_coincidences, trace_critical,
                           trace_univariants)
from plotting import figures, figures3d
from plotting.drawing import drawing, drawing3d
from plotting.spec import (Axis, DiagramSpec, MapSpec, PotentialSpec,
                           SectionSpec, example_window, parse)

_SECTION_STEPS = 121
"""Number of sweep steps for a T-X or P-X panel; matches the applet's own
default sweep resolution closely enough to resolve every field edge."""

type Renderer = Literal["mpl", "wolfram"]


def _example_key(text: str) -> ExampleKey:
    """Parse a command-line example key: an integer if it is all digits.

    :param text: The key as typed, e.g. "5" or "1a".
    :type text: str
    :return: ``int(text)`` for a numbered example, otherwise ``text``.
    :rtype: ExampleKey
    """
    return int(text) if text.isdigit() else text


def binodal(diagram: str, example: ExampleKey, out: str | Path, *,
           renderer: Renderer = "mpl", tie_lines: bool = False,
           phases: bool = True, hull: bool = True,
           tangent_strips: bool = True) -> Path:
    """Render one diagram of one worked example to an image file.

    A two-axis diagram name -- "G-X-T", "G-X-P" or "F-V-X" -- renders a
    free-energy surface (:mod:`plotting.figures3d`) instead of one of the
    four flat panels; ``phases``, ``hull`` and ``tangent_strips`` select what
    it draws and are ignored by every other diagram. "F-V-X" draws a genuine
    tangent *plane* (:func:`~plotting.figures3d.helmholtz_surface_figure`);
    the other two draw ruled tangent-*line* strips
    (:func:`~plotting.figures3d.potential_surface_figure`) -- see that
    module's docstring for why the distinction is not cosmetic.

    :param diagram: Diagram name understood by :func:`plotting.spec.parse`:
        "G-X", "T-X", "P-X" or "P-T" for a flat panel, or "G-X-T", "G-X-P" or
        "F-V-X" for a free-energy surface.
    :type diagram: str
    :param example: The example's key in :data:`model.examples.EXAMPLES`.
    :type example: ExampleKey
    :param out: Path to write the rendered image to; the extension chooses
        the format.
    :type out: str or Path
    :param renderer: Which backend draws the figure: "mpl" (matplotlib, the
        live applet's own renderer) or "wolfram" (static publication export
        via a local Wolfram kernel).
    :type renderer: Literal["mpl", "wolfram"]
    :param tie_lines: Whether a T-X or P-X section also draws its two-phase
        chords. Ignored by every other diagram.
    :type tie_lines: bool
    :param phases: Whether a free-energy surface draws each phase's own
        surface. Ignored by every diagram but "G-X-T"/"G-X-P".
    :type phases: bool
    :param hull: Whether a free-energy surface draws the lower hull. Ignored
        by every diagram but "G-X-T"/"G-X-P".
    :type hull: bool
    :param tangent_strips: Whether a free-energy surface draws its ruled
        tangent-line strips. Ignored by every diagram but "G-X-T"/"G-X-P".
    :type tangent_strips: bool
    :return: The path written.
    :rtype: Path
    :raises KeyError: If no example carries that number.
    :raises NotImplementedError: If the diagram is not one the applet's grid
        or the free-energy-surface window draws.
    :raises ValueError: If ``renderer`` names neither backend.
    """
    ex = EXAMPLES[example]
    sys_ = ex.build()
    T_axis, P_axis, P, T = example_window(ex.T_range, ex.P_range, ex.state)
    spec = _windowed(parse(diagram), T_axis, P_axis, P, T)

    if isinstance(spec, PotentialSpec) and len(spec.axes) == 2:
        if spec.potential == "F":
            d3 = figures3d.helmholtz_surface_figure(
                spec, sys_, P_range=(P_axis.lo, P_axis.hi))
        else:
            d3 = figures3d.potential_surface_figure(spec, sys_)
        if not phases:
            d3 = dataclasses.replace(
                d3, surfaces=tuple(s for s in d3.surfaces if s.key == "hull"))
        if not hull:
            d3 = dataclasses.replace(
                d3, surfaces=tuple(s for s in d3.surfaces if s.key != "hull"))
        if not tangent_strips:
            d3 = dataclasses.replace(d3, strips=())
        return _export_surface(d3, Path(out), renderer)

    d = _drawing(spec, sys_, tie_lines=tie_lines)
    return _export(d, Path(out), renderer)


def _windowed(spec: DiagramSpec, T_axis: Axis, P_axis: Axis,
              P: float, T: float) -> DiagramSpec:
    """Move a parsed specification onto an example's window and state point.

    :func:`plotting.spec.parse` fills every range and slice from
    :data:`plotting.spec.DEFAULTS`; this swaps each T or P axis for the
    example's own and moves each fixed T or P to its state point, keeping
    every unit and every other axis as parsed.

    :param spec: The parsed specification.
    :type spec: DiagramSpec
    :param T_axis: The example's temperature axis.
    :type T_axis: Axis
    :param P_axis: The example's pressure axis.
    :type P_axis: Axis
    :param P: The state point's pressure, in Pa.
    :type P: float
    :param T: The state point's temperature, in K.
    :type T: float
    :return: The same specification over the example's window.
    :rtype: DiagramSpec
    """
    axis = {"T": T_axis, "P": P_axis}
    value = {"T": T, "P": P}

    def slice_(s):
        return dataclasses.replace(s, value=value.get(s.var, s.value))

    if isinstance(spec, PotentialSpec):
        return dataclasses.replace(
            spec, axes=tuple(axis.get(a.var, a) for a in spec.axes),
            fixed=tuple(slice_(s) for s in spec.fixed))
    if isinstance(spec, SectionSpec):
        return dataclasses.replace(spec, sweep=axis[spec.sweep.var],
                                   fixed=slice_(spec.fixed))
    if isinstance(spec, MapSpec):
        return dataclasses.replace(
            spec, x=T_axis, y=P_axis,
            resolution=((T_axis.hi - T_axis.lo) / 400.0,
                        (P_axis.hi - P_axis.lo) / 400.0))
    return spec


def _export(d: drawing, target: Path, renderer: Renderer) -> Path:
    """Render a flat drawing through the requested backend and write it out.

    :param d: The drawing to render.
    :type d: drawing
    :param target: Path to write to.
    :type target: Path
    :param renderer: "mpl" or "wolfram".
    :type renderer: Renderer
    :return: The path written.
    :rtype: Path
    :raises ValueError: If ``renderer`` names neither backend.
    """
    if renderer == "mpl":
        from plotting.backends.mpl import figure
        figure(d).savefig(target)
        return target
    if renderer == "wolfram":
        from plotting.backends.wolfram import render
        from plotting.kernel import kernel
        return kernel().export(render(d), target)
    raise ValueError(f"Unknown renderer {renderer!r}; expected 'mpl' or 'wolfram'.")


def _export_surface(d: drawing3d, target: Path, renderer: Renderer) -> Path:
    """Render a free-energy surface through the requested backend and write it out.

    :param d: The 3-D drawing to render.
    :type d: drawing3d
    :param target: Path to write to.
    :type target: Path
    :param renderer: "mpl" or "wolfram".
    :type renderer: Renderer
    :return: The path written.
    :rtype: Path
    :raises ValueError: If ``renderer`` names neither backend.
    """
    if renderer == "mpl":
        from plotting.backends.mpl import figure3d
        figure3d(d).savefig(target)
        return target
    if renderer == "wolfram":
        from plotting.backends.wolfram import render_surface
        from plotting.kernel import kernel
        return kernel().export(render_surface(d), target)
    raise ValueError(f"Unknown renderer {renderer!r}; expected 'mpl' or 'wolfram'.")


def _drawing(spec: DiagramSpec, sys_, *,
             tie_lines: bool = False) -> drawing:
    """Dispatch a diagram specification to its figure function.

    :param spec: The parsed diagram specification.
    :type spec: DiagramSpec
    :param sys_: The system to draw.
    :type sys_: model.thermo.system.binary_system
    :param tie_lines: Whether a section draws its two-phase chords.
    :type tie_lines: bool
    :return: The renderer-neutral drawing.
    :rtype: drawing
    :raises NotImplementedError: If the specification is a
        :class:`~plotting.spec.StateSpec`, or a
        :class:`~plotting.spec.PotentialSpec` other than G-X.
    """
    if isinstance(spec, PotentialSpec):
        return figures.potential_curve_figure(spec, sys_)

    if isinstance(spec, SectionSpec):
        if spec.sweep.var == "T":
            sec = sweep_isobaric_section(
                sys_, spec.fixed.value,
                (spec.sweep.lo, spec.sweep.hi), _SECTION_STEPS)
        else:
            sec = sweep_isothermal_section(
                sys_, spec.fixed.value,
                (spec.sweep.lo, spec.sweep.hi), _SECTION_STEPS)
        return figures.section_figure(spec, sec, tie_lines=tie_lines)

    if isinstance(spec, MapSpec):
        window, resolution = figures.map_trace_window(spec)
        tracks = {
            "univariant": trace_univariants(sys_, window, resolution),
            "coincidence": trace_coincidences(sys_, window, resolution),
            "critical": trace_critical(sys_, window, resolution),
        }
        return figures.map_figure(spec, tracks)

    raise NotImplementedError(
        f"plotting.cli only renders G-X, T-X, P-X and P-T diagrams; got "
        f"{type(spec).__name__}.")


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: ``python -m plotting.cli DIAGRAM EXAMPLE OUT``.

    :param argv: Argument vector, or None to use ``sys.argv``.
    :type argv: Optional[list[str]]
    :return: None.
    :rtype: None
    """
    parser = argparse.ArgumentParser(
        description="Render one diagram of one worked example to an image file.")
    parser.add_argument("diagram",
                        help="Diagram name, e.g. G-X, T-X, P-X, P-T, G-X-T, "
                             "G-X-P, F-V-X.")
    parser.add_argument("example", type=_example_key,
                        help=f"Example key, one of {list(EXAMPLES)}.")
    parser.add_argument("out", help="Output image path.")
    parser.add_argument("--renderer", choices=("mpl", "wolfram"), default="mpl",
                        help="Which backend draws the figure (default: mpl).")
    parser.add_argument("--tie-lines", action="store_true",
                        help="Draw two-phase tie lines on a T-X or P-X section.")
    parser.add_argument("--no-phases", dest="phases", action="store_false",
                        help="Omit individual phase surfaces from a "
                             "free-energy surface (G-X-T/G-X-P only).")
    parser.add_argument("--no-hull", dest="hull", action="store_false",
                        help="Omit the lower-hull surface from a free-energy "
                             "surface (G-X-T/G-X-P only).")
    parser.add_argument("--no-tangent-strips", dest="tangent_strips",
                        action="store_false",
                        help="Omit the ruled tangent-line strips from a "
                             "free-energy surface (G-X-T/G-X-P only).")
    args = parser.parse_args(argv)

    try:
        path = binodal(args.diagram, args.example, args.out,
                       renderer=args.renderer, tie_lines=args.tie_lines,
                       phases=args.phases, hull=args.hull,
                       tangent_strips=args.tangent_strips)
    finally:
        # A Wolfram session left open hangs the interpreter at exit; see
        # plotting.kernel.shutdown. Importing it needs no wolframclient.
        from plotting.kernel import shutdown
        shutdown()
    print(f"Wrote {path}")


if __name__ == "__main__":
    sys.exit(main())
