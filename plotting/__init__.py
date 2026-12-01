"""
Figures, built as renderer-neutral records and drawn by one of two backends.

The presentation half of the project. ``model`` computes and knows nothing
about this package; ``plotting`` renders and imports from ``model``; ``app``
presents and imports from ``plotting``. The dependency runs one way only, and
``tests/test_presentation_boundary.py`` enforces it mechanically.

:mod:`plotting.figures` builds a :class:`~plotting.drawing.drawing` from a
:class:`~plotting.spec.DiagramSpec` and model output, importing neither
renderer; :mod:`plotting.backends.mpl` draws it live in the Tkinter applet,
and :mod:`plotting.backends.wolfram` turns it into an *unevaluated* Wolfram
Language expression for static export through :mod:`plotting.kernel`.

Only :mod:`plotting.spec` and :mod:`plotting.drawing` are imported here --
both need nothing beyond NumPy, so this package still imports cleanly with no
optional dependency, and indeed no ``model`` dependency, installed at all.
:mod:`plotting.figures` (which reaches into ``model``), :mod:`plotting.kernel`
and both entries in :mod:`plotting.backends` are imported on use rather than
here: ``matplotlib`` is a hard project dependency, but *this* module's job is
to stay importable even in an environment that has installed neither it nor
``wolframclient``, so a caller can ask :data:`HAVE_WOLFRAM` and get a useful
answer rather than a ``ModuleNotFoundError`` from somewhere deep inside a
figure.
"""

from plotting._optional import HAVE_WOLFRAM, require_wolfram
from plotting.drawing import COLOUR, Family, axis_label, curve
from plotting.spec import (BAR, DEFAULTS, J_PER_MOL, KELVIN, MASK,
                           M3_PER_MOL, MOLE_FRACTION, PA, RAISE, Axis,
                           DiagramSpec, MapSpec, PotentialSpec, SectionSpec,
                           Slice, StateSpec, Unit, pad_range, parse)

__all__ = [
    "HAVE_WOLFRAM", "require_wolfram",
    "Axis", "Slice", "Unit",
    "PotentialSpec", "StateSpec", "SectionSpec", "MapSpec", "DiagramSpec",
    "parse", "pad_range", "DEFAULTS",
    "PA", "BAR", "KELVIN", "J_PER_MOL", "M3_PER_MOL", "MOLE_FRACTION",
    "MASK", "RAISE",
    "Family", "COLOUR", "curve", "axis_label",
]
# The drawing class itself is deliberately not re-exported here: its name is
# identical to its module's (plotting.drawing.drawing), and re-exporting it
# as plotting.drawing would collide, under Sphinx autodoc, with the
# qualified name of the plotting.drawing *module* itself. Import it directly
# as `from plotting.drawing import drawing`.
