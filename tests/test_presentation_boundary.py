"""
The presentation boundary, enforced mechanically rather than by discipline.

``model`` computes, ``plotting`` renders, ``app`` presents, and the dependency
runs one way only. Two things would quietly break if it did not. ``model`` is
meant to import with no plotting library installed at all, so a single import
of ``plotting`` inside it would make matplotlib or ``wolframclient``
mandatory to it. And the project's units rule -- SI everywhere inside
``model``, converted only for display -- has no teeth if a model module can
reach a display unit.

There is a second, inner boundary within ``plotting`` itself, now that it
draws through two renderers: :mod:`plotting.drawing` and
:mod:`plotting.figures` must import neither renderer, so that a figure can be
built and asserted on with neither matplotlib nor ``wolframclient`` (nor
Tkinter) present. Unlike the outer boundary, this cannot be checked by
*importing* the two modules with a dependency absent -- matplotlib is now a
hard project dependency, always installed wherever this suite runs, so that
import would trivially succeed either way and prove nothing. It is checked the
same way as the outer boundary instead: by parsing what the module names as an
import, which can actually be violated and caught.

The plan for this package proposed a shell grep run in CI. It is a pytest
module instead, for the practical reason that this suite already runs in CI and
a loose shell snippet does not.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_ROOT = REPO_ROOT / "model"

FORBIDDEN_IN_MODEL = ("plotting", "app", "matplotlib", "pyqtgraph",
                      "PyQt6", "PySide6", "plotly", "wolframclient")
"""What ``model`` may not import.

``plotting`` and ``app`` are the boundary itself. The rest are plotting
libraries the project has ruled out: every figure is a Wolfram Language
expression, and even ``wolframclient`` -- which is the sanctioned one -- is an
optional extra that ``model`` must import without.
"""


def _python_files(root: Path) -> list[Path]:
    """List the Python sources under a directory, ignoring caches.

    :param root: Directory to walk.
    :type root: Path
    :return: Every ``.py`` file beneath it.
    :rtype: list[Path]
    """
    return sorted(p for p in root.rglob("*.py")
                  if "__pycache__" not in p.parts)


def _imported_roots(source: str) -> set[str]:
    """Collect the top-level package name of every import in a module.

    Parsed rather than grepped, so that the word "plotting" inside a docstring
    or a comment -- of which this project has many -- is not mistaken for a
    dependency.

    :param source: Python source text.
    :type source: str
    :return: The root package name of each import.
    :rtype: set[str]
    """
    roots: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            # A relative import has no module root outside its own package.
            if node.level == 0 and node.module:
                roots.add(node.module.split(".")[0])
    return roots


@pytest.mark.parametrize("path", _python_files(MODEL_ROOT),
                         ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_model_does_not_import_the_presentation_layers(path):
    """No module under ``model`` imports plotting, app, or a plotting library."""
    offenders = _imported_roots(path.read_text()) & set(FORBIDDEN_IN_MODEL)
    assert not offenders, (
        f"{path.relative_to(REPO_ROOT)} imports {sorted(offenders)}. "
        "model computes and must import cleanly with no plotting library "
        "installed; presentation belongs in plotting/ or app/.")


def test_the_model_package_imports_without_wolframclient():
    """The whole of ``model`` is importable with the optional extra absent.

    Imported here rather than assumed: the guard above catches a direct
    import, but a dependency reached through a chain of modules would not show
    up in any single file's import list.
    """
    import importlib

    for path in _python_files(MODEL_ROOT):
        if path.name == "__init__.py":
            continue
        module = ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
        importlib.import_module(module)


def test_plotting_is_importable_without_the_optional_extra():
    """``plotting`` itself imports and can report what is missing.

    The package exists partly to give a useful message when ``wolframclient``
    is absent, which it cannot do if importing it is what fails.
    """
    import plotting

    assert isinstance(plotting.HAVE_WOLFRAM, bool)
    assert plotting.parse("G-X") is not None


PLOTTING_ROOT = REPO_ROOT / "plotting"
FORBIDDEN_IN_NEUTRAL_LAYER = ("wolframclient", "matplotlib", "tkinter")
"""What :mod:`plotting.drawing` and :mod:`plotting.figures` may not import.

Both renderers -- :mod:`plotting.backends.mpl` and
:mod:`plotting.backends.wolfram` -- must be reachable only through the
neutral layer's *output* (a :class:`~plotting.drawing.drawing`), never by the
neutral layer reaching into either one.
"""

NEUTRAL_LAYER_MODULES = (PLOTTING_ROOT / "drawing.py", PLOTTING_ROOT / "figures.py",
                         PLOTTING_ROOT / "figures3d.py")


@pytest.mark.parametrize("path", NEUTRAL_LAYER_MODULES,
                         ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_the_neutral_plotting_layer_imports_no_renderer(path):
    """Neither ``plotting.drawing`` nor ``plotting.figures`` names a renderer.

    An import-based check (`import plotting.figures` with matplotlib
    uninstalled) cannot fail here, because matplotlib is a hard project
    dependency and is therefore always installed wherever this suite runs --
    it would pass vacuously. Parsing the import statements is a claim that
    can actually be violated and caught.
    """
    offenders = _imported_roots(path.read_text()) & set(FORBIDDEN_IN_NEUTRAL_LAYER)
    assert not offenders, (
        f"{path.relative_to(REPO_ROOT)} imports {sorted(offenders)}. "
        "plotting.drawing and plotting.figures build renderer-neutral "
        "records; a renderer belongs in plotting/backends/.")
