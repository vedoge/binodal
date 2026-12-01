"""
Optional Wolfram dependency guard.
``wolframclient`` is an optional extra: ``model`` works without it; only
``plotting`` needs it. This module lets the package import gracefully when
it is absent, and provides a single place for the install hint.

Importing ``wolframclient`` only requires the Python package — not a Wolfram
kernel. Kernel availability is handled by :mod:`plotting.kernel`.
"""

from __future__ import annotations

INSTALL_HINT = "install it with the project's optional extra: uv sync --extra wolfram"


try:

    import wolframclient

    HAVE_WOLFRAM = True

except ModuleNotFoundError:
    HAVE_WOLFRAM = False


def require_wolfram(what: str = "this") -> None:
    """Raise unless ``wolframclient`` is importable.

    :param what: Short description of the operation requiring the dependency,
        included in the error message.
    :raises ModuleNotFoundError: If ``wolframclient`` is not installed.
    """
    if not HAVE_WOLFRAM:
        raise ModuleNotFoundError(
            f"{what} needs wolframclient, which is not installed; "
            f"{INSTALL_HINT}.")
