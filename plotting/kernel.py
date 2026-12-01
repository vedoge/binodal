"""
Kernel discovery and the one persistent Wolfram session the project evaluates in.

Starting a Wolfram kernel costs a second or two, which is negligible once and
ruinous per panel: the applet's 2x2 grid alone would pay it four times, and an
interactive control panel would pay it per redraw. So there is exactly one
session per process, started lazily on first use and reused thereafter.

This module never constructs graphics. It takes an expression someone else
built and evaluates or exports it, which is what keeps every plot function
testable without a kernel: they return unevaluated expressions, and only this
module cares whether Wolfram is installed at all.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from plotting._optional import require_wolfram

_CANDIDATE_KERNEL_PATHS = (
    "/Applications/Wolfram.app/Contents/MacOS/WolframKernel",
    "/Applications/Mathematica.app/Contents/MacOS/WolframKernel",
    "/Applications/Wolfram Engine.app/Contents/MacOS/WolframKernel",
    "/usr/local/bin/WolframKernel",
    "/opt/homebrew/bin/WolframKernel",
)
"""Where a local kernel usually lives, tried in order after the environment."""

_KERNEL_PATH_VAR = "WOLFRAM_KERNEL_PATH"
"""Environment variable that overrides kernel discovery entirely."""

_session: Optional["Kernel"] = None
"""The process-wide session, created on first :func:`kernel` call."""


def find_kernel_path() -> str:
    """Locate a local Wolfram kernel executable.

    The environment variable wins outright, so an unusual installation or a
    second version can be selected without touching code. Otherwise the
    standard install locations are tried in order.

    :return: Path to a ``WolframKernel`` executable.
    :rtype: str
    :raises FileNotFoundError: If no kernel is found and the environment
        variable is unset.
    """
    override = os.environ.get(_KERNEL_PATH_VAR)
    if override:
        return override
    for candidate in _CANDIDATE_KERNEL_PATHS:
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError(
        "No local Wolfram kernel found. Install Wolfram Engine or Mathematica, "
        f"or set {_KERNEL_PATH_VAR} to your WolframKernel executable.")


class Kernel:
    """A lazily-started Wolfram Language session.

    The session is not opened by construction, so an instance can be made,
    passed around and never used without paying for a kernel. It starts on the
    first :attr:`session` access and stays up until :meth:`close`.

    :ivar path: Path to the kernel executable, or None to discover one.
    """

    path: Optional[str]
    _session: Any

    def __init__(self, path: Optional[str] = None):
        """Prepare a session without starting it.

        :param path: Kernel executable to use, or None to call
            :func:`find_kernel_path` when the session is first needed.
        :type path: Optional[str]
        """
        self.path = path
        self._session = None

    @property
    def session(self) -> Any:
        """The running session, started on first access.

        :return: A live ``WolframLanguageSession``.
        :rtype: Any
        :raises ModuleNotFoundError: If ``wolframclient`` is not installed.
        :raises FileNotFoundError: If no kernel executable can be found.
        """
        if self._session is None:
            require_wolfram("Evaluating a Wolfram expression")
            from wolframclient.evaluation import WolframLanguageSession

            self._session = WolframLanguageSession(
                self.path or find_kernel_path())
            self._session.start()
        return self._session

    def evaluate(self, expr: Any) -> Any:
        """Evaluate an expression in the session.

        :param expr: Wolfram Language expression to evaluate.
        :type expr: Any
        :return: Whatever the kernel returns.
        :rtype: Any
        """
        return self.session.evaluate(expr)

    def export(self, expr: Any, path: str | Path, dpi: int = 200,
               background: str = "White") -> Path:
        """Render an expression to an image file.

        ``Background`` is passed explicitly rather than left to the default,
        because a Wolfram ``Export`` of a graphic with no background produces
        a transparent PNG, which reads as black wherever it is later placed on
        a dark surface. This has bitten the project before; it is not a
        default worth trusting.

        :param expr: Graphics expression to render.
        :type expr: Any
        :param path: File to write. The extension chooses the format.
        :type path: str or Path
        :param dpi: Image resolution.
        :type dpi: int
        :param background: Wolfram colour name for the page behind the figure.
        :type background: str
        :return: The path written.
        :rtype: Path
        :raises ModuleNotFoundError: If ``wolframclient`` is not installed.
        """
        require_wolfram("Exporting a figure")
        from wolframclient.language import wl

        target = Path(path)
        self.evaluate(wl.Export(str(target),
                                wl.Show(expr, wl.Rule(wl.Background,
                                                      wl.Symbol(background))),
                                wl.Rule(wl.ImageResolution, dpi)))
        return target

    def close(self) -> None:
        """Terminate the session if it was ever started."""
        if self._session is not None:
            self._session.terminate()
            self._session = None

    def __enter__(self) -> "Kernel":
        """Enter a context that closes the session on exit.

        :return: This kernel.
        :rtype: Kernel
        """
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the session on leaving the context.

        :param exc_info: Exception information, unused.
        :type exc_info: object
        :return: None.
        :rtype: None
        """
        self.close()


def kernel(path: Optional[str] = None) -> Kernel:
    """Return the process-wide kernel, creating it on first call.

    :param path: Kernel executable, honoured only when the singleton is first
        created; later calls return the existing session whatever they pass.
    :type path: Optional[str]
    :return: The shared kernel.
    :rtype: Kernel
    """
    global _session
    if _session is None:
        _session = Kernel(path)
    return _session


def shutdown() -> None:
    """Terminate the process-wide session, if one was ever started.

    Whoever starts the shared session must call this before the process exits.
    ``wolframclient`` runs its kernel controller and logger as non-daemon
    threads, and the interpreter joins every non-daemon thread *before* it runs
    ``atexit`` handlers, so a session left open does not close itself at exit:
    the process hangs waiting on those threads, and if it is then killed, the
    kernel is orphaned and keeps running. Safe to call when no session exists,
    and more than once; a later :func:`kernel` call starts a fresh session.

    :return: None.
    :rtype: None
    """
    if _session is not None:
        _session.close()
