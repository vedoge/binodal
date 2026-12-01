"""
What the control panel remembers between redraws.

Two kinds of state live here. :class:`example_state` is the model-facing
cache for the currently loaded worked example -- the system, its traced P-T
curves, the section swept for the current fixed P or T, and the current state
point -- kept so a checkbox toggle or a panel click never has to redo work the
last redraw already paid for. :class:`job_sequencer` is presentation-only
bookkeeping: it lets :mod:`app.worker` drop a render request that a later one
has already superseded, so a flurry of clicks does not queue up a backlog of
stale renders.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

from plotting.drawing import drawing, drawing3d
from plotting.spec import DEFAULTS, Axis

from model.curves.track import Track
from model.examples import ExampleKey
from model.solvers.section import section
from model.thermo.system import binary_system

type panel_key = str
"""One of "tp", "gx", "tx", "px" -- which image panel a job or result is for
-- or "fes", the free-energy-surface window
(:class:`~app.surfaces.surface_window`), registered only while that window is
open (see :meth:`~app.app.binodal_app._on_open_surfaces`)."""


@dataclass
class example_state:
    """Everything cached about the currently loaded worked example.

    :ivar number: The example number, a key of :data:`model.examples.EXAMPLES`,
        or None for a system assembled in the phase editor.
    :ivar system: The system built from that example's phases.
    :ivar description: The applet's message-panel text for this example.
    :ivar P: Current pressure, in Pa.
    :ivar T: Current temperature, in K.
    :ivar default_P: The pressure :meth:`reset` restores.
    :ivar default_T: The temperature :meth:`reset` restores.
    :ivar T_axis: The temperature axis every panel of this example draws and
        sweeps over: the example's own window if it names one, otherwise the
        applet's default.
    :ivar P_axis: The pressure axis, likewise.
    :ivar show_univariant: Whether the TP panel draws univariant curves.
    :ivar show_coincidence: Whether the TP panel draws coincidence curves.
    :ivar show_critical: Whether the TP panel draws critical curves.
    :ivar show_metastable: Whether the GX panel draws metastable tangents.
    :ivar show_tie_lines: Whether the TX and PX panels draw their
        two-phase chords as well as the field edges.
    :ivar tracks: Traced P-T curves, keyed by family name ("univariant",
        "coincidence", "critical"). Computed once per example, since none of
        the three depends on the current state point.
    :ivar tx_section: The T-X sweep at :attr:`tx_section_P`, or None if none
        has been computed yet.
    :ivar tx_section_P: The pressure :attr:`tx_section` was swept at, or None.
    :ivar px_section: The P-X sweep at :attr:`px_section_T`, or None if none
        has been computed yet.
    :ivar px_section_T: The temperature :attr:`px_section` was swept at, or
        None.
    :ivar fes_drawing: The free-energy surface built at :attr:`fes_key`, or
        None if none has been computed yet for this example. Cached so that
        closing and reopening the free-energy-surface window, or switching
        back to a representation already solved, costs no solve -- the same
        reasoning as :attr:`tx_section`.
    :ivar fes_key: What :attr:`fes_drawing` was built for: a
        ``(representation, fixed_value)`` pair, where ``representation`` is
        one of "G-X-T", "G-X-P" or "F-V-X" and ``fixed_value`` is the
        pressure or temperature it was fixed at (whichever that
        representation holds fixed), or None before anything has been
        solved. See :meth:`~app.app.binodal_app._surface_key`.
    """

    number: Optional[ExampleKey]
    system: binary_system
    description: str
    P: float
    T: float
    default_P: float
    default_T: float
    T_axis: Axis = DEFAULTS["T"]
    P_axis: Axis = DEFAULTS["P"]
    show_univariant: bool = True
    show_coincidence: bool = True
    show_critical: bool = True
    show_metastable: bool = True
    show_tie_lines: bool = False
    tracks: dict[str, list[Track]] = field(default_factory=dict)
    tx_section: Optional[section] = None
    tx_section_P: Optional[float] = None
    px_section: Optional[section] = None
    px_section_T: Optional[float] = None
    fes_drawing: Optional[drawing3d] = None
    fes_key: Optional[tuple[str, float]] = None

    def reset(self) -> None:
        """Restore the current state point to this example's default.

        :return: None.
        :rtype: None
        """
        self.P = self.default_P
        self.T = self.default_T


@dataclass(frozen=True)
class render_job:
    """One request to build and export a panel's figure.

    :ivar panel: Which image panel this job renders.
    :ivar seq: This job's sequence number for its panel, from
        :meth:`job_sequencer.next`.
    :ivar build: Called on the panel's render lane to produce the
        :class:`~plotting.drawing.drawing` to render. Takes no arguments so
        that every value it closes over -- the system, the cached tracks, the
        current state point -- is fixed at the moment the job is created, not
        at the moment it happens to run.
    """

    panel: panel_key
    seq: int
    build: Callable[[], Any]


@dataclass(frozen=True)
class render_result:
    """The outcome of one render job, posted back to the Tk thread.

    :ivar panel: Which image panel this result is for.
    :ivar seq: The job's sequence number, so a stale result can be recognised
        and discarded even if it was not dropped before running.
    :ivar drawing: The rendered drawing, or None if the job failed. A
        :class:`~plotting.drawing.drawing3d` for the "fes" panel, a flat
        :class:`~plotting.drawing.drawing` for every other one.
    :ivar error: The exception the job raised, or None if it succeeded.
    """

    panel: panel_key
    seq: int
    drawing: Optional[Union[drawing, drawing3d]] = None
    error: Optional[BaseException] = None


class job_sequencer:
    """Tracks the most recently issued job per panel.

    A click on the TP panel, followed immediately by another before the first
    has rendered, should not leave the first panel showing stale output once
    the second finally arrives -- and the render thread should not spend time
    finishing the first at all once the second has been issued. Both are the
    same rule: only the most recently issued job for a panel is worth
    running or displaying.
    """

    def __init__(self) -> None:
        """Start with no jobs issued for any panel."""
        self._latest: dict[panel_key, int] = {}

    def next(self, panel: panel_key) -> int:
        """Allocate the next sequence number for a panel.

        :param panel: Which panel a new job is being created for.
        :type panel: panel_key
        :return: The new job's sequence number, higher than any issued before
            for this panel.
        :rtype: int
        """
        seq = self._latest.get(panel, 0) + 1
        self._latest[panel] = seq
        return seq

    def is_stale(self, panel: panel_key, seq: int) -> bool:
        """Test whether a newer job has since been issued for a panel.

        :param panel: Which panel to check.
        :type panel: panel_key
        :param seq: The sequence number to test.
        :type seq: int
        :return: True if a job with a higher sequence number has been issued
            for this panel since.
        :rtype: bool
        """
        return seq < self._latest.get(panel, 0)
