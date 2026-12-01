"""
What to draw: axes, slices, units, and the four kinds of diagram request.

A diagram request is a *grammar* -- "F against T and V, at fixed X" -- but not
a single computation. The four families below differ in how they are produced,
not in how they are drawn, so they are parsed uniformly by :func:`parse` and
then dispatched on separately:

==========  =========================================  ==========================
Family      Produced by                                Covers
==========  =========================================  ==========================
potential   sampling a potential over its own grid     G-X, G-P-T, F-T-V, F-V-X
state       an EOS relation, explicit dependent        P-T-V, P-V, V-T
section     a solver sweep of one intensive variable   T-X, P-X
map         the marching curve tracer                  P-T
==========  =========================================  ==========================

Forcing one sampler to serve all four would mean a specification carrying
fields that lie: ``Axis.n`` is meaningless for a map, whose resolution is a
marching step rather than a sample count.

**Ranges are stored in SI throughout.** A :class:`Unit` affects tick labels and
nothing else, and the conversion happens only in :meth:`Unit.to_display`. That
is the project's units rule made mechanical rather than a matter of
discipline: there is no arithmetic path by which bar could reach a solver.

Every specification validates itself on construction, through
:func:`model.thermo.representation.validate`, so there is no way to reach a
rendered figure while skipping the check.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal, Optional

import numpy as np
from numpy.typing import NDArray

from model.thermo.representation import (NATURAL, representation,
                                         tangency_valid, validate)

type Var = Literal["X", "P", "T", "V", "S"]
type Potential = Literal["G", "F", "H", "U"]
type OnMultivalued = Literal["mask", "raise"]

MASK: OnMultivalued = "mask"
"""Leave a hole where the volume inversion is multivalued.

The policy for surfaces: Wolfram renders a missing entry as an actual gap, so
the figure documents the ill-posed region rather than papering over it.
"""

RAISE: OnMultivalued = "raise"
"""Refuse to draw where the volume inversion is multivalued.

The policy for curves, where a gap is indistinguishable from a rendering bug.
"""


@dataclass(frozen=True, slots=True)
class Unit:
    """A display unit for one axis.

    :ivar symbol: What to print on the axis label, e.g. "bar".
    :ivar per_si: How many SI units one of these is, so that
        ``display = si / per_si``.
    """

    symbol: str
    per_si: float = 1.0

    def to_display(self, si: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
        """Convert an SI quantity into this unit, for labelling only.

        :param si: Quantity in SI units.
        :type si: float or NDArray[np.float64]
        :return: The same quantity in this unit.
        :rtype: float or NDArray[np.float64]
        """
        return si / self.per_si

    def to_si(self, display: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
        """Convert a quantity in this unit back to SI.

        The inverse of :meth:`to_display`, for reading user input -- a control
        panel field showing bar has to store pascals.

        :param display: Quantity in this unit.
        :type display: float or NDArray[np.float64]
        :return: The same quantity in SI units.
        :rtype: float or NDArray[np.float64]
        """
        return display * self.per_si


PA = Unit("Pa")
BAR = Unit("bar", 1.0e5)
KELVIN = Unit("K")
J_PER_MOL = Unit("J/mol")
J_PER_MOL_K = Unit("J/(mol K)")
M3_PER_MOL = Unit("m^3/mol")
MOLE_FRACTION = Unit("")

_DEFAULT_UNIT: dict[str, Unit] = {
    "X": MOLE_FRACTION, "P": PA, "T": KELVIN, "V": M3_PER_MOL,
    "S": J_PER_MOL_K, "G": J_PER_MOL, "F": J_PER_MOL,
    "H": J_PER_MOL, "U": J_PER_MOL,
}
"""The SI unit each variable is stored in, used when an axis names none."""


def default_unit(var: str) -> Unit:
    """Return the unit a variable is stored in.

    :param var: Variable or potential symbol.
    :type var: str
    :return: That symbol's SI unit.
    :rtype: Unit
    :raises KeyError: If the symbol is unknown.
    """
    return _DEFAULT_UNIT[var]


@dataclass(frozen=True, slots=True)
class Axis:
    """One axis of a figure: a variable, its SI range, and how to sample it.

    :ivar var: Variable or potential this axis carries.
    :ivar lo: Lower bound, in SI.
    :ivar hi: Upper bound, in SI.
    :ivar n: Number of samples across the range.
    :ivar scale: Linear or logarithmic sampling and tick placement.
    :ivar unit: Display unit; affects labels only, never the stored range.
    :ivar label: Axis label, or None to build one from the variable and unit.
    :ivar autoscale: Whether the renderer should fit the range to the data
        rather than honouring ``lo`` and ``hi``.
    """

    var: str
    lo: float
    hi: float
    n: int = 200
    scale: Literal["linear", "log"] = "linear"
    unit: Optional[Unit] = None
    label: Optional[str] = None
    autoscale: bool = False

    def __post_init__(self) -> None:
        """Reject a range or sample count that cannot be drawn.

        :return: None.
        :rtype: None
        :raises ValueError: If the range is not ascending, if fewer than two
            samples are asked for, or if a logarithmic axis reaches zero.
        """
        if not self.lo < self.hi:
            raise ValueError(
                f"Axis {self.var} needs an ascending range; got "
                f"[{self.lo}, {self.hi}].")
        if self.n < 2:
            raise ValueError(
                f"Axis {self.var} needs at least two samples; got {self.n}.")
        if self.scale == "log" and self.lo <= 0.0:
            raise ValueError(
                f"Axis {self.var} is logarithmic, so its range must be "
                f"strictly positive; got [{self.lo}, {self.hi}].")

    @property
    def display_unit(self) -> Unit:
        """The unit to label this axis in.

        :return: The explicit unit if one was given, else the variable's SI unit.
        :rtype: Unit
        """
        return self.unit if self.unit is not None else default_unit(self.var)

    def samples(self) -> NDArray[np.float64]:
        """Sample the axis across its range, in SI.

        :return: ``n`` points from ``lo`` to ``hi``, spaced by :attr:`scale`.
        :rtype: NDArray[np.float64]
        """
        if self.scale == "log":
            return np.geomspace(self.lo, self.hi, self.n)
        return np.linspace(self.lo, self.hi, self.n)

    def display_range(self) -> tuple[float, float]:
        """The axis range in its display unit, for the frame.

        :return: ``(lo, hi)`` converted out of SI.
        :rtype: tuple[float, float]
        """
        unit = self.display_unit
        return (float(unit.to_display(self.lo)), float(unit.to_display(self.hi)))


@dataclass(frozen=True, slots=True)
class Slice:
    """A variable held fixed across a figure.

    :ivar var: Variable held fixed.
    :ivar value: Its value, in SI.
    :ivar unit: Display unit for captions; affects labels only.
    """

    var: str
    value: float
    unit: Optional[Unit] = None

    @property
    def display_unit(self) -> Unit:
        """The unit to caption this slice in.

        :return: The explicit unit if one was given, else the variable's SI unit.
        :rtype: Unit
        """
        return self.unit if self.unit is not None else default_unit(self.var)

    def caption(self) -> str:
        """Render the slice as text for a figure caption.

        :return: Something like "P = 1.0 bar".
        :rtype: str
        """
        unit = self.display_unit
        shown = float(unit.to_display(self.value))
        suffix = f" {unit.symbol}" if unit.symbol else ""
        return f"{self.var} = {shown:g}{suffix}"


def pad_range(lo: float, hi: float, frac: float = 0.125) -> tuple[float, float]:
    """Widen a data range to leave margin around it.

    The Java applet's ``fitGraph`` rule: an eighth of the span at each end, so
    an autoscaled curve does not touch the frame. A degenerate range -- every
    sample identical, as on a flat curve -- is widened about its own value
    instead, since padding a zero span by a fraction of itself would leave it
    zero and give an unplottable frame.

    :param lo: Smallest value in the data.
    :type lo: float
    :param hi: Largest value in the data.
    :type hi: float
    :param frac: Fraction of the span to add at each end.
    :type frac: float
    :return: The padded ``(lo, hi)``.
    :rtype: tuple[float, float]
    """
    span = hi - lo
    if span <= 0.0:
        margin = abs(lo) * frac if lo != 0.0 else 1.0
        return lo - margin, hi + margin
    return lo - frac * span, hi + frac * span


@dataclass(frozen=True, slots=True)
class PotentialSpec:
    """A potential sampled over its own natural variables.

    :ivar potential: Which potential to sample.
    :ivar axes: One axis for a curve, two for a surface.
    :ivar value: The axis the potential's own value is drawn on.
    :ivar fixed: Variables held fixed, which with ``axes`` must make up the
        potential's natural set.
    :ivar on_multivalued: What to do where the volume inversion is ill posed.
    :ivar allow_derived: Accept a representation that is not a fundamental
        relation, which then renders with :attr:`tangency` false.
    """

    potential: str
    axes: tuple[Axis, ...]
    value: Axis
    fixed: tuple[Slice, ...] = ()
    on_multivalued: OnMultivalued = MASK
    allow_derived: bool = False
    kind: representation = field(init=False)

    def __post_init__(self) -> None:
        """Validate the representation before the figure can exist.

        :return: None.
        :rtype: None
        :raises ValueError: If the combination is invalid, or derived without
            :attr:`allow_derived`.
        """
        kind = validate(self.potential,
                        tuple(axis.var for axis in self.axes),
                        tuple(slice_.var for slice_ in self.fixed),
                        allow_derived=self.allow_derived)
        object.__setattr__(self, "kind", kind)

    @property
    def tangency(self) -> bool:
        """Whether a common-tangent construction is meaningful on this figure.

        :return: True if the axes are lever-rule variables and the fixed ones
            intensive; see
            :func:`model.thermo.representation.tangency_valid`.
        :rtype: bool
        """
        return tangency_valid(self.potential,
                              tuple(axis.var for axis in self.axes),
                              tuple(slice_.var for slice_ in self.fixed))

    @property
    def caption(self) -> str:
        """A caption naming the slices, and the representation if derived.

        :return: Caption text, possibly empty.
        :rtype: str
        """
        parts = [slice_.caption() for slice_ in self.fixed]
        if self.kind is representation.DERIVED:
            parts.append("derived representation")
        return ", ".join(parts)


@dataclass(frozen=True, slots=True)
class StateSpec:
    """An equation-of-state relation with an explicit dependent variable.

    Which variable is dependent is load-bearing rather than cosmetic. For a
    P-V figure, solving ``V(P, T)`` instead of ``P(T, V)`` silently destroys
    the van der Waals loop the figure exists to show, because ``V`` of ``P`` is
    multivalued there and only one root comes back.

    :ivar dependent: The variable computed from the others.
    :ivar axes: The independent axes.
    :ivar value: The axis the dependent variable is drawn on.
    :ivar fixed: Variables held fixed.
    """

    dependent: str
    axes: tuple[Axis, ...]
    value: Axis
    fixed: tuple[Slice, ...] = ()

    def __post_init__(self) -> None:
        """Reject a dependent variable the equation of state cannot solve for.

        :return: None.
        :rtype: None
        :raises ValueError: If temperature is the dependent variable, or the
            arity is not one or two axes.
        """
        if self.dependent == "T":
            raise ValueError(
                "Temperature cannot be the dependent variable of a state "
                "diagram: the equations of state are written as P(T, V) and "
                "solved for V, and neither form gives T explicitly.")
        if len(self.axes) not in (1, 2):
            raise ValueError(
                f"A state diagram needs one or two axes; got {len(self.axes)}.")


@dataclass(frozen=True, slots=True)
class SectionSpec:
    """A solver sweep of one intensive variable against composition.

    :ivar sweep: The intensive axis swept, temperature or pressure.
    :ivar composition: The composition axis.
    :ivar fixed: The other intensive variable, held fixed.
    """

    sweep: Axis
    composition: Axis
    fixed: Slice

    def __post_init__(self) -> None:
        """Reject a section that is not an intensive sweep against composition.

        :return: None.
        :rtype: None
        :raises ValueError: If the swept or fixed variable is not P or T, if
            they are the same variable, or if the composition axis is not X.
        """
        if self.sweep.var not in ("T", "P"):
            raise ValueError(
                f"A section sweeps temperature or pressure; got {self.sweep.var}.")
        if self.fixed.var not in ("T", "P"):
            raise ValueError(
                f"A section fixes temperature or pressure; got {self.fixed.var}.")
        if self.sweep.var == self.fixed.var:
            raise ValueError(
                f"A section cannot sweep and fix the same variable "
                f"({self.sweep.var}).")
        if self.composition.var != "X":
            raise ValueError(
                f"A section's other axis is composition; got "
                f"{self.composition.var}.")


@dataclass(frozen=True, slots=True)
class MapSpec:
    """A curve-tracer map over the pressure-temperature plane.

    Carries a marching ``resolution`` rather than a sample count: the tracer
    walks curves rather than filling a grid, so ``Axis.n`` would be a field
    that lies.

    :ivar x: The horizontal axis.
    :ivar y: The vertical axis.
    :ivar resolution: Marching step ``(dx, dy)`` in the axes' SI units.
    :ivar families: Which curve families to trace.
    """

    x: Axis
    y: Axis
    resolution: tuple[float, float]
    families: frozenset[str] = frozenset({"univariant", "coincidence", "critical"})

    def __post_init__(self) -> None:
        """Reject a non-positive marching step.

        :return: None.
        :rtype: None
        :raises ValueError: If either resolution component is not positive.
        """
        if not all(step > 0.0 for step in self.resolution):
            raise ValueError(
                f"A marching step must be positive; got {self.resolution}.")


type DiagramSpec = PotentialSpec | StateSpec | SectionSpec | MapSpec

# The applet's four panels are drawn at fixed limits, the same for every
# example: `Example` carries only a number, a description and its phases, and
# the Java's own example selection never sets ranges per example either.
DEFAULTS: dict[str, Axis] = {
    "P": Axis("P", 1.0e5, 2.0e9, unit=BAR, scale="log"),
    "T": Axis("T", 298.15, 4000.0, unit=KELVIN),
    "X": Axis("X", 0.0, 1.0, unit=MOLE_FRACTION),
    "G": Axis("G", -1.0e6, 1.0e6, unit=J_PER_MOL, autoscale=True),
}
"""The applet's canonical panel ranges, in SI: P 1-20000 bar, T 298.15-4000 K,
X 0-1. Gibbs energy is the only autoscaling panel, matching ``fitGraph``."""


def example_window(T_range: Optional[tuple[float, float]] = None,
                   P_range: Optional[tuple[float, float]] = None,
                   state: Optional[tuple[float, float]] = None,
                   ) -> tuple[Axis, Axis, float, float]:
    """Resolve an example's viewing window and opening state point.

    The single place an example's own ranges override :data:`DEFAULTS`, shared
    by the applet and :mod:`plotting.cli` so both draw an example over the
    same window at the same state.

    :param T_range: The (T_min, T_max) window in K, or None for the default.
    :type T_range: Optional[tuple[float, float]]
    :param P_range: The (P_min, P_max) window in Pa, or None for the default.
    :type P_range: Optional[tuple[float, float]]
    :param state: The (P, T) state point in Pa and K, or None for the middle
        of the window. Ignored if it lies outside the window.
    :type state: Optional[tuple[float, float]]
    :return: The T axis, the P axis, and the state point's P and T.
    :rtype: tuple[Axis, Axis, float, float]
    """
    T_axis, P_axis = DEFAULTS["T"], DEFAULTS["P"]
    if T_range is not None:
        T_axis = replace(T_axis, lo=T_range[0], hi=T_range[1])
    if P_range is not None:
        P_axis = replace(P_axis, lo=P_range[0], hi=P_range[1])
    P, T = 0.5 * (P_axis.lo + P_axis.hi), 0.5 * (T_axis.lo + T_axis.hi)
    if state is not None:
        P_s, T_s = state
        if P_axis.lo <= P_s <= P_axis.hi and T_axis.lo <= T_s <= T_axis.hi:
            P, T = P_s, T_s
    return T_axis, P_axis, P, T

_POTENTIALS = frozenset({"G", "F", "H", "U"})
_SECTIONS = {("T", "X"): "P", ("P", "X"): "T"}


def parse(text: str) -> DiagramSpec:
    """Build a diagram specification from a short name like "F-T-V".

    The leading symbol decides the family: a potential symbol gives a
    :class:`PotentialSpec` whose remaining symbols are its axes; ``P-T`` alone
    is the :class:`MapSpec`; ``T-X`` and ``P-X`` are :class:`SectionSpec`; and
    anything else built from state variables is a :class:`StateSpec` whose
    first symbol is the dependent variable.

    Ranges come from :data:`DEFAULTS`, and any natural variable not named
    becomes a slice at the midpoint of its default range, so a bare name is
    enough to produce a drawable figure.

    :param text: Diagram name, symbols separated by hyphens.
    :type text: str
    :return: The specification the name describes.
    :rtype: DiagramSpec
    :raises ValueError: If the name is empty, names an unknown symbol, or
        describes no recognised family.
    """
    symbols = tuple(part.strip().upper() for part in text.split("-") if part.strip())
    if not symbols:
        raise ValueError(f"Empty diagram name: {text!r}.")

    head, rest = symbols[0], symbols[1:]

    if head in _POTENTIALS:
        if not rest:
            raise ValueError(
                f"{text!r} names a potential with no axes to draw it against.")
        axes = tuple(_axis_for(var) for var in rest)
        fixed = tuple(_slice_for(var)
                      for var in sorted(_natural_remainder(head, rest)))
        return PotentialSpec(potential=head, axes=axes,
                             value=_axis_for(head), fixed=fixed)

    if symbols == ("P", "T"):
        x, y = _axis_for("T"), _axis_for("P")
        return MapSpec(x=x, y=y,
                       resolution=((x.hi - x.lo) / 400.0, (y.hi - y.lo) / 400.0))

    if symbols in _SECTIONS:
        swept, _ = symbols
        return SectionSpec(sweep=_axis_for(swept),
                           composition=_axis_for("X"),
                           fixed=_slice_for(_SECTIONS[symbols]))

    if len(rest) in (1, 2) and all(s in DEFAULTS or s == "V" for s in symbols):
        return StateSpec(dependent=head,
                         axes=tuple(_axis_for(var) for var in rest),
                         value=_axis_for(head))

    raise ValueError(
        f"{text!r} does not name a diagram: expected a potential (G, F, H, U) "
        "followed by its axes, 'P-T', 'T-X', 'P-X', or a state relation such "
        "as 'P-T-V'.")


def _axis_for(var: str) -> Axis:
    """Return the default axis for a variable.

    :param var: Variable or potential symbol.
    :type var: str
    :return: The axis from :data:`DEFAULTS`, or a generic one for variables
        the applet's panels do not fix a range for.
    :rtype: Axis
    :raises ValueError: If the symbol has no default range.
    """
    if var in DEFAULTS:
        return DEFAULTS[var]
    if var == "V":
        return Axis("V", 1.0e-6, 1.0e-3, unit=M3_PER_MOL, scale="log")
    if var == "S":
        return Axis("S", 0.0, 500.0, unit=J_PER_MOL_K)
    if var in _POTENTIALS:
        return Axis(var, -1.0e6, 1.0e6, unit=J_PER_MOL, autoscale=True)
    raise ValueError(f"No default range for {var!r}.")


def _slice_for(var: str) -> Slice:
    """Return a slice at the midpoint of a variable's default range.

    :param var: Variable symbol.
    :type var: str
    :return: The slice.
    :rtype: Slice
    """
    axis = _axis_for(var)
    unit = BAR if var == "P" else axis.display_unit
    return Slice(var, 0.5 * (axis.lo + axis.hi), unit=unit)


def _natural_remainder(potential: str, axes: tuple[str, ...]) -> set[str]:
    """Return the natural variables of a potential that the axes do not use.

    :param potential: Potential symbol.
    :type potential: str
    :param axes: Variables already carried by axes.
    :type axes: tuple[str, ...]
    :return: The natural variables left to hold fixed.
    :rtype: set[str]
    """
    return set(NATURAL[potential]) - set(axes)
