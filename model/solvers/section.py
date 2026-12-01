"""
Isobaric and isothermal sections: the T-x and P-x phase diagrams.

A section holds one intensive variable fixed, sweeps the other, and records
what is stable across composition at each step. The stable sequence at a single
state point is :mod:`model.solvers.stable_sequence`'s job; this module's is to
run that sweep and then stitch the per-step results into the continuous field
edges a phase diagram actually draws, and to read off the two-phase tie lines
and three-phase reaction lines that cross them.

Three things here are easy to get wrong, and each is guarded deliberately.

**Tangents must be built per step.** ``find_stability(sys, None, P, T)`` does
not build them: handed no tangents it records the phase lowest at X = 0 and
returns a single-segment sequence, which reads as "one phase is stable
everywhere" rather than as "nobody looked". Every step calls
:func:`~model.solvers.solver.build_tangents` itself.

**Tangents must never be shared between steps.** ``find_stability`` rewrites
``stable`` on every tangent it is given, so a tangent object reused at a second
state point silently acquires the stability of whichever step ran last. Each
step therefore gets its own freshly-built tangents, and steps keep whole
:class:`~model.solvers.stable_sequence.stable_sequence` objects rather than
pre-extracted boundaries -- which also lets a caller choose between field
edges, tie lines and shading without re-solving.

**Boundaries are matched by identity, not by proximity.** Two adjacent steps
belong to the same field edge when the assemblages on either side of them are
the same, not when their compositions happen to be close. Proximity matching
fails precisely where it matters most: at a critical point two boundaries
converge and cross into each other, and a nearest-neighbour rule swaps them
there, stitching the left edge of one field to the right edge of another.

**Parallel sweeps keep the system's own phases.** Given an ``executor``, the
sweep's grid steps and its refinement bisections run in a process pool, and
each comes back pickled. A step names its phases by object (a tangent's
``ph1``/``ph2``, a segment's ``stable``), and :func:`_phase_index` matches them
to the system by identity, so a step bound to a worker's *copies* of the phases
would match nothing. Every step therefore crosses the process boundary with its
phases replaced by their indices into the system and resolved back to the
receiving side's own objects (:func:`_dumps`, :func:`_loads`). Each step is
solved independently of every other, so a parallel sweep returns exactly the
section a serial one does.
"""

from __future__ import annotations

# Aliased: ``sys`` is the name this package gives a binary_system argument.
import io
import os
import pickle
import sys as _sys
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np

from config import SECTION_REFINE_TOL as REFINE_TOL
from config import SECTION_MAX_BISECTIONS as _MAX_BISECTIONS
from config import SECTION_MAX_REFINEMENTS_PER_STEP as _MAX_REFINEMENTS_PER_STEP
from model.thermo.system import binary_system

from .common_tangent import common_tangent
from .solver import build_tangents
from .stable_sequence import find_stability, stable_sequence

type num = np.number[Any]
type swept_variable = Literal["T", "P"]

# REFINE_TOL (field-edge refinement tolerance) and _MAX_BISECTIONS (bisection
# ceiling) are defined in :mod:`config`.


@dataclass(frozen=True, slots=True)
class section_step:
    """What is stable across composition at one point of a sweep.

    :ivar P: Pressure in Pa.
    :ivar T: Temperature in K.
    :ivar sequence: The stable sequence at this state point.
    """

    P: num
    T: num
    sequence: stable_sequence


@dataclass(frozen=True, slots=True)
class boundary:
    """One field edge: composition against the swept variable.

    A polyline in the plane the section is drawn in, tagged with what lies on
    either side of it so that a caller can label the fields it separates.

    Deliberately not a :class:`~model.curves.track.Track`. A ``Track`` is a
    polyline in (P, T) and names its coordinates ``P`` and ``T``; the points
    here are (composition, swept variable), so those names would be wrong for
    one coordinate and misleading for the other. The project already refuses to
    let a shared type carry a field that lies.

    :ivar X: Compositions along the edge, in [0, 1].
    :ivar value: The swept variable at each point, in SI -- K for an isobaric
        section, Pa for an isothermal one.
    :ivar left: Indices, into the system, of the phases stable on the low
        composition side of the edge.
    :ivar right: Indices of the phases stable on the high composition side.
    """

    X: tuple[float, ...]
    value: tuple[float, ...]
    left: tuple[int, ...]
    right: tuple[int, ...]

    def __len__(self) -> int:
        """Return the number of points along the edge.

        :return: Point count.
        :rtype: int
        """
        return len(self.X)

    def __repr__(self) -> str:
        """Return a representation naming the fields the edge separates.

        :return: Human-readable description.
        :rtype: str
        """
        return (f"boundary(n={len(self)}, left={self.left}, "
                f"right={self.right})")


@dataclass(frozen=True, slots=True)
class tie_line:
    """One two-phase coexistence at one step of a sweep.

    The chord a lever-rule reading is taken along: both feet sit at the same
    value of the swept variable, because the two coexisting phases share the
    section's pressure and temperature alike. Its feet are the *same* numbers
    :meth:`section.boundaries` stitches into field edges -- a stable tangent's
    ``x1`` and ``x2`` -- read across the two-phase field instead of along its
    edges, so a tie line can never disagree with the boundaries it spans.

    Unlike a :class:`boundary`, this is a single-step object and needs no
    stitching: both endpoints come from one tangent at one state point, so
    none of the cross-step matching :meth:`section.boundaries` guards against
    applies to it.

    :ivar X1: Composition of the low-composition foot, in [0, 1].
    :ivar X2: Composition of the high-composition foot, in [0, 1].
    :ivar value: The swept variable at this step, in SI -- K for an isobaric
        section, Pa for an isothermal one.
    :ivar phases: Indices, into the system, of the two coexisting phases. A
        miscibility gap repeats one index, which is correct: the phase
        coexists with itself.
    """

    X1: float
    X2: float
    value: float
    phases: tuple[int, ...]

    def __repr__(self) -> str:
        """Return a representation naming the coexistence and its feet.

        :return: Human-readable description.
        :rtype: str
        """
        return (f"tie_line(phases={self.phases}, X=({self.X1:.4g}, "
                f"{self.X2:.4g}), value={self.value:.6g})")


@dataclass(frozen=True, slots=True)
class three_phase_line:
    """One three-phase reaction a sweep passed through.

    In a binary at fixed pressure, three coexisting phases leave no degree of
    freedom: they share one temperature, so a T-x section crosses their
    univariant curve at a single value and the coexistence is a horizontal line
    -- the eutectic, peritectic or monotectic isotherm, or the isotherm on
    which a compound breaks down. The same holds for a P-x section at fixed
    temperature, with pressure in place of temperature. Every field edge of the
    reaction ends on this line, so a section drawn without it leaves those
    edges dangling and the fields above and below it unseparated.

    A reaction is recognised from two adjacent steps whose stable sequences
    differ by exactly ``α + β, β, β + γ`` on one side against ``α + γ`` on the
    other: the middle phase ``β`` is squeezed out of the hull, which happens
    only where one line touches all three Gibbs curves. Like a
    :class:`tie_line`, it is read from the steps already solved, not solved
    afresh: its feet are the stable tangents' feet on the side where ``β`` is
    still stable, and its value is that side's swept value. It is therefore
    located to the spacing of the two steps either side of it, which
    refinement (see :func:`_refine`) brings within :data:`REFINE_TOL`.

    :ivar X: Compositions of ``α``, ``β`` and ``γ``, ascending, in [0, 1].
        ``β``'s is the midpoint of its stable stretch, which shrinks to a
        point as the reaction is approached.
    :ivar value: The swept variable at the reaction, in SI -- K for an
        isobaric section, Pa for an isothermal one.
    :ivar phases: Indices, into the system, of ``α``, ``β`` and ``γ``. An
        index may repeat: a monotectic is one liquid on both sides of its gap
        coexisting with a solid.
    """

    X: tuple[float, float, float]
    value: float
    phases: tuple[int, int, int]

    def __repr__(self) -> str:
        """Return a representation naming the reaction and its feet.

        :return: Human-readable description.
        :rtype: str
        """
        return (f"three_phase_line(phases={self.phases}, X=("
                f"{self.X[0]:.4g}, {self.X[1]:.4g}, {self.X[2]:.4g}), "
                f"value={self.value:.6g})")


@dataclass(frozen=True, slots=True)
class section:
    """A completed sweep of one intensive variable against composition.

    :ivar system: The system swept.
    :ivar swept: Which variable was swept, "T" or "P".
    :ivar fixed: The value the other intensive variable was held at, in SI.
    :ivar steps: The sweep's steps, in ascending order of the swept variable.
    :ivar skipped: Swept values at which the tangent construction failed and
        which therefore carry no step. Recorded rather than silently dropped,
        so a gap in a diagram can be told from a gap in the sweep.
    """

    system: binary_system
    swept: swept_variable
    fixed: num
    steps: tuple[section_step, ...]
    skipped: tuple[float, ...] = ()

    def values(self) -> np.ndarray:
        """Return the swept axis actually solved, in SI.

        :return: The swept variable at each step, ascending.
        :rtype: np.ndarray
        """
        return np.array([self._value_of(step) for step in self.steps],
                        dtype=float)

    def boundaries(self, *, max_gap: int = 1) -> list[boundary]:
        """Stitch the per-step sequences into continuous field edges.

        Each step contributes one point per composition at which its stable
        assemblage changes. Points from adjacent steps join the same edge when
        the assemblages on both sides match -- see the module docstring for why
        matching is on identity rather than on composition.

        An edge that vanishes for a step or two and returns is carried across
        the gap rather than cut in half. The tangent solve is knife-edged at
        isolated state points -- converging a thousandth of a kelvin either
        side of a temperature and not at it -- and a field edge that blinked
        out over so short an interval and came back at the same composition is
        a failed solve, not a change in topology. Only the points actually
        solved are recorded, so the gap leaves no invented data behind; what
        is inferred is that the edge either side of it is one edge.

        :param max_gap: How many consecutive steps an edge may be missing from
            before it is treated as genuinely ended. Zero cuts the edge at
            every dropout.
        :type max_gap: int
        :return: The field edges, each a polyline ordered by the swept
            variable.
        :rtype: list[boundary]
        """
        finished: list[boundary] = []
        open_edges: dict[Any, tuple[list[float], list[float]]] = {}
        missing: dict[Any, int] = {}

        for step in self.steps:
            value = self._value_of(step)
            found = _transitions(self.system, step.sequence)

            for key in list(open_edges):
                if key in found:
                    missing[key] = 0
                    continue
                missing[key] = missing.get(key, 0) + 1
                if missing[key] > max_gap:
                    finished.append(_close(key, open_edges.pop(key)))
                    del missing[key]

            for key, X in found.items():
                points = open_edges.setdefault(key, ([], []))
                points[0].append(X)
                points[1].append(value)

        finished.extend(_close(key, points)
                        for key, points in open_edges.items())
        return finished

    def tie_lines(self) -> list[tie_line]:
        """Read off every stable two-phase chord the sweep passed through.

        Costs no solve. :func:`~model.solvers.stable_sequence.find_stability`
        opens each coexistence segment at its tangent's ``x1`` and closes it
        at ``x2``, so the feet are already in each step's sequence; this only
        re-reads them across the field rather than along its edges, which is
        why the steps hold whole sequences (see the module docstring).

        Every tie line returned is a *stable* coexistence:
        :meth:`~model.solvers.stable_sequence.stable_sequence.tangents`
        reports the tangents the hull walk selected, not every tangent the
        solve converged on.

        No subsampling happens here. Where the tie lines are is
        thermodynamics; how many of them a figure can legibly carry is
        presentation, and belongs on the other side of that boundary.

        :return: The tie lines, ordered by the swept variable and then by
            composition within each step.
        :rtype: list[tie_line]
        """
        found: list[tie_line] = []
        for step in self.steps:
            value = self._value_of(step)
            for tangent in step.sequence.tangents():
                found.append(tie_line(
                    X1=float(tangent.x1), X2=float(tangent.x2), value=value,
                    phases=_assemblage(self.system, tangent)))
        return found

    def three_phase_lines(self) -> list[three_phase_line]:
        """Read off every three-phase reaction the sweep passed through.

        Costs no solve: each adjacent pair of steps is compared, in both
        directions, for the substitution :class:`three_phase_line` describes.
        A pair that differs by anything more -- two reactions between two
        steps of an unrefined sweep, or a reaction and an unrelated field edge
        -- is not reported, since no single reaction accounts for it; a refined
        sweep brackets each change separately, so this arises only with
        ``refine=False``.

        :return: The reactions, ordered by the swept variable.
        :rtype: list[three_phase_line]
        """
        found: list[three_phase_line] = []
        for before, after in zip(self.steps, self.steps[1:]):
            for split, joined in ((before, after), (after, before)):
                found.extend(_reactions(self.system, split.sequence,
                                        joined.sequence, self._value_of(split)))
        return found

    def _value_of(self, step: section_step) -> float:
        """Return the swept variable's value at a step.

        :param step: The step to read.
        :type step: section_step
        :return: Temperature in K or pressure in Pa, per :attr:`swept`.
        :rtype: float
        """
        return _swept_value(self.swept, step)

    def __len__(self) -> int:
        """Return the number of solved steps.

        :return: Step count.
        :rtype: int
        """
        return len(self.steps)

    def __repr__(self) -> str:
        """Return a representation naming the sweep.

        :return: Human-readable description.
        :rtype: str
        """
        return (f"section(swept={self.swept!r}, fixed={self.fixed}, "
                f"n={len(self.steps)}, skipped={len(self.skipped)})")


def sweep_isobaric_section(sys: binary_system, P: num,
                           T_range: tuple[num, num], n: int,
                           *, refine: bool = True,
                           executor: Optional[Executor] = None) -> section:
    """Sweep temperature at fixed pressure, giving a T-x section.

    :param sys: The system to sweep.
    :type sys: binary_system
    :param P: Pressure in Pa, held fixed.
    :type P: num
    :param T_range: Temperature range (T_min, T_max) in K.
    :type T_range: tuple[num, num]
    :param n: Number of steps across the range.
    :type n: int
    :param refine: Whether to bisect for the exact swept value at which each
        field edge begins and ends; see :data:`REFINE_TOL`.
    :type refine: bool
    :param executor: A process pool to solve the sweep's steps and refinement
        bisections across, or None to solve them one by one here. The result
        is the same either way; see the module docstring.
    :type executor: Optional[concurrent.futures.Executor]
    :return: The completed section.
    :rtype: section
    :raises ValueError: If the range is not ascending or n is less than two.
    """
    return _sweep(sys, "T", P, T_range, n, refine, executor)


def sweep_isothermal_section(sys: binary_system, T: num,
                             P_range: tuple[num, num], n: int,
                             *, refine: bool = True,
                             executor: Optional[Executor] = None) -> section:
    """Sweep pressure at fixed temperature, giving a P-x section.

    :param sys: The system to sweep.
    :type sys: binary_system
    :param T: Temperature in K, held fixed.
    :type T: num
    :param P_range: Pressure range (P_min, P_max) in Pa.
    :type P_range: tuple[num, num]
    :param n: Number of steps across the range.
    :type n: int
    :param refine: Whether to bisect for the exact swept value at which each
        field edge begins and ends; see :data:`REFINE_TOL`.
    :type refine: bool
    :param executor: A process pool to solve the sweep's steps and refinement
        bisections across, or None to solve them one by one here. The result
        is the same either way; see the module docstring.
    :type executor: Optional[concurrent.futures.Executor]
    :return: The completed section.
    :rtype: section
    :raises ValueError: If the range is not ascending or n is less than two.
    """
    return _sweep(sys, "P", T, P_range, n, refine, executor)


def _sweep(sys: binary_system, swept: swept_variable, fixed: num,
           span: tuple[num, num], n: int, refine: bool,
           executor: Optional[Executor] = None) -> section:
    """Run a sweep and assemble the section.

    :param sys: The system to sweep.
    :type sys: binary_system
    :param swept: Which variable to sweep.
    :type swept: swept_variable
    :param fixed: Value of the other intensive variable, in SI.
    :type fixed: num
    :param span: Range of the swept variable, ascending, in SI.
    :type span: tuple[num, num]
    :param n: Number of steps.
    :type n: int
    :param refine: Whether to refine the endpoints of each field edge.
    :type refine: bool
    :param executor: A process pool to solve steps across, or None for here.
    :type executor: Optional[concurrent.futures.Executor]
    :return: The completed section.
    :rtype: section
    :raises ValueError: If the system is empty, the range is not ascending, or
        n is less than two.
    """
    if sys is None or len(sys) == 0:
        raise ValueError("Cannot sweep a section of a system with no phases.")
    lo, hi = float(span[0]), float(span[1])
    if not lo < hi:
        raise ValueError(
            f"A section needs an ascending range; got ({lo}, {hi}).")
    if n < 2:
        raise ValueError(f"A section needs at least two steps; got {n}.")

    grid = [float(value) for value in np.linspace(lo, hi, n)]
    if executor is None:
        solved = [_solve(sys, swept, fixed, value) for value in grid]
    else:
        # A few chunks per worker: enough to balance uneven step costs, few
        # enough that each task amortises shipping the system and warming
        # its caches over several steps.
        n_chunks = min(n, _CHUNKS_PER_CPU * (os.cpu_count() or 1))
        futures = [executor.submit(_solve_chunk, sys, swept, fixed,
                                   [float(v) for v in chunk])
                   for chunk in np.array_split(grid, n_chunks)]
        solved = [step for future in futures
                  for step in _loads(sys, future.result())]

    steps: list[section_step] = []
    skipped: list[float] = []
    for value, step in zip(grid, solved):
        if step is None:
            skipped.append(value)
        else:
            steps.append(step)

    if refine and len(steps) > 1:
        steps = _refine(sys, swept, fixed, steps, executor)

    return section(system=sys, swept=swept, fixed=fixed,
                   steps=tuple(steps), skipped=tuple(skipped))


def _solve(sys: binary_system, swept: swept_variable, fixed: num,
           value: float) -> Optional[section_step]:
    """Solve one step of a sweep.

    Builds this step's own tangents -- ``find_stability`` neither builds them
    nor leaves the ones it is given alone, so they can be neither omitted nor
    shared; see the module docstring.

    A state point whose tangent construction does not converge is reported as
    None rather than raised. Over a wide sweep some steps legitimately sit
    where a phase's miscibility gap is closing and the self-tangent solve has
    no two feet to stand on, and failing the whole section for one such step
    would make the sweep useless exactly where the diagram is most
    interesting. The caller sees them in :attr:`section.skipped`.

    A step whose candidate tangents all come back invalid is *not* treated as
    a failure, tempting though it is: a candidate is seeded from a crossing of
    two Gibbs curves, and curves routinely cross without the tangent
    construction having a solution on the composition axis at all. Most state
    points of a four-phase system look like this, and refusing them would
    empty the sweep. The isolated dropout where a solve really does fail is
    handled on continuity grounds instead, in :meth:`section.boundaries`.

    :param sys: The system being swept.
    :type sys: binary_system
    :param swept: Which variable is being swept.
    :type swept: swept_variable
    :param fixed: Value of the other intensive variable, in SI.
    :type fixed: num
    :param value: Value of the swept variable, in SI.
    :type value: float
    :return: The step, or None if its tangent construction failed.
    :rtype: Optional[section_step]
    """
    P, T = (fixed, value) if swept == "T" else (value, fixed)
    try:
        tangents = build_tangents(sys, P, T)
        sequence = find_stability(sys, tangents, P, T)
    except ValueError:
        return None
    return section_step(P=P, T=T, sequence=sequence)


_CHUNKS_PER_CPU = 3
"""How many tasks per CPU a parallel sweep splits its grid into."""


def _dumps(sys: binary_system, obj: Any) -> bytes:
    """Pickle an object with every phase of the system replaced by its index.

    The counterpart of :func:`_loads`; see the module docstring for why steps
    cannot simply be pickled whole.

    :param sys: The system whose phases are to travel as indices.
    :type sys: binary_system
    :param obj: What to pickle -- steps, or anything holding them.
    :type obj: Any
    :return: The pickle.
    :rtype: bytes
    """
    index_of = {id(ph): i for i, ph in enumerate(sys)}
    buffer = io.BytesIO()
    pickler = pickle.Pickler(buffer, pickle.HIGHEST_PROTOCOL)
    pickler.persistent_id = lambda o: index_of.get(id(o))
    pickler.dump(obj)
    return buffer.getvalue()


def _loads(sys: binary_system, blob: bytes) -> Any:
    """Unpickle a :func:`_dumps` pickle, binding phase indices to this system's phases.

    :param sys: The system whose own phase objects the indices resolve to.
    :type sys: binary_system
    :param blob: A pickle made by :func:`_dumps` against a copy of ``sys``.
    :type blob: bytes
    :return: The unpickled object.
    :rtype: Any
    """
    unpickler = pickle.Unpickler(io.BytesIO(blob))
    unpickler.persistent_load = lambda i: sys[i]
    return unpickler.load()


def _solve_chunk(sys: binary_system, swept: swept_variable, fixed: num,
                 values: list[float]) -> bytes:
    """Solve a run of sweep steps in a pool worker.

    :param sys: The worker's copy of the system being swept.
    :type sys: binary_system
    :param swept: Which variable is being swept.
    :type swept: swept_variable
    :param fixed: Value of the other intensive variable, in SI.
    :type fixed: num
    :param values: Values of the swept variable, in SI.
    :type values: list[float]
    :return: The list of :func:`_solve` results, one per value, as a
        :func:`_dumps` pickle.
    :rtype: bytes
    """
    return _dumps(sys, [_solve(sys, swept, fixed, value) for value in values])


def _bisect_task(sys: binary_system, swept: swept_variable, fixed: num,
                 bracket: bytes, key: Any, key_at_hi: bool) -> bytes:
    """Run one :func:`_bisect` in a pool worker.

    :param sys: The worker's copy of the system being swept.
    :type sys: binary_system
    :param swept: Which variable is being swept.
    :type swept: swept_variable
    :param fixed: Value of the other intensive variable, in SI.
    :type fixed: num
    :param bracket: ``(lo, hi)`` as a :func:`_dumps` pickle.
    :type bracket: bytes
    :param key: The transition key being located.
    :type key: Any
    :param key_at_hi: Whether the edge exists at ``hi`` rather than at ``lo``.
    :type key_at_hi: bool
    :return: ``(below, above)`` as a :func:`_dumps` pickle, each None where
        :func:`_bisect` returned ``lo`` or ``hi`` itself -- identity the
        caller's own ``lo`` and ``hi`` could not otherwise be recognised by.
    :rtype: bytes
    """
    lo, hi = _loads(sys, bracket)
    below, above = _bisect(sys, swept, fixed, lo, hi, key, key_at_hi)
    return _dumps(sys, (None if below is lo else below,
                        None if above is hi else above))


def _phase_index(sys: binary_system, ph: object) -> int:
    """Find a phase's position in the system by object identity.

    Identity rather than equality: two phases of a system may compare equal
    while being separate entries that a tangent distinguishes between, and
    ``phase.__eq__`` would collapse them. The phases here are the system's own
    objects, unchanged across every step of a sweep, so identity is both exact
    and stable.

    :param sys: The system to search.
    :type sys: binary_system
    :param ph: The phase to locate.
    :type ph: object
    :return: Index of the phase, or -1 if it is not in the system.
    :rtype: int
    """
    for i, candidate in enumerate(sys):
        if candidate is ph:
            return i
    return -1


def _assemblage(sys: binary_system, stable: object) -> tuple[int, ...]:
    """Name what is stable, as the indices of the phases making it up.

    One index for a single-phase field, two for a coexistence. A self-tangent
    gives the same index twice, which is correct: a miscibility gap is one
    phase coexisting with itself.

    :param sys: The system the phases belong to.
    :type sys: binary_system
    :param stable: A phase or a common tangent.
    :type stable: object
    :return: The phase indices, in tangent order.
    :rtype: tuple[int, ...]
    """
    if isinstance(stable, common_tangent):
        return (_phase_index(sys, stable.ph1), _phase_index(sys, stable.ph2))
    return (_phase_index(sys, stable),)


def _transitions(sys: binary_system,
                 sequence: stable_sequence) -> dict[Any, float]:
    """Find every composition at which a sequence's stable assemblage changes.

    Each transition is keyed by what lies on either side of it, which is what
    lets the same field edge be recognised from one step to the next. The key
    carries an occurrence counter as well, so that a sequence containing two
    transitions between the same pair of assemblages keeps them apart.

    :param sys: The system the sequence describes.
    :type sys: binary_system
    :param sequence: The stable sequence at one state point.
    :type sequence: stable_sequence
    :return: Mapping from transition key to the composition it sits at.
    :rtype: dict[Any, float]
    """
    found: dict[Any, float] = {}
    seen: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    for i in range(1, len(sequence)):
        left = _assemblage(sys, sequence[i - 1].stable)
        right = _assemblage(sys, sequence[i].stable)
        pair = (left, right)
        occurrence = seen.get(pair, 0)
        seen[pair] = occurrence + 1
        found[(pair, occurrence)] = float(sequence[i].X)
    return found


def _reactions(sys: binary_system, split: stable_sequence,
               joined: stable_sequence, value: float) -> list[three_phase_line]:
    """Find the three-phase reactions that turn one stable sequence into another.

    A reaction ``α + β, β, β + γ`` -> ``α + γ`` is found wherever replacing
    those three consecutive stretches of ``split`` by the single coexistence
    ``α + γ`` reproduces ``joined`` exactly, stretch for stretch. Requiring the
    rest of the sequence to agree is what ties the change to one reaction
    rather than to whatever else happened between the two steps.

    :param sys: The system the sequences describe.
    :type sys: binary_system
    :param split: The sequence in which ``β`` is still stable.
    :type split: stable_sequence
    :param joined: The sequence in which ``α + γ`` has replaced it.
    :type joined: stable_sequence
    :param value: The swept variable at ``split``, in SI.
    :type value: float
    :return: Each reaction found, located at ``split``; usually none.
    :rtype: list[three_phase_line]
    """
    names = [_assemblage(sys, seg.stable) for seg in split]
    target = [_assemblage(sys, seg.stable) for seg in joined]
    if len(names) != len(target) + 2:
        return []

    found: list[three_phase_line] = []
    # Stretches alternate phase, coexistence, phase, ...; a window opens on a
    # coexistence and needs a phase on either side of it.
    for j in range(1, len(names) - 2, 2):
        left, middle, right = names[j], names[j + 1], names[j + 2]
        if len(left) != 2 or len(middle) != 1 or len(right) != 2:
            continue
        alpha, gamma = left[0], right[1]
        if names[:j] + [(alpha, gamma)] + names[j + 3:] != target:
            continue
        t_left, t_right = split[j].stable, split[j + 2].stable
        X_beta = 0.5 * (float(t_left.x2) + float(t_right.x1))
        found.append(three_phase_line(
            X=(float(t_left.x1), X_beta, float(t_right.x2)), value=value,
            phases=(alpha, middle[0], gamma)))
    return found


def _close(key: Any, points: tuple[list[float], list[float]]) -> boundary:
    """Finish an edge that has been collected point by point.

    :param key: The transition key the edge was gathered under.
    :type key: Any
    :param points: Parallel lists of compositions and swept values.
    :type points: tuple[list[float], list[float]]
    :return: The finished edge.
    :rtype: boundary
    """
    (left, right), _ = key
    X, value = points
    return boundary(X=tuple(X), value=tuple(value), left=left, right=right)


def _swept_value(swept: swept_variable, step: section_step) -> float:
    """Return the swept variable's value at a step.

    :param swept: Which variable is being swept.
    :type swept: swept_variable
    :param step: The step to read.
    :type step: section_step
    :return: Temperature in K or pressure in Pa, per ``swept``.
    :rtype: float
    """
    return float(step.T if swept == "T" else step.P)


def _is_resolved(a: float, b: float) -> bool:
    """Decide whether two swept values are as close as refinement takes them.

    :param a: One swept value, in SI.
    :type a: float
    :param b: The other, in SI.
    :type b: float
    :return: True if they lie within :data:`REFINE_TOL` of each other.
    :rtype: bool
    """
    return abs(b - a) <= REFINE_TOL * max(abs(a), abs(b), 1.0)


def _refine(sys: binary_system, swept: swept_variable, fixed: num,
            steps: list[section_step],
            executor: Optional[Executor] = None) -> list[section_step]:
    """Insert steps at the swept values where field edges begin and end.

    A field that opens between two steps is first seen at the later of them, so
    its tip lands on the sweep grid rather than where the field actually
    begins, and the diagram shows a square end stepped at the sweep
    resolution. Bisecting between the last step without the edge and the first
    step with it locates the true onset to :data:`REFINE_TOL`.

    *Both* steps bracketing the change are kept, not only the one on which the
    bisected edge exists. At a three-phase reaction every edge of the fields on
    one side ends where every edge on the other side begins (see
    :class:`three_phase_line`), and bisecting on any one of them brackets them
    all: the step just below carries the ending edges' tips, the step just
    above the beginning ones'. Keeping one step would leave the edges on the
    other side ending a whole sweep step short of the reaction, and the
    reaction itself unlocatable from the steps.

    What is left of the interval either side of the bracket is examined in turn,
    so a second change between the same two grid steps -- an unrelated edge a
    few kelvin from a reaction -- is bracketed as well rather than lumped in
    with the first. The work is capped at
    :data:`config.SECTION_MAX_REFINEMENTS_PER_STEP` bisections per step.

    The inserted steps are ordinary solved steps, so every edge present at a
    refined value gains a point, not only the one that provoked the
    refinement.

    Intervals are bisected in rounds: every interval still open is bisected,
    then the remainders either side of each bracket form the next round. A
    bisection depends only on its own interval's endpoints, so the order is
    immaterial to the result -- short of exhausting the budget, which then
    falls evenly across the round rather than on whichever interval came
    first -- and it is what lets an ``executor`` bisect a whole round at once.

    :param sys: The system being swept.
    :type sys: binary_system
    :param swept: Which variable is being swept.
    :type swept: swept_variable
    :param fixed: Value of the other intensive variable, in SI.
    :type fixed: num
    :param steps: The solved steps, ascending.
    :type steps: list[section_step]
    :param executor: A process pool to bisect each round across, or None to
        bisect here.
    :type executor: Optional[concurrent.futures.Executor]
    :return: The steps with refinement steps merged in, still ascending.
    :rtype: list[section_step]
    """
    def keys_of(step: section_step) -> set[Any]:
        return set(_transitions(sys, step.sequence))

    keys = [keys_of(step) for step in steps]
    pending = [(steps[i], keys[i], steps[i + 1], keys[i + 1])
               for i in range(len(steps) - 1)]
    budget = _MAX_REFINEMENTS_PER_STEP * len(steps)

    inserted: list[section_step] = []
    while pending and budget > 0:
        work = []
        for lo, lo_keys, hi, hi_keys in pending:
            changed = lo_keys ^ hi_keys
            if not changed or _is_resolved(_swept_value(swept, lo),
                                           _swept_value(swept, hi)):
                continue
            if budget == 0:
                break
            budget -= 1
            # Any one changed edge will do: bisecting on it brackets every
            # edge that changes at the same value, and whatever changes
            # elsewhere in the interval is caught when its remainders are
            # examined next round. min() rather than next(iter()) only so the
            # choice is reproducible.
            key = min(changed)
            work.append((lo, lo_keys, hi, hi_keys, key, key in hi_keys))

        if executor is None:
            brackets = [_bisect(sys, swept, fixed, lo, hi, key, key_at_hi)
                        for lo, _, hi, _, key, key_at_hi in work]
        else:
            futures = [executor.submit(_bisect_task, sys, swept, fixed,
                                       _dumps(sys, (lo, hi)), key, key_at_hi)
                       for lo, _, hi, _, key, key_at_hi in work]
            brackets = []
            for (lo, _, hi, _, _, _), future in zip(work, futures):
                below, above = _loads(sys, future.result())
                brackets.append((lo if below is None else below,
                                 hi if above is None else above))

        pending = []
        for (lo, lo_keys, hi, hi_keys, _, _), (below, above) in zip(work, brackets):
            for step in (below, above):
                if step is not lo and step is not hi:
                    inserted.append(step)
            below_keys = lo_keys if below is lo else keys_of(below)
            above_keys = hi_keys if above is hi else keys_of(above)
            pending.append((lo, lo_keys, below, below_keys))
            pending.append((above, above_keys, hi, hi_keys))

    if not inserted:
        return steps

    merged = steps + inserted
    merged.sort(key=lambda step: _swept_value(swept, step))
    return merged


def _bisect(sys: binary_system, swept: swept_variable, fixed: num,
            lo: section_step, hi: section_step, key: Any,
            key_at_hi: bool) -> tuple[section_step, section_step]:
    """Bisect for the swept value at which one field edge appears or ends.

    :param sys: The system being swept.
    :type sys: binary_system
    :param swept: Which variable is being swept.
    :type swept: swept_variable
    :param fixed: Value of the other intensive variable, in SI.
    :type fixed: num
    :param lo: The solved step at the low end of the interval.
    :type lo: section_step
    :param hi: The solved step at the high end.
    :type hi: section_step
    :param key: The transition key being located; present at exactly one of
        ``lo`` and ``hi``.
    :type key: Any
    :param key_at_hi: Whether the edge exists at ``hi`` rather than at ``lo``.
    :type key_at_hi: bool
    :return: ``(below, above)``: the two solved steps bracketing the change,
        ascending, within :data:`REFINE_TOL` of each other unless a midpoint
        could not be solved. Either may be ``lo`` or ``hi`` itself, unmoved.
    :rtype: tuple[section_step, section_step]
    """
    absent, present = (lo, hi) if key_at_hi else (hi, lo)

    for _ in range(_MAX_BISECTIONS):
        a, p = _swept_value(swept, absent), _swept_value(swept, present)
        if _is_resolved(a, p):
            break
        step = _solve(sys, swept, fixed, 0.5 * (a + p))
        if step is None:
            # An unsolvable midpoint says nothing about where the edge starts,
            # so the interval cannot be halved on it; stop with the bracket
            # reached so far rather than loop on the same undecidable point.
            break
        if key in _transitions(sys, step.sequence):
            present = step
        else:
            absent = step

    return (absent, present) if key_at_hi else (present, absent)


if __name__ == "__main__":
    _sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
