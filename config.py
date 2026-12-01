#!/usr/bin/env python3.12

"""Configuration constants for numerical solvers and EOS methods.

Every tunable numerical tolerance, iteration cap and marching parameter used by
the phase-diagram machinery lives here, so the accuracy/speed trade-offs can be
twiddled in one place rather than hunted down across the solver modules. Each
module imports the constant it needs and, where it previously carried a
module-private name, re-binds it under that same name so nothing downstream (or
in the tests) has to change.

The groups below follow the pipeline: a general tolerance shared everywhere, the
common-tangent equilibrium solve, the section sweeps, the (P, T) curve error
fields, the generic curve tracer, the convex-hull envelope, and the endmember
chemical-potential memoisation. EOS-internal volume-root tolerances (the
per-equation-of-state Brent solves and the Maxwell-construction scan) are a
separate subsystem and are left in their own modules.
"""

# ---------------------------------------------------------------------------
# General
# ---------------------------------------------------------------------------

TOLERANCE = 1e-3
"""Default absolute tolerance for root-finding and equilibrium solvers, in J/mol.

This is the bar a candidate common tangent must clear to be accepted
(:meth:`model.solvers.common_tangent.common_tangent.is_common_tangent`), so it
is the energy scale that ultimately defines "close enough" for the whole
construction.
"""

_IMAG_TOL = 1e-8
"""Imaginary part tolerance for identifying real roots in polynomial solvers."""

_EPS_CLAMP = 1.0e-10
"""Composition clamp to keep values strictly inside (0, 1) and avoid singularities."""

_X_TOL = 1.0e-8
"""Composition separation below which two compositions are the same point.

TOLERANCE is an energy in J/mol and is the wrong scale for comparing mole
fractions, which are O(1). This sits far above the ~1e-15 spread a converged
root search leaves between two ends that have actually collapsed onto each other, and
far below the width of any miscibility gap that is physically resolvable: a gap
this narrow is within ~1e-16 relative of its critical temperature.
"""

FVV_CANCELLATION_ULPS = 8
"""Cancellation guard for :meth:`~model.thermo.phase.vdw_one_fluid_phase.vdw_one_fluid_phase._v_family`'s ``fVV``.

``fVV`` is a difference of two comparable-magnitude terms
(``RT/beta**2 - 2a/V**3``), and every composition derivative of ``V`` --
along with :meth:`~model.thermo.phase.vdw_one_fluid_phase.vdw_one_fluid_phase.d2G``'s
own ``F_VX**2/F_VV`` Schur complement -- divides by it. At the vapour
branch's own mechanical spinodal (``dP/dV = 0``, i.e. the true zero of
``fVV``) the two terms are equal in exact arithmetic but not bit-identical in
float64: measured directly (walking the adjacent representable ``T`` values
at a real state of this phase) the residual left by the subtraction there is
about one ULP relative to the terms being subtracted, and whether it happens
to land on exactly ``0.0`` or merely near it is a coincidence of the
particular ``a``, ``b`` values -- not something a caller can rely on. This is
a floating-point-hygiene threshold, not a physical one: it detects "the
subtraction destroyed every significant digit," not "how close to the
spinodal is too close," which is why a small integer multiple of machine
epsilon is the right unit for it rather than an energy or a distance in ``V``.
Below it, ``fVV`` carries no reliable sign or magnitude and the state is
treated as unevaluable, the same way an EOS with no real volume root there is
(see :meth:`~model.thermo.phase.vdw_one_fluid_phase.vdw_one_fluid_phase._spinodal_roots`'s
``except (ArithmeticError, ValueError)``).
"""

# ---------------------------------------------------------------------------
# Common-tangent equilibrium solve (model/solvers/common_tangent.py, slope_tangent.py)
# ---------------------------------------------------------------------------

SOLVE_TOL = 1.0e-14
"""Absolute step tolerance of the one-dimensional root searches: the foot and
slope searches of :mod:`model.solvers.slope_tangent`, and the Brent search in
:func:`~model.solvers.common_tangent._pin_is_faithful`.

Set far below :data:`TOLERANCE`, which is an energy in J/mol: each search is
asked to converge as tightly as the coordinates allow, and whether the point it
lands on is a common tangent at all is then judged on the residual by
:meth:`~model.solvers.common_tangent.common_tangent.is_common_tangent`, not on
the search stopping. The searches also stop at four ulps of the coordinate,
which is what binds for slopes of order 1e6 J/mol.

Not a useful speed knob: Newton converges quadratically, so tightening the
tolerance costs at most one more step. Measured on the seeded solve this
replaced, relaxing it to the Java applet's ~1e-6 scale broke the example-10
line-compound tangents, whose steep residuals need tight coordinates.
"""

SOLVE_U_MAX = 36.0
"""Largest logit coordinate a composition is read back at.

Not a physical limit but a representability one: ``expit(36)`` is the last value
still strictly below 1.0 in float64, so beyond it the composition would round
onto the endpoint where the chemical potentials diverge.

A foot past it is held at it as a pinned foot; see
:attr:`~model.solvers.common_tangent.common_tangent.pinned`.
"""

SOLVE_U_MIN = -700.0
"""Smallest logit coordinate a composition is read back at.

The bound is *not* the mirror of :data:`SOLVE_U_MAX`, because float64 is not
symmetric about the two ends of the composition axis. Approaching X = 1 the
quantity that has to stay representable is ``1 - X``, and it is lost as soon as
``expit(u)`` rounds to 1.0, which happens at u = 37. Approaching X = 0 the
quantity that has to stay representable is ``X`` itself, and ``expit(u)``
underflows to exactly 0.0 only at u = -745. Reflecting the upper bound onto the
lower one therefore gives away some twenty orders of magnitude for nothing:
it stops the search at X ~ 2e-16 when the representable floor is ~1e-304.

That reach is what a stoichiometric compound needs: a phase whose interaction
parameter is hugely negative has a Gibbs curve that is a narrow spike, and a
tangent drawn to it meets it at a composition where ``RT ln X`` balances an
interaction term of order 1e8 J/mol -- feet as small as X = 5e-18 in example 10.
``expit(-700)`` is 9.9e-305, still a positive normal double, which leaves the
margin against underflow that ``-745`` itself would not.
"""

PIN_MAXITER = 1000
"""Iteration cap for the one-dimensional Brent root search of a pinned tangent.

The search runs in the logit coordinate over a whole canyon, from
:data:`SOLVE_U_MIN` upward, and Brent falls back to bisection when it must, so
the cap sits well above the number of halvings that reach across such a range.
"""

SLOPE_GRID_POINTS = 32
"""Samples per canyon in the bracketing scan of
:func:`~model.solvers.slope_tangent.slope_tangents`.

The scan looks for sign changes of the intercept mismatch ``F(s)`` on a grid of
slopes, taken as ``dG`` at this many logit-spaced points across each of the two
canyons involved, so the grid is densest where a foot moves fastest. ``F'(s)``
is the difference of the two feet, so ``F`` can turn only where the feet cross;
a root is missed only if two lie between adjacent samples, which needs the feet
to cross twice within one grid cell.
"""

SLOPE_EDGE_STEP = 1.0e-7
"""Relative inward step, in the logit coordinate, from a canyon end that is not
an end of the axis, in :func:`~model.solvers.slope_tangent.slope_tangents`.

Where two canyons meet at a corner of the Gibbs curve, ``dG`` jumps and the
phase can only report one branch's value at the corner itself -- the left
canyon's, for a one-fluid phase -- so the right canyon read at its own left end
starts from the wrong slope. Stepping inward reads each canyon's own branch.
The step must exceed the precision the corner is located to and stay far below
any composition a tie line resolves; at a spinodal end it only gives up slopes
whose foot would sit on the spinodal, which no tie line has.
"""

DMU_FD_STEP = 1.0e-7
"""Relative step in the logit coordinate for the finite-difference fallback in
``common_tangent._dmu_du``.

Only reached where ``G''`` overflows, which happens at the very ends of the
composition axis; the forward difference there never evaluates ``G''`` directly.
"""

# ---------------------------------------------------------------------------
# Section sweeps (model/solvers/section.py)
# ---------------------------------------------------------------------------

SECTION_REFINE_TOL = 1.0e-5
"""Relative tolerance to which a field edge's endpoint is refined.

The Java reference's ``TX_Panel`` tolerance. Without refinement a field that
opens between two steps appears at whichever step first caught it, so its tip is
square and sits on the sweep grid rather than where the field actually begins; a
diagram drawn at 60 steps then shows visibly stair-stepped edges.
"""

SECTION_MAX_BISECTIONS = 40
"""Ceiling on the bisections spent locating one field-edge endpoint.

Bisection halves the interval each time, so :data:`SECTION_REFINE_TOL` is reached
in about twenty steps from any sensible sweep range. The ceiling exists only so a
pathological field -- one that flickers in and out on a scale finer than the
model resolves -- terminates rather than bisecting forever.
"""

SECTION_MAX_REFINEMENTS_PER_STEP = 4
"""Ceiling on the field-edge refinements spent per sweep step, on average.

Refinement re-examines what is left of an interval once one change in it has
been bracketed, so that a second change in the same interval -- a field edge
appearing a few kelvin from a three-phase reaction, say -- is bracketed too.
Each refinement brackets one change in the stable assemblage, and a section has
only a handful per step even through an invariant point, so the ceiling is
reached only by a field flickering in and out, which it stops from consuming
the sweep.
"""

# ---------------------------------------------------------------------------
# (P, T) curve error-field thresholds (univariant / critical / coincidence)
# ---------------------------------------------------------------------------
#
# Each is the error, in J/mol, below which a (P, T) point counts as on the
# curve. ``config.TOLERANCE`` is deliberately not used: it describes a channel
# narrower than the 1-D minimiser inside the CurveTracer resolves, so the march
# loses the curve. One J/mol is five orders of magnitude below any
# thermodynamically meaningful energy difference and leaves the channel wide
# enough to follow. The Java applet ran these tighter (univariant 1e-3,
# coincidence 1e-6) because its tracer resolved a narrower channel.

UNIVARIANT_ERROR_TOL = 1.0
"""Three-phase coincidence threshold, in J/mol (Java applet used 1e-3)."""

CRITICAL_ERROR_TOL = 1.0
"""Critical-line curvature threshold, in J/mol."""

CRITICAL_CONCAVITY_END_POINTS_PER_DECADE = 16
"""Geometric refinement of the concavity pre-scan against each endmember, in grid
points per decade of ``X`` (or ``1 - X``) between the clamp and where the
geometric spacing reaches the uniform one; see :func:`model.solvers.critical._concavity_grid`."""

CRITICAL_CONCAVITY_SCAN_POINTS = 200
"""Composition grid points :meth:`model.solvers.critical.critical._stationary_minima` samples.

A single bounded 1-D minimiser over the whole (0, 1) composition axis assumes
``d2G(X)`` has one concave dip, which holds for a regular-solution
:class:`~model.thermo.phase.binary_phase.binary_phase` but not in general: a
phase whose ``d2G`` interpolates between two very different pure-endmember
behaviours (e.g. :class:`~model.thermo.phase.vdw_one_fluid_phase.vdw_one_fluid_phase`
mixing two fluids with very different critical temperatures) can have a second,
shallower local minimum elsewhere on the axis, and Brent's method finds
whichever one it lands on first rather than reliably the deeper one. This
constant sizes the uniform part of that pre-scan, in the same grid-then-refine spirit as
``TRACER_EDGE_DIVISIONS * TRACER_EDGE_SAMPLES``: coarse enough to evaluate
quickly, fine enough that two genuine local minima are not merged into the
same scan interval.
"""

COINCIDENCE_ERROR_TOL = 1.0
"""Two-phase tangency (coincidence/azeotrope) threshold, in J/mol (Java: 1e-6)."""

COINCIDENCE_XTOL = 1.0e-15
"""Absolute composition tolerance when polishing a coincidence onto a root of ``h'``.

A line compound's spike is a few thousandths of the axis wide and ``h'`` crosses
it at about 1e9 J/mol per unit composition, so a composition error of 1e-15 still
leaves ``h'`` within about 1e-6 J/mol of zero.
"""

# ---------------------------------------------------------------------------
# Generic curve tracer (model/curves/curve_tracer.py)
# ---------------------------------------------------------------------------

TRACER_COORD_TOL = 1.0e-12
"""Tolerance for exact coordinate comparisons (accounting for floating-point error)."""

TRACER_PENALTY = 1.0e30
"""Penalty value returned by the objective for non-finite error values.

Large enough that a penalised point never wins a minimisation against a real one,
but small enough to survive Brent's parabolic step: that step forms products of
coordinate differences with function differences, and coordinates here are
pressures of order 1e9 Pa. A penalty near the top of the double range overflows
those products as soon as one sample is penalised and another is not.
"""

TRACER_EDGE_DIVISIONS = 20
"""Sub-intervals per window edge when scanning for curve seeds."""

TRACER_EDGE_SAMPLES = 5
"""Error-field samples per edge sub-interval in the seed scan.

The scan samples each edge on a uniform grid of ``TRACER_EDGE_DIVISIONS *
TRACER_EDGE_SAMPLES`` intervals, then refines only the grid's local minima.
A curve's crossing is a V-shaped zero of the error field, so any two crossings
more than one grid step apart each leave a local minimum in the samples. At the
applet's 400-pixel resolution the step is 4 px. On examples 1-10 this finds the
same seeds as minimising each sub-interval outright, from about a quarter of the
evaluations, and fixed sample points let the triples of one system share their
pairwise tangent solves (see :class:`model.solvers.univariant.tangent_cache`).
"""

TRACER_INTERIOR_DIVISIONS = 4
"""Parts each window axis is split into by the seed scan's interior lines.

Besides its four edges, the seed scan samples ``TRACER_INTERIOR_DIVISIONS - 1``
interior isobars and as many interior isotherms, each exactly like an edge. They
cut the window into ``TRACER_INTERIOR_DIVISIONS**2`` cells, and a connected
curve whose P-extent or T-extent exceeds one cell's crosses a scan line and is
seeded, even if it never reaches the window boundary -- a critical locus ending
at two pure-component critical points inside the window, say, or a closed loop.
A curve that fits wholly inside one cell is still missed. At 4 the scan samples
ten lines rather than four, so it costs about 2.5 times the edge scan alone; 1
restores the edge-only scan.
"""

UNIVARIANT_TANGENT_CACHE_SIZE = 65536
"""Entries kept by one :class:`model.solvers.univariant.tangent_cache`.

Each entry is one ordered phase pair's admissible tangents at one (P, T). The
entries worth keeping are the seed-scan grid points, which every triple of the
system revisits: four edges and ``2 * (TRACER_INTERIOR_DIVISIONS - 1)`` interior
lines of ``TRACER_EDGE_DIVISIONS * TRACER_EDGE_SAMPLES + 1`` points per ordered
pair, about 36 000 for example 10's thirty-six pairs. The bound only stops
the refinement and fallback evaluations, which no other triple revisits, from
growing the cache without limit.
"""

TRACER_MAX_TRACK_POINTS = 1200
"""Safety cap on the number of points in one traced track."""

TRACER_MINIMIZER_XATOL_REL = 1.0e-4
"""Relative tolerance of the bounded 1-D minimiser used to locate the curve on a
segment; scaled by the segment length.

The Java tracer's Brent tol was ``1e-6``. That value converges each 1-D
minimisation to ~27 error-field evaluations, and the error field -- a full
common-tangent solve -- is by far the most expensive thing the tracer touches, so
the tolerance is the tracer's dominant speed knob. Loosening it to ``1e-4`` cuts
one pathological univariant trace by ~18% while moving the marched points only
marginally (197 -> 196 points on the same curve), and the full test suite stays
green. ``1e-3`` is ~35% faster but shifts a traced coincidence endpoint by
~0.014 K, past the 0.01 K tolerance two ``test_coincidence`` assertions hold it
to; ``1e-2`` is coarse enough that the march loses the curve entirely. ``1e-4``
is thus the loosest value that keeps every test green; tighten back toward
``1e-6`` if a future curve needs finer marching.
"""

TRACER_MINIMIZER_XATOL_FLOOR = 1.0e-9
"""Absolute floor on the 1-D minimiser tolerance, so a tiny segment still stops."""

# ---------------------------------------------------------------------------
# Predictor-corrector continuation (model/curves/continuation.py)
# ---------------------------------------------------------------------------
#
# The continuation tracer works in scaled coordinates: pressure and temperature
# in pixels of the marching resolution, compositions as logit coordinates
# u = logit X. Step lengths and step tolerances below are in those units.

CONTINUATION_STEP_PX = 1.0
"""Largest predictor step, in pixels, of either P or T.

Measured coordinate by coordinate rather than as arc length, because that is how
the marching tracer advances -- one pixel cell per point, a diagonal step moving
a pixel in each -- so a traced curve is sampled exactly as densely as it would
be marched. Downstream consumers then see the same resolution, and the per-point
stability tagging costs no more than it did; an arc-length step of one pixel
puts up to a quarter more points on a diagonal curve. The curves are smooth on
this scale, so the limit is set by the display, not by the corrector.
"""

CONTINUATION_STEP_U = 0.5
"""Largest predictor step of any composition coordinate, in logit units.

Caps the step where a curve barely moves in (P, T) while a composition runs
quickly -- near a critical endpoint or a composition bound -- so the predictor
never throws a foot across a canyon.
"""

CONTINUATION_MIN_STEP_PX = 1.0e-3
"""Step length, in pixels, below which the tracer stops halving and gives up.

Reached only at a genuine singularity (a critical endpoint, where two feet of a
phase merge and the Jacobian loses rank) or where the equations stop describing
the curve; the marching tracer then takes over from the last point.
"""

CONTINUATION_MAX_NEWTON = 10
"""Iteration cap of one Moore-Penrose corrector solve.

A predicted point within a pixel of the curve converges in two or three
iterations; more than a handful means the step was too long and is retried
shorter, which is cheaper than iterating on.
"""

CONTINUATION_STEP_TOL = 1.0e-9
"""Corrector step, in scaled coordinates, below which the point has converged."""

CONTINUATION_RESIDUAL_TOL = TOLERANCE
"""Largest residual, in J/mol, at which a corrector that has stopped contracting
still counts as converged.

The equations are chemical-potential differences, and the phase interface takes
X rather than 1 - X, so a foot near X = 1 carries a rounding floor of about
``RT eps / (1 - X)`` in its chemical potentials: the corrector contracts
quadratically down to it and then stalls. That floor is accepted when it lies
below :data:`TOLERANCE`, the bar a common tangent must clear anyway.
"""

CONTINUATION_MAX_CORRECTION = 3.0
"""Largest single corrector step, in scaled coordinates, before the solve is
abandoned as diverging."""

CONTINUATION_CONTRACTION = 0.5
"""Largest ratio of successive corrector steps that still counts as converging."""

CONTINUATION_MAX_TURN = 0.2
"""Largest angle, in radians, between successive tangents of an accepted step.

A larger turn means the predictor may have jumped to another branch or cut a
corner, so the step is retried shorter.
"""

CONTINUATION_SINGULAR_RTOL = 1.0e-12
"""Smallest ratio of the least to the largest singular value of the Jacobian at
which the curve is still regular. Below it the tangent is undefined: two feet
have merged, or the curve has reached a branch point."""

CONTINUATION_MERGE_U = 1.0e-4
"""Separation of two feet of the same phase, in logit units, below which they
have merged -- a critical endpoint, where the curve ends."""

CONTINUATION_SHARED_FOOT_XTOL = 1.0e-3
"""Composition gap below which two tangents' feet on one phase are the same foot.

A univariant seed is set up from the two tangents that agree best there, which
share one foot on the phase they have in common -- but only to the tolerance the
seed was traced to, so the two copies differ slightly. Feet on the same phase
closer than this are merged into the shared foot of the three-phase line;
tangents with no such pair do not form one, and the seed is left to the marching
tracer.
"""

CONTINUATION_PIN_1MX = 7.5e-9
"""``1 - X`` below which a free foot near X = 1 is pinned to the end of the axis.

A free foot resolves to :data:`CONTINUATION_RESIDUAL_TOL` while
``RT eps / (1 - X)`` stays below it, and a pinned foot stands in faithfully for
the true one while the line misses the Gibbs curve by less than it,
``RT (1 - X) / 2``. Both hold together between the two bounds, whose geometric
mean ``sqrt(2 eps) = 1.5e-8`` is independent of temperature and tolerance.
Pinning at half that, and unpinning at twice it
(:data:`CONTINUATION_UNPIN_1MX`), switches inside that window, with hysteresis
so a foot hovering near the switch does not flip back and forth.
"""

CONTINUATION_UNPIN_1MX = 3.0e-8
"""``1 - X`` of a pinned foot's true tangency above which it is released again.
See :data:`CONTINUATION_PIN_1MX`."""

CONTINUATION_PIN_U_LO = SOLVE_U_MIN + 5.0
"""Logit coordinate below which a free foot near X = 0 is pinned.

Near X = 0 the composition itself is represented to full relative precision, so
there is no rounding floor to escape and pinning is only needed where ``expit``
would underflow, a few units above :data:`SOLVE_U_MIN`.
"""

CONTINUATION_UNPIN_U_LO = SOLVE_U_MIN + 10.0
"""Logit coordinate of a pinned low foot's true tangency above which it is
released again. See :data:`CONTINUATION_PIN_U_LO`."""

# ---------------------------------------------------------------------------
# Convex-hull envelope (model/solvers/envelope.py)
# ---------------------------------------------------------------------------

ENVELOPE_ROOT_MAXITER = 1000
"""Iteration cap for the envelope's Brent root search.

Brent falls back to bisection when it must, and bisecting a bracket from ``_X_LO``
up to a spinodal down to a root near 1e-22 takes of order four hundred halvings;
the cap sits well above that so a slow bracket is never cut off.
"""

# ---------------------------------------------------------------------------
# Endmember chemical-potential memoisation and equality (model/thermo/component.py)
# ---------------------------------------------------------------------------

MU_CACHE_P_RTOL = 1.0e-12
"""Relative tolerance on pressure for a chemical-potential cache hit."""

MU_CACHE_P_ATOL = 1.0e-6
"""Absolute tolerance on pressure (Pa) for a chemical-potential cache hit."""

MU_CACHE_T_RTOL = 1.0e-12
"""Relative tolerance on temperature for a chemical-potential cache hit."""

MU_CACHE_T_ATOL = 1.0e-9
"""Absolute tolerance on temperature (K) for a chemical-potential cache hit."""

COMPONENT_EQ_RTOL = 1.0e-5
"""Relative tolerance on reference-state values in ``endmember.__eq__`` (numpy default)."""

COMPONENT_EQ_ATOL = 1.0e-8
"""Absolute tolerance on reference-state values in ``endmember.__eq__`` (numpy default)."""

# ---------------------------------------------------------------------------
# Excess-energy models (model/thermo/excess/)
# ---------------------------------------------------------------------------

EXCESS_SLOPE_RTOL = 1.0e-8
"""Relative tolerance for comparing the pressure slope ``dW/dP`` of two excess
models in ``LinearExcess.__eq__``.

The slope carries units of volume (m^3/mol, typically 1e-7 to 1e-5) while
``TOLERANCE`` is an energy scale (1e-3 J/mol); comparing the slope against it
directly would make every nonzero slope compare equal to every other. The
intercept ``W(P0)`` is still an energy and is compared against ``TOLERANCE``,
matching how the old scalar ``mixing_parameter`` was compared.
"""

EXCESS_SLOPE_ATOL = 1.0e-12
"""Absolute tolerance (m^3/mol) for comparing two slopes, alongside
:data:`EXCESS_SLOPE_RTOL`.

A purely relative bound is unsatisfiable exactly where it matters most: two
models with the same, or nominally-zero, slope can differ by float noise with
no larger scale to divide by (``scale = max(|a|, |b|) = 0`` makes any nonzero
difference fail). This floor is sized to the slope difference that could
actually change the physics: a slope difference ``delta`` shifts ``W`` by
``delta * dP``, and over the widest pressure window this project traces
(~1e9 Pa) an atol of ``1e-12`` keeps the induced difference in ``W`` under
``1e-3`` J/mol -- :data:`TOLERANCE` itself -- so the two tolerances agree on
what "the same phase" means.
"""
