"""
Shared fixtures and numerical-differentiation helpers for the thermodynamic
consistency test suite.

The suite verifies that the Maxwell relations hold across the EOS, component,
and phase layers, and that every derivative the model exposes analytically
agrees with a numerically differentiated version of the quantity it claims to
differentiate.

Numerical differentiation is delegated to ``scipy.differentiate.derivative``,
which performs adaptive Richardson extrapolation and reports an error estimate.
Per the project guidelines we do not reimplement finite-difference machinery
where SciPy already provides a well-tested implementation.

All quantities are SI (see CLAUDE.md).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.constants import R
from scipy.differentiate import derivative

from model.thermo.component import endmember
from model.thermo.eos.birch_murnaghan import BirchMurnaghan3rd
from model.thermo.eos.redlich_kwong import RedlichKwong
from model.thermo.eos.van_der_waals import VanDerWaals
from model.thermo.eos.virial import Virial
from model.thermo.heat_capacity.haas_fisher import HaasFisher
from model.thermo.phase import binary_phase

type num = np.number[Any]

# ---------------------------------------------------------------------------
# Reference state and evaluation grids
# ---------------------------------------------------------------------------

P0 = 1.0e5      # reference pressure, Pa
T0 = 298.15     # reference temperature, K

# Supercritical for both fluids below (Tc ~ 126 K and ~ 190 K), so the van der
# Waals cubic has a single real root and ``VanDerWaals.V`` is unambiguous.
T_GRID = (250.0, 400.0, 700.0, 1200.0)
P_GRID = (5.0e4, 1.0e5, 5.0e5, 2.0e6, 1.0e7)
X_GRID = (0.05, 0.2, 0.37, 0.5, 0.63, 0.8, 0.95)


# ---------------------------------------------------------------------------
# Numerical differentiation helpers
# ---------------------------------------------------------------------------


def elementwise(f: Callable[[float], float]) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """
    Lifts a scalar-valued function of one scalar argument to an elementwise
    array function of the shape ``scipy.differentiate.derivative`` requires.

    The thermodynamic model is written for scalar arguments (``VanDerWaals.V``
    solves a cubic with ``np.roots``, ``binary_phase.G`` branches on ``X``), so
    the loop is unavoidable and cheap enough at test scale.

    Parameters
    ----------
    f : Callable[[float], float]
        Scalar function to lift.

    Returns
    -------
    Callable
        Function mapping an array of abscissae to an array of values of the
        same shape.
    """
    def wrapped(x: NDArray[np.float64]) -> NDArray[np.float64]:
        arr = np.asarray(x, dtype=float)
        return np.array([f(float(v)) for v in arr.ravel()]).reshape(arr.shape)
    return wrapped


# Relative tolerance used for the *outer* derivative whenever a derivative is
# taken of a quantity that is itself a numerical derivative (see :func:`d2` and
# :func:`mixed`).
#
# The inner call returns a value carrying roughly 1e-13 relative noise, and the
# outer Richardson extrapolation amplifies that noise by 1/h as it refines. Left
# at SciPy's machine-precision default the extrapolation therefore walks off the
# truncation-limited branch into the noise-dominated one: it exhausts ``maxiter``
# without converging *and* returns a worse estimate than it had several steps
# earlier. Stopping at 1e-5 keeps the result on the good branch -- empirically it
# improves the accuracy of the nested derivatives by about two orders of
# magnitude relative to the unconverged answer.
NESTED_RTOL = 1.0e-5


def d1(f: Callable[[float], float],
       x: float,
       step: float | None = None,
       rtol: float | None = None,
       atol: float | None = None) -> float:
    """
    Returns the first derivative of ``f`` at ``x`` by Richardson-extrapolated
    central differences.

    Parameters
    ----------
    f : Callable[[float], float]
        Function to differentiate.
    x : float
        Abscissa at which to differentiate.
    step : float, optional
        Initial step size. Defaults to 1e-3 * max(|x|, 1), which keeps the step
        scaled to the magnitude of the variable (pressures are ~1e5, mole
        fractions are ~1).
    rtol : float, optional
        Relative convergence target handed to SciPy. Defaults to SciPy's own
        machine-precision target, which is the right choice when ``f`` is
        evaluated analytically. Pass a looser value when ``f`` is itself computed
        numerically and cannot be resolved to that accuracy; see
        :data:`NESTED_RTOL`.
    atol : float, optional
        Absolute convergence target handed to SciPy. Required whenever the
        derivative being sought can pass through zero: a relative target is
        unsatisfiable at a zero crossing, so SciPy refines the step until it
        exhausts ``maxiter`` and, on the way, walks off the truncation-limited
        branch into the noise-dominated one. Pass a value scaled to the
        magnitude on which the caller actually compares -- typically a few
        orders of magnitude below the test's own tolerance.

    Returns
    -------
    float
        The derivative estimate.

    Raises
    ------
    AssertionError
        If SciPy reports that the extrapolation failed to converge.
    """
    if step is None:
        step = 1.0e-3 * max(abs(x), 1.0)
    tolerances = {}
    if rtol is not None:
        tolerances["rtol"] = rtol
    if atol is not None:
        tolerances["atol"] = atol
    res = derivative(elementwise(f), x, initial_step=step,
                     tolerances=tolerances or None)
    assert res.success, f"derivative of f at x={x} did not converge (status={res.status})"
    return float(res.df)


def d2(f: Callable[[float], float],
       x: float,
       step: float | None = None,
       atol: float | None = None) -> float:
    """
    Returns the second derivative of ``f`` at ``x`` by nesting :func:`d1`.

    Nesting two Richardson-extrapolated first derivatives loses roughly half the
    available precision, so the outer derivative is only asked to converge to
    :data:`NESTED_RTOL` and comparisons against second derivatives should use a
    relative tolerance no tighter than ~1e-4.

    ``atol`` is forwarded to the outer derivative, and is needed when the second
    derivative can vanish -- see the ``atol`` note in :func:`d1`.
    """
    if step is None:
        step = 1.0e-3 * max(abs(x), 1.0)
    return d1(lambda u: d1(f, u, step), x, step, rtol=NESTED_RTOL, atol=atol)


def mixed(f: Callable[[float, float], float],
          x: float,
          y: float,
          step_x: float | None = None,
          step_y: float | None = None) -> float:
    """
    Returns the mixed second partial d2f/dx dy, differentiating first with
    respect to ``y`` and then with respect to ``x``.

    Swapping the argument order and comparing the two results is how the suite
    tests the symmetry of second derivatives (Schwarz's theorem), which is the
    statement underlying every Maxwell relation.

    As in :func:`d2`, the outer derivative is asked for :data:`NESTED_RTOL`
    rather than machine precision, since its integrand is a numerical derivative.
    """
    return d1(lambda u: d1(lambda v: f(u, v), y, step_y),
              x, step_x, rtol=NESTED_RTOL)


def rel_err(a: float, b: float) -> float:
    """Returns the relative difference between ``a`` and ``b``, scaled by the larger magnitude."""
    scale = max(abs(a), abs(b), 1.0e-300)
    return abs(a - b) / scale


# ---------------------------------------------------------------------------
# Fixtures: equations of state
# ---------------------------------------------------------------------------


@pytest.fixture
def vdw_a() -> VanDerWaals:
    """Van der Waals EOS with literature N2 parameters (Tc ~ 126 K)."""
    return VanDerWaals(0.1370, 3.87e-5)


@pytest.fixture
def vdw_b() -> VanDerWaals:
    """Van der Waals EOS with literature CH4 parameters (Tc ~ 190 K)."""
    return VanDerWaals(0.2303, 4.31e-5)


@pytest.fixture
def bm3_a() -> BirchMurnaghan3rd:
    """Third-order Birch-Murnaghan EOS with periclase (MgO)-like parameters."""
    return BirchMurnaghan3rd(1.124e-5, 160.0e9, 4.2)


@pytest.fixture
def bm3_b() -> BirchMurnaghan3rd:
    """A second, distinct Birch-Murnaghan EOS so two solids are not degenerate."""
    return BirchMurnaghan3rd(2.5e-5, 100.0e9, 5.0)


@pytest.fixture
def rk_a() -> RedlichKwong:
    """Redlich-Kwong EOS with literature N2 parameters (Tc ~ 126.2 K, Pc ~ 3.39 MPa)."""
    return RedlichKwong(1.559670507313325, 2.6817129263741517e-05)


@pytest.fixture
def rk_b() -> RedlichKwong:
    """Redlich-Kwong EOS with literature CH4 parameters (Tc ~ 190.6 K, Pc ~ 4.60 MPa)."""
    return RedlichKwong(3.222059677202934, 2.984816888255075e-05)


@pytest.fixture
def rk_ideal() -> RedlichKwong:
    """
    Redlich-Kwong EOS with a = 0 and a very small b: the near-ideal limit.

    ``b`` cannot be zero because the constructor rejects it; see the identical
    reasoning in :func:`vdw_ideal`.
    """
    return RedlichKwong(0.0, 1.0e-15)


@pytest.fixture
def virial_a() -> Virial:
    """
    Virial EOS truncated at the third coefficient, with B and C of the order
    of magnitude reported for N2 near room temperature (B ~ -5 cm^3/mol,
    C ~ 1000 cm^6/mol^2).
    """
    return Virial(-5.0e-6, 1.0e-9)


@pytest.fixture
def virial_b() -> Virial:
    """A second, distinct virial EOS so two gases are not degenerate."""
    return Virial(-8.0e-6, 1.5e-9)


@pytest.fixture
def virial_ideal() -> Virial:
    """Virial EOS with B = C = 0: the ideal-gas limit, PV = RT exactly."""
    return Virial(0.0, 0.0)


@pytest.fixture
def vdw_ideal() -> VanDerWaals:
    """
    Van der Waals EOS with a = 0 and a very small b: the near-ideal limit.

    ``b`` cannot be zero because the constructor rejects it, so we use a value
    small enough that the residual non-ideality sits well below the tolerances
    the ideal-limit tests assert. With a = 0 the EOS gives V = RT/P + b exactly,
    so the relative departure from the ideal gas is b/V, worst at the smallest
    volume on the grid (P = 1e7, T = 250, V ~ 2.1e-4). b = 1e-15 puts that at
    5e-12, comfortably inside the 1e-9 those tests use; b = 1e-12 would leave it
    at 5e-9 and fail them.
    """
    return VanDerWaals(0.0, 1.0e-15)


# ---------------------------------------------------------------------------
# Fixtures: heat capacity models
# ---------------------------------------------------------------------------


@pytest.fixture
def cp_a() -> HaasFisher:
    """Haas-Fischer Cp with coefficients of a plausible magnitude, in J/(mol K)."""
    return HaasFisher(30.0, -100.0, -1.0e5, 1.0e7)


@pytest.fixture
def cp_b() -> HaasFisher:
    """A second, distinct Haas-Fischer Cp so the two endmembers are not degenerate."""
    return HaasFisher(35.0, -150.0, -2.0e5, 2.0e7)


@pytest.fixture
def cp_constant() -> HaasFisher:
    """Haas-Fischer reduced to a constant Cp = k0, for closed-form comparisons."""
    return HaasFisher(25.0, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Fixtures: components
# ---------------------------------------------------------------------------


@pytest.fixture
def comp_a(vdw_a: VanDerWaals, cp_a: HaasFisher) -> endmember:
    """Endmember 1: reference state (P0, T0, H0 = -1.0e5 J/mol, S0 = 200 J/(mol K))."""
    return endmember(vdw_a, cp_a, np.array([P0, T0, -1.0e5, 200.0]))


@pytest.fixture
def comp_b(vdw_b: VanDerWaals, cp_b: HaasFisher) -> endmember:
    """Endmember 2: reference state (P0, T0, H0 = -1.5e5 J/mol, S0 = 220 J/(mol K))."""
    return endmember(vdw_b, cp_b, np.array([P0, T0, -1.5e5, 220.0]))


@pytest.fixture
def comp_ideal(vdw_ideal: VanDerWaals, cp_constant: HaasFisher) -> endmember:
    """Endmember whose EOS is the ideal gas limit and whose Cp is constant."""
    return endmember(vdw_ideal, cp_constant, np.array([P0, T0, 0.0, 100.0]))


@pytest.fixture
def comp_solid_a(bm3_a: BirchMurnaghan3rd, cp_a: HaasFisher) -> endmember:
    """Condensed endmember 1: the periclase-like solid, same reference state as comp_a."""
    return endmember(bm3_a, cp_a, np.array([P0, T0, -1.0e5, 200.0]))


@pytest.fixture
def comp_solid_b(bm3_b: BirchMurnaghan3rd, cp_b: HaasFisher) -> endmember:
    """Condensed endmember 2: the softer solid, same reference state as comp_b."""
    return endmember(bm3_b, cp_b, np.array([P0, T0, -1.5e5, 220.0]))


# ---------------------------------------------------------------------------
# Fixtures: phases
# ---------------------------------------------------------------------------

W_REGULAR = 12000.0  # regular-solution interaction parameter, J/mol


@pytest.fixture
def phase_regular(comp_a: endmember, comp_b: endmember) -> binary_phase:
    """
    Regular solution with W = 12 kJ/mol.

    The critical temperature of the miscibility gap is Tc = W / (2R) ~ 722 K, so
    this phase exhibits both the one-minimum and two-minimum topologies over the
    test temperature grid.
    """
    return binary_phase(comp_a, comp_b, W_REGULAR)


@pytest.fixture
def phase_ideal(comp_a: endmember, comp_b: endmember) -> binary_phase:
    """Ideal solution (W = 0): no excess Gibbs energy, no miscibility gap."""
    return binary_phase(comp_a, comp_b, 0.0)


@pytest.fixture
def phase_solid(comp_solid_a: endmember, comp_solid_b: endmember) -> binary_phase:
    """
    Regular solution of two Birch-Murnaghan solids.

    Where the van der Waals phases above cease to exist at non-positive
    pressure, a solid does not: stretched past the volume it takes at zero
    pressure it sits under tension, at a negative pressure its equation of state
    describes perfectly well. That makes this the fixture the tension branch of
    the pressure inversion is tested on, and hence the one on which F and U are
    exercised over the whole pressure axis rather than half of it.

    The stretching does end somewhere. Each endmember has a tensile spinodal --
    near -28 GPa for the stiffer one and -15 GPa for the softer -- past which
    ``BirchMurnaghan3rd.V`` has no root to return, and the mixture inherits the
    nearer of the two at around -12.6 GPa at mid composition.
    """
    return binary_phase(comp_solid_a, comp_solid_b, W_REGULAR)


@pytest.fixture
def phase_symmetric(comp_a: endmember) -> binary_phase:
    """
    Regular solution whose two endmembers are the same component object.

    Its Gibbs energy must satisfy G(X) == G(1 - X) exactly, which is a strong
    check on the composition bookkeeping in G, dG and the partial molar
    quantities.
    """
    return binary_phase(comp_a, comp_a, W_REGULAR)
