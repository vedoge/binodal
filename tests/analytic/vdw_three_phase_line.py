"""Generate the independent reference for a van der Waals one-fluid three-phase line.

Writes ``tests/data/vdw_three_phase_line.json``: the liquid-liquid-vapour line
of the van Konynenburg-Scott (1980) figure 7 type-II mixture (equal sizes,
``zeta = 0.473``, ``Lambda = 0.105``), computed from the van der Waals
equation of state directly and sharing no code with ``model/``.
:mod:`tests.test_univariant` checks the traced single-phase three-phase line
against it.

With ``A(X, V)`` the molar Helmholtz energy (``-RT ln(V - b) - a/V`` plus ideal
mixing; ``a(X)`` quadratic with ``a12 = (1 - k12) sqrt(a1 a2)``, ``b(X)``
linear), three phases at ``(X_i, V_i)`` coexist at (P, T) when::

    P(X_i, V_i) = P                      i = 1, 2, 3
    mu_k(X_i, V_i) = mu_k(X_1, V_1)      k = 1, 2;  i = 2, 3

seven equations in the seven unknowns ``X_i, V_i, P``, with
``mu_1 = G + (1 - X) A_X`` and ``mu_2 = G - X A_X``, ``G = A + P V``. They are
solved in ``logit X`` and ``s = ln(V / b - 1)``, which keep every unknown in
range, at temperatures stepped up from ``Tr = 0.80`` to ``Tr = 0.90`` (the upper
critical endpoint is near ``Tr = 0.905``), each start taken from the previous
solution. The first start is hand-picked; its volumes are the liquid and
vapour roots of the van der Waals cubic there. A point is kept only if every
residual falls below ``1e-10``.

SymPy is not a project dependency, so run this with::

    uv run --with sympy python tests/analytic/vdw_three_phase_line.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import sympy as sp
from scipy.constants import R
from scipy.optimize import fsolve

# vK-S (1980) figure 7: xi = 0 (equal b), zeta = 0.473, Lambda = 0.105, on a
# reference co-volume B0 and cohesive-energy density E0 = a / b^2. Component 1
# (X = 1) is the more volatile one.
B0, E0, ZETA, LAMBDA = 4.0e-5, 1.0e8, 0.473, 0.105
E1, E2 = E0 * (1 - ZETA), E0 * (1 + ZETA)
A1, A2, B1, B2 = E1 * B0**2, E2 * B0**2, B0, B0
K12 = 1 - 0.5 * (E1 + E2) * (1 - LAMBDA) * B0**2 / np.sqrt(A1 * A2)
TC1, PC1 = 8 * A1 / (27 * R * B1), A1 / (27 * B1**2)

# The first start, at Tr = 0.80: the two liquids' and the vapour's compositions.
TR_START, PR_START, X_START = 0.80, 0.327, (0.312, 0.783, 0.9975)
TR_STOP, TR_STEP = 0.90, 0.0025

OUT = Path(__file__).resolve().parent.parent / "data" / "vdw_three_phase_line.json"


def potentials() -> Callable[..., Any]:
    """Build ``(P, mu_1, mu_2)`` at ``(X, T, V)`` as one numeric function.

    :return: ``f(X, T, V)`` giving ``[P, mu_1, mu_2]`` in Pa and J/mol.
    :rtype: Callable[..., Any]
    """
    X, T, V = sp.symbols("X T V", positive=True)
    a12 = (1 - K12) * sp.sqrt(A1 * A2)
    a = X**2 * A1 + 2 * X * (1 - X) * a12 + (1 - X)**2 * A2
    b = X * B1 + (1 - X) * B2
    A = -R * T * sp.log(V - b) - a / V + R * T * (X * sp.log(X) + (1 - X) * sp.log(1 - X))
    P = -sp.diff(A, V)
    A_X = sp.diff(A, X)
    G = A + P * V
    return sp.lambdify((X, T, V), [P, G + (1 - X) * A_X, G - X * A_X], "numpy")


def b_of(X: np.ndarray) -> np.ndarray:
    """Co-volume ``b(X)`` in m^3/mol."""
    return X * B1 + (1 - X) * B2


def cubic_volumes(X: float, P: float, T: float) -> tuple[float, float]:
    """Smallest and largest real volume roots of the van der Waals cubic.

    :return: ``(V_liquid, V_vapour)`` in m^3/mol.
    :rtype: tuple[float, float]
    """
    a12 = (1 - K12) * np.sqrt(A1 * A2)
    a = X**2 * A1 + 2 * X * (1 - X) * a12 + (1 - X)**2 * A2
    b = X * B1 + (1 - X) * B2
    roots = np.roots([P, -(P * b + R * T), a, -a * b])
    real = sorted(float(r.real) for r in roots if abs(r.imag) < 1e-9 * abs(r) and r.real > b)
    return real[0], real[-1]


def main() -> None:
    """Solve the line and write it out.

    :raises RuntimeError: If the first point does not converge.
    """
    f = potentials()

    def residual(z: np.ndarray, T: float) -> list[float]:
        X = 1 / (1 + np.exp(-z[:3]))
        V = b_of(X) * (1 + np.exp(z[3:6]))
        P = z[6] * PC1
        r = [f(X[i], T, V[i]) for i in range(3)]
        return ([(r[i][0] - P) / PC1 for i in range(3)]
                + [(r[i][k] - r[0][k]) / (R * T) for i in (1, 2) for k in (1, 2)])

    X0 = np.array(X_START)
    T0, P0 = TR_START * TC1, PR_START * PC1
    V0 = [cubic_volumes(X0[0], P0, T0)[0], cubic_volumes(X0[1], P0, T0)[0],
          cubic_volumes(X0[2], P0, T0)[1]]
    z = np.concatenate([np.log(X0 / (1 - X0)), np.log(np.array(V0) / b_of(X0) - 1), [PR_START]])

    points = []
    for Tr in np.arange(TR_START, TR_STOP + 0.5 * TR_STEP, TR_STEP):
        T = float(Tr * TC1)
        z = fsolve(residual, z, args=(T,), xtol=1e-14)
        worst = float(np.max(np.abs(residual(z, T))))
        if worst > 1e-10:
            if not points:
                raise RuntimeError(f"the first point did not converge (residual {worst:.1e})")
            break
        X = 1 / (1 + np.exp(-z[:3]))
        points.append({"T": T, "P": float(z[6] * PC1), "X": [float(x) for x in sorted(X)]})

    OUT.write_text(json.dumps({
        "source": "tests/analytic/vdw_three_phase_line.py",
        "system": {"a1": A1, "b1": B1, "a2": A2, "b2": B2, "k12": float(K12),
                   "Tc1": float(TC1), "Pc1": float(PC1)},
        "points": points}, indent=1))
    print(f"wrote {len(points)} points, Tr {points[0]['T'] / TC1:.4f}-{points[-1]['T'] / TC1:.4f}, to {OUT}")


if __name__ == "__main__":
    main()
