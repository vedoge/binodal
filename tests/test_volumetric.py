"""
The volumetric route to the Helmholtz energy (``model.thermo.volumetric``).

Three things are worth testing here, and they are the three claims the module
makes. First, that it really is the Helmholtz energy: ``-(dF/dV)`` must return
the pressure that produced it, which is the defining property of the transform
and the one a wrong mixing weight or a sign error would break. Second, that it
agrees with :meth:`~model.thermo.phase.phase.phase.F` wherever ``phase.F`` is
itself reliable -- above the critical temperature, where the phase has one
volume per pressure -- since the two routes compute the same quantity and may
differ only by the reference term. Third, that the equal-area construction
reproduces an independently computed Maxwell pressure.

The third check uses ``phase_symmetric`` at ``X = 1``, which collapses the
mixture onto a single van der Waals endmember, so the answer can be compared
against the pure-fluid construction ported from
``exploration/wolfram_convexity_surface.py`` -- see
:func:`tests.test_volume_roots._maxwell_pressure`, which is deliberately
independent code.
"""

from __future__ import annotations

import numpy as np
import pytest

from model.thermo.volumetric import helmholtz_volumetric, maxwell_pressure
from tests.conftest import d1
from tests.test_volume_roots import _maxwell_pressure

T_SUB = 100.0
P_SUB = 5.0e5
T_SUPER = 400.0
P_SUPER = 1.0e5
X_TEST = 0.4


class TestHelmholtzVolumetricIsTheHelmholtzEnergy:
    """``-(dF/dV)_{T,X}`` returns the pressure the transform was built on."""

    def test_minus_dF_dV_is_the_pressure_above_tc(self, phase_regular):
        V = float(phase_regular.V(X_TEST, P_SUPER, T_SUPER))

        def F(v: float) -> float:
            return float(helmholtz_volumetric(
                phase_regular, T_SUPER, v, X_TEST, V_ref=V)[0])

        dF_dV = d1(F, V, step=1.0e-4 * V)
        P = float(phase_regular.P_at_V(X_TEST, V, T_SUPER))
        assert -dF_dV == pytest.approx(P, rel=1.0e-6)

    def test_minus_dF_dV_is_the_pressure_on_the_liquid_branch(self,
                                                              phase_symmetric):
        """The sub-critical case the module exists for.

        Differentiated to a looser tolerance than the supercritical case
        above. A liquid branch is stiff -- ``dP/dV`` runs to ~1e10 Pa per
        m³/mol here -- so the bracketed inversion behind each sample is
        amplified by ten orders of magnitude in the difference quotient, and
        asking for more than about six figures is asking to measure that
        inversion's own residual rather than the derivative.
        """
        V = float(phase_symmetric.V(X_TEST, P_SUB, T_SUB, branch="liquid"))

        def F(v: float) -> float:
            return float(helmholtz_volumetric(
                phase_symmetric, T_SUB, v, X_TEST,
                V_ref=V, branch="liquid")[0])

        dF_dV = d1(F, V, step=1.0e-6 * V, rtol=1.0e-5, atol=1.0e-2)
        P = float(phase_symmetric.P_at_V(X_TEST, V, T_SUB, branch="liquid"))
        assert -dF_dV == pytest.approx(P, rel=1.0e-4)


class TestAgreementWithPhaseF:
    """Above Tc, where ``phase.F`` is reliable, the two routes must agree."""

    def test_differences_match_phase_F_differences(self, phase_regular):
        V_ref = float(phase_regular.V(X_TEST, P_SUPER, T_SUPER))
        V = 0.5 * V_ref

        volumetric = float(helmholtz_volumetric(
            phase_regular, T_SUPER, V, X_TEST, V_ref=V_ref)[0])
        direct = (float(phase_regular.F(T_SUPER, V, X_TEST))
                  - float(phase_regular.F(T_SUPER, V_ref, X_TEST)))

        assert volumetric == pytest.approx(direct, rel=1.0e-6)

    def test_the_reference_volume_is_the_zero(self, phase_regular):
        V_ref = float(phase_regular.V(X_TEST, P_SUPER, T_SUPER))
        value = float(helmholtz_volumetric(
            phase_regular, T_SUPER, V_ref, X_TEST, V_ref=V_ref)[0])
        assert value == pytest.approx(0.0, abs=1.0e-9)


class TestArrayHandling:
    """Volumes come back shaped as they went in, measured from one reference."""

    def test_an_array_of_volumes_is_evaluated_elementwise(self, phase_regular):
        V_ref = float(phase_regular.V(X_TEST, P_SUPER, T_SUPER))
        volumes = np.array([0.6 * V_ref, 0.8 * V_ref, V_ref])

        together = helmholtz_volumetric(
            phase_regular, T_SUPER, volumes, X_TEST, V_ref=V_ref)
        assert together.shape == volumes.shape

        for V, expected in zip(volumes, together):
            one = helmholtz_volumetric(
                phase_regular, T_SUPER, float(V), X_TEST, V_ref=V_ref)[0]
            assert float(one) == pytest.approx(float(expected))

    def test_energy_rises_as_the_phase_is_compressed(self, phase_regular):
        """Compressing against a positive pressure costs Helmholtz energy."""
        V_ref = float(phase_regular.V(X_TEST, P_SUPER, T_SUPER))
        volumes = np.array([0.5 * V_ref, 0.75 * V_ref, V_ref])
        values = helmholtz_volumetric(
            phase_regular, T_SUPER, volumes, X_TEST, V_ref=V_ref)
        assert np.all(np.diff(values) < 0.0)


class TestMaxwellPressure:
    """The equal-area construction, against an independent implementation."""

    def test_matches_the_pure_fluid_construction(self, phase_symmetric, vdw_a):
        """At X = 1 the mixture is one van der Waals endmember.

        ``phase_symmetric`` is built from ``comp_a`` on both sides, whose
        equation of state is ``vdw_a``, so the fixed-composition coexistence
        pressure must be that fluid's own Maxwell pressure.
        """
        reference = _maxwell_pressure(vdw_a, T_SUB)

        V_liq = float(phase_symmetric.V(1.0, P_SUB, T_SUB, branch="liquid"))
        V_vap = float(phase_symmetric.V(1.0, P_SUB, T_SUB, branch="vapour"))
        found = maxwell_pressure(phase_symmetric, T_SUB, 1.0,
                                 (0.5 * V_liq, 2.0 * V_vap))

        assert found is not None
        assert float(found) == pytest.approx(reference, rel=1.0e-6)

    def test_it_is_where_the_stable_branch_changes_over(self, phase_symmetric,
                                                        vdw_a):
        """The coexistence pressure is where the stable branch flips.

        Ties this module's equal-area solve to the ``"stable"`` selection in
        :func:`model.thermo.eos.eos._select_branch`, which decides the same
        question by a different route -- comparing the two roots' Gibbs
        energies at one pressure, rather than solving for the pressure at
        which they are equal. The two must name the same crossing point.
        """
        V_liq = float(phase_symmetric.V(1.0, P_SUB, T_SUB, branch="liquid"))
        V_vap = float(phase_symmetric.V(1.0, P_SUB, T_SUB, branch="vapour"))
        P_sat = maxwell_pressure(phase_symmetric, T_SUB, 1.0,
                                 (0.5 * V_liq, 2.0 * V_vap))
        assert P_sat is not None

        below = float(vdw_a.V(0.99 * P_sat, T_SUB, branch="stable"))
        above = float(vdw_a.V(1.01 * P_sat, T_SUB, branch="stable"))

        assert below == pytest.approx(
            float(vdw_a.volume_roots(0.99 * P_sat, T_SUB)[-1]))
        assert above == pytest.approx(
            float(vdw_a.volume_roots(1.01 * P_sat, T_SUB)[0]))

    def test_no_coexistence_above_tc(self, phase_symmetric):
        V = float(phase_symmetric.V(X_TEST, P_SUPER, T_SUPER))
        assert maxwell_pressure(phase_symmetric, T_SUPER, X_TEST,
                                (0.1 * V, 10.0 * V)) is None

    def test_a_malformed_bracket_is_rejected(self, phase_symmetric):
        with pytest.raises(ValueError, match="ascending"):
            maxwell_pressure(phase_symmetric, T_SUB, 1.0, (1.0e-3, 1.0e-5))
