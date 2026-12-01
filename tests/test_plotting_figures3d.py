"""
Free-energy surfaces (``plotting.figures3d``).

Needs neither ``wolframclient`` nor ``matplotlib``: :mod:`plotting.figures3d`
imports no renderer, so every assertion here is made directly on the
renderer-neutral :class:`~plotting.drawing.drawing3d` record.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from model.examples import example
from model.solvers import build_tangents, find_stability
from plotting.figures3d import helmholtz_surface_figure, potential_surface_figure
from plotting.spec import DEFAULTS, Axis, PotentialSpec, Slice, parse


class TestPotentialSurfaceFigure:
    """Individual phase surfaces, the lower hull, and tangent strips."""

    def test_rejects_a_one_axis_spec(self):
        spec = PotentialSpec(potential="G", axes=(DEFAULTS["X"],),
                             value=DEFAULTS["G"],
                             fixed=(Slice("P", 1.0e5), Slice("T", 700.0)))
        with pytest.raises(NotImplementedError):
            potential_surface_figure(spec, example(1))

    def test_rejects_a_one_axis_g_x_spec_too(self):
        # G-X is one axis, not two -- the same NotImplementedError as above,
        # via the public parser rather than a hand-built spec.
        with pytest.raises(NotImplementedError):
            potential_surface_figure(parse("G-X"), example(1))

    def test_rejects_a_potential_other_than_g(self):
        # F-V-X at fixed T is a natural, tangency-valid representation for F
        # (see plotting.spec / model.thermo.representation) -- just not one
        # this function draws, since only G's (X, T)/(X, P) slices reuse the
        # existing 1-D common-tangent construction row by row.
        spec = PotentialSpec(
            potential="F", axes=(Axis("V", 1.0e-6, 1.0e-4), DEFAULTS["X"]),
            value=Axis("F", -1.0e6, 1.0e6, autoscale=True),
            fixed=(Slice("T", 700.0),))
        with pytest.raises(NotImplementedError):
            potential_surface_figure(spec, example(1))

    def test_draws_one_surface_per_phase_plus_the_hull(self):
        sys = example(6)  # three phases
        d = potential_surface_figure(parse("G-X-T"), sys, x_steps=21, y_steps=6)
        assert len(d.surfaces) == len(sys) + 1
        assert {s.key for s in d.surfaces} == set(range(len(sys))) | {"hull"}
        assert sum(1 for s in d.surfaces if s.key == "hull") == 1

    def test_phase_surfaces_are_finite_everywhere(self):
        sys = example(6)
        d = potential_surface_figure(parse("G-X-T"), sys, x_steps=21, y_steps=6)
        for s in d.surfaces:
            if s.key == "hull":
                continue
            assert np.all(np.isfinite(s.Z))

    def test_grid_is_rectangular_and_in_display_units(self):
        sys = example(6)
        d = potential_surface_figure(parse("G-X-T"), sys, x_steps=21, y_steps=6)
        for s in d.surfaces:
            assert s.X.shape == (6, 21) == s.Y.shape == s.Z.shape
            assert s.X.min() >= 0.0 and s.X.max() <= 1.0
            # T axis display unit is K (per-si=1), range matches DEFAULTS["T"]
            assert s.Y.min() >= DEFAULTS["T"].lo and s.Y.max() <= DEFAULTS["T"].hi

    def test_hull_matches_the_lowest_phase_in_a_one_canyon_row(self):
        # High T: every phase in example 6 is above its critical temperature,
        # so each row's hull is a single-phase envelope -- the pointwise
        # minimum over phases -- with no tangent contribution anywhere.
        sys = example(6)
        d = potential_surface_figure(parse("G-X-T"), sys, x_steps=41, y_steps=3)
        row = -1  # highest T sampled
        phase_rows = np.stack([s.Z[row] for s in d.surfaces if s.key != "hull"])
        hull_row = next(s.Z[row] for s in d.surfaces if s.key == "hull")
        assert np.allclose(hull_row, phase_rows.min(axis=0), atol=1.0)

    def test_hull_never_exceeds_any_phase(self):
        sys = example(1)
        d = potential_surface_figure(parse("G-X-T"), sys, x_steps=41, y_steps=9)
        hull = next(s.Z for s in d.surfaces if s.key == "hull")
        for s in d.surfaces:
            if s.key == "hull":
                continue
            assert np.all(hull <= s.Z + 1.0e-3)

    def test_strip_feet_reproduce_the_row_by_row_tangent_construction(self):
        # Example 1 has a self-tangent (miscibility gap) at low T: pick one
        # row inside the surface's sweep and check the strip's feet there
        # against a direct one-row solve, exactly as plotting.figures does
        # for the G-X panel.
        sys = example(1)
        spec = parse("G-X-T")
        T_axis = spec.axes[1] if spec.axes[0].var == "X" else spec.axes[0]
        d = potential_surface_figure(spec, sys, x_steps=41, y_steps=9)
        Y_samples = np.linspace(T_axis.lo, T_axis.hi, 9)
        T = float(Y_samples[0])
        P = spec.fixed[0].value

        tangents = build_tangents(sys, P, T)
        sequence = find_stability(sys, tangents, P, T)
        direct = sequence.tangents()
        if len(direct) == 0:
            pytest.skip("No coexistence at the lowest sampled row for example 1.")
        tangent = direct[0]

        found = False
        for st in d.strips:
            row_idx = int(np.argmin(np.abs(st.Y[:, 0] - T)))
            if abs(st.Y[row_idx, 0] - T) > 1.0e-6:
                continue
            if (np.isclose(st.X[row_idx, 0], tangent.x1, atol=1e-6)
                    and np.isclose(st.X[row_idx, 1], tangent.x2, atol=1e-6)):
                found = True
                break
        assert found

    def test_strips_are_keyed_by_sorted_phase_index_pair(self):
        sys = example(1)
        d = potential_surface_figure(parse("G-X-T"), sys, x_steps=41, y_steps=9)
        for st in d.strips:
            i, j = st.key
            assert i <= j
            assert 0 <= i < len(sys) and 0 <= j < len(sys)

    def test_g_x_p_slice_also_works(self):
        sys = example(6)
        d = potential_surface_figure(parse("G-X-P"), sys, x_steps=21, y_steps=6)
        assert d.y_axis.var == "P"
        assert len(d.surfaces) == len(sys) + 1


def _fvx_spec(T: float = 1000.0) -> PotentialSpec:
    """Build an F-V-X spec at a given temperature.

    ``parse("F-V-X")`` alone fixes T at the midpoint of its default range
    (~2149 K), which is too hot for several of the worked examples to have
    any two-phase gap, or even a volume in the default grid's range, left at
    all; tests that need one pin a lower, physically ordinary temperature
    explicitly instead.
    """
    spec = parse("F-V-X")
    return replace(spec, fixed=(replace(spec.fixed[0], value=T),))


class TestHelmholtzSurfaceFigure:
    """The genuine tangent-plane case: F over (V, X) at fixed T.

    Unlike :class:`TestPotentialSurfaceFigure`, this representation is
    tangency-valid (``parse("F-V-X").tangency`` is True), so the strips this
    function builds are a real bitangent plane, not a stack of independent
    lines. :meth:`test_the_bitangent_plane_identity_holds_at_every_strip_row`
    is the test that actually carries that claim -- see the plotting.figures3d
    module docstring and helmholtz_surface_figure's own docstring for the
    identity it reproduces.
    """

    def test_rejects_a_potential_other_than_f(self):
        with pytest.raises(NotImplementedError):
            helmholtz_surface_figure(parse("G-X-T"), example(1))

    def test_rejects_a_one_axis_spec(self):
        with pytest.raises(NotImplementedError):
            helmholtz_surface_figure(parse("G-X"), example(1))

    def test_rejects_f_against_the_wrong_axes(self):
        # F-T-X is natural for F but not the (V, X) tangency-valid slice.
        spec = PotentialSpec(
            potential="F", axes=(DEFAULTS["T"], DEFAULTS["X"]),
            value=Axis("F", -1.0e6, 1.0e6, autoscale=True),
            fixed=(Slice("V", 2.0e-5),))
        with pytest.raises(NotImplementedError):
            helmholtz_surface_figure(spec, example(1))

    def test_draws_one_surface_per_phase_plus_the_hull(self):
        sys = example(6)
        d = helmholtz_surface_figure(parse("F-V-X"), sys, x_steps=21, v_steps=11, p_steps=6)
        assert len(d.surfaces) == len(sys) + 1
        assert {s.key for s in d.surfaces} == set(range(len(sys))) | {"hull"}

    def test_axes_are_v_then_x_then_f(self):
        d = helmholtz_surface_figure(parse("F-V-X"), example(1),
                                     x_steps=21, v_steps=11, p_steps=6)
        assert d.x_axis.var == "V"
        assert d.y_axis.var == "X"
        assert d.z_axis.var == "F"

    def test_phase_surface_grid_shape(self):
        sys = example(6)
        d = helmholtz_surface_figure(parse("F-V-X"), sys, x_steps=21, v_steps=11, p_steps=6)
        for s in d.surfaces:
            if s.key == "hull":
                assert s.X.shape == (6, 21)  # (p_steps, x_steps)
            else:
                assert s.X.shape == (21, 11)  # (x_steps, v_steps)
            assert s.Y.shape == s.X.shape == s.Z.shape

    def test_a_grid_point_the_pressure_inversion_cannot_reach_is_masked(self):
        # Example 1's Liquid has real (if small) compressibility (component1's
        # volume genuinely varies with P; see the module's own worked check),
        # so its surface should show both reachable and unreachable grid
        # points across the default, deliberately wide V range.
        sys = example(1)
        d = helmholtz_surface_figure(_fvx_spec(1000.0), sys, x_steps=21, v_steps=21, p_steps=6)
        liquid = next(s for s in d.surfaces if s.key != "hull")
        assert np.any(np.isnan(liquid.Z)), "Liquid surface has no holes at all"
        assert np.any(np.isfinite(liquid.Z)), "Liquid surface is entirely holes"

    def test_an_incompressible_phase_surface_is_entirely_holes(self):
        # A documented limitation, not a bug: example 6's phases use the
        # Berman incompressible approximation (v1 = 0), so V(X, T) does not
        # vary with P at all. phase.F's pressure inversion then has no
        # bracket to find except by exact coincidence with the one volume
        # the phase actually takes -- a single point of zero width against
        # any grid -- so the whole surface holes out. This is the same
        # honest-hole policy as any other unreachable grid point; it is
        # asserted here so a future change that papers over it (interpolating
        # across the gap, say) is caught rather than welcomed.
        sys = example(6)
        d = helmholtz_surface_figure(_fvx_spec(1000.0), sys, x_steps=11, v_steps=11, p_steps=4)
        for s in d.surfaces:
            if s.key == "hull":
                continue
            assert np.all(np.isnan(s.Z)), f"{s.label} unexpectedly has a reachable grid point"

    def test_strips_are_keyed_by_sorted_phase_index_pair(self):
        sys = example(1)
        d = helmholtz_surface_figure(_fvx_spec(1000.0), sys, x_steps=41, v_steps=21, p_steps=9)
        assert d.strips, "example 1 has a self-tangent across this sweep"
        for st in d.strips:
            i, j = st.key
            assert i <= j
            assert 0 <= i < len(sys) and 0 <= j < len(sys)

    def test_the_bitangent_plane_identity_holds_at_every_strip_row(self):
        """The load-bearing correctness property, checked against an
        independent, direct re-solve rather than trusted from the figure.

        Two feet of a common tangent at pressure P and slope s, lifted
        through V_i = phase.V(X_i, P, T), must be coplanar:

            F2 == F1 - P*(V2 - V1) + s*(X2 - X1)

        This was proven symbolically (four identities, all zero) before
        ``helmholtz_surface_figure`` was written; this test is the numeric
        regression guard that the implementation actually does what the
        proof says. V, X and F all carry identity display units (per_si=1),
        so the strip's own arrays are directly comparable to SI without
        converting back.
        """
        sys = example(1)  # single self-tangent (miscibility gap) at low T
        spec = _fvx_spec(1000.0)
        T = float(spec.fixed[0].value)
        p_steps = 7
        P_samples = replace(DEFAULTS["P"], n=p_steps).samples()
        d = helmholtz_surface_figure(spec, sys, x_steps=41, v_steps=21, p_steps=p_steps,
                                     tilt=False)
        assert d.strips, "example 1 has a self-tangent across the default pressure sweep"

        checked = 0
        for row_idx, P in enumerate(P_samples):
            P = float(P)
            try:
                tangents = build_tangents(sys, P, T)
                sequence = find_stability(sys, tangents, P, T)
            except ValueError:
                continue
            direct = sequence.tangents()
            if not direct:
                continue
            tangent = direct[0]
            X1, X2 = float(tangent.x1), float(tangent.x2)
            slope = float(tangent.slope())

            # Rows are matched by their feet, not their index: the figure
            # refines its pressure sweep across the coexistence band, so its
            # rows are not the coarse samples re-solved here. A regular
            # solution's feet barely move with pressure, so the volume -- which
            # does -- is matched too.
            V1_direct = float(tangent.ph1.V(X1, P, T))
            for st in d.strips:
                for r in range(st.X.shape[0]):
                    if not (np.isclose(st.Y[r, 0], X1, atol=1e-6)
                            and np.isclose(st.Y[r, 1], X2, atol=1e-6)
                            and np.isclose(st.X[r, 0], V1_direct, rtol=1e-9, atol=0.0)):
                        continue
                    V1, V2 = float(st.X[r, 0]), float(st.X[r, 1])
                    F1, F2 = float(st.Z[r, 0]), float(st.Z[r, 1])
                    predicted_F2 = F1 - P * (V2 - V1) + slope * (X2 - X1)
                    assert F2 == pytest.approx(predicted_F2, rel=1e-6, abs=1.0)
                    checked += 1
        assert checked > 0, "no strip row lined up with an independently-solved row"

    def test_hull_is_finite_everywhere(self):
        # Unlike a phase's own surface, the hull's grid is (p_steps, x_steps)
        # -- a different parametrisation of the same space, not comparable
        # cell-by-cell to a phase surface's (x_steps, v_steps) grid -- but at
        # every (pressure, composition) sampled, some phase is always
        # stable, so the hull itself must never hole out.
        sys = example(1)
        d = helmholtz_surface_figure(parse("F-V-X"), sys, x_steps=41, v_steps=21, p_steps=7)
        hull = next(s for s in d.surfaces if s.key == "hull")
        assert np.all(np.isfinite(hull.Z))

    def test_custom_pressure_range_is_honoured(self):
        sys = example(1)
        spec = _fvx_spec(1000.0)
        d_default = helmholtz_surface_figure(spec, sys, x_steps=21, v_steps=11, p_steps=5)
        d_narrow = helmholtz_surface_figure(
            spec, sys, P_range=(1.0e8, 2.0e8), x_steps=21, v_steps=11, p_steps=5)
        hull_default = next(s for s in d_default.surfaces if s.key == "hull")
        hull_narrow = next(s for s in d_narrow.surfaces if s.key == "hull")
        assert np.all(np.isfinite(hull_default.X)) and np.all(np.isfinite(hull_narrow.X))
        assert not np.allclose(hull_default.X, hull_narrow.X)


class TestTilt:
    """The affine tilt changes slope only: curvature and phase order survive it."""

    def _pair(self):
        sys = example(1)
        kw = dict(x_steps=41, y_steps=9)
        return (potential_surface_figure(parse("G-X-T"), sys, tilt=False, **kw),
                potential_surface_figure(parse("G-X-T"), sys, **kw))

    def test_the_difference_is_one_plane_shared_by_every_mesh(self):
        flat, tilted = self._pair()
        shifts = [f.Z - t.Z for f, t in zip(flat.surfaces, tilted.surfaces)]
        X, Y = flat.surfaces[0].X, flat.surfaces[0].Y
        A = np.column_stack([np.ones(X.size), X.ravel(), Y.ravel()])
        coeffs, *_ = np.linalg.lstsq(A, shifts[0].ravel(), rcond=None)
        for shift in shifts:
            finite = np.isfinite(shift)
            assert shift[finite] == pytest.approx((A @ coeffs).reshape(X.shape)[finite],
                                                  rel=1e-9, abs=1e-6)

    def test_second_differences_are_unchanged(self):
        flat, tilted = self._pair()
        for f, t in zip(flat.surfaces, tilted.surfaces):
            d2_flat = np.diff(f.Z, n=2, axis=1)
            d2_tilt = np.diff(t.Z, n=2, axis=1)
            finite = np.isfinite(d2_flat)
            assert d2_tilt[finite] == pytest.approx(d2_flat[finite], rel=1e-9, abs=1e-6)

    def test_the_potential_axis_says_a_plane_was_removed(self):
        _, tilted = self._pair()
        assert tilted.z_axis.label == "G - plane (J/mol)"
        assert tilted.z_axis.autoscale


class TestGapRefinement:
    """The F-V-X pressure sweep is refined across the band that holds a coexistence."""

    def test_the_tie_line_family_gets_a_full_sweep_of_its_own(self):
        sys = example(11)
        spec = replace(parse("F-V-X"), fixed=(Slice("T", 150.0),))
        p_steps = 21
        d = helmholtz_surface_figure(spec, sys, P_range=(1.0e5, 1.0e7), x_steps=21,
                                     v_steps=5, p_steps=p_steps, tilt=False)
        hull = next(s for s in d.surfaces if s.key == "hull")
        coarse = helmholtz_surface_figure(spec, sys, P_range=(1.0e5, 1.0e7), x_steps=21,
                                          v_steps=5, p_steps=p_steps // 4, tilt=False)
        assert p_steps < hull.X.shape[0] <= 2 * p_steps
        # The refined band is bracketed by one coarse step each side of the
        # gap, so not every refined row lands in it -- but most do.
        assert sum(st.X.shape[0] for st in d.strips) >= p_steps // 2
        assert (sum(st.X.shape[0] for st in d.strips)
                > sum(st.X.shape[0] for st in coarse.strips))

    def test_no_coexistence_means_no_second_sweep(self):
        sys = example(11)
        spec = replace(parse("F-V-X"), fixed=(Slice("T", 215.0),))  # supercritical
        d = helmholtz_surface_figure(spec, sys, P_range=(1.0e5, 1.0e7), x_steps=11,
                                     v_steps=5, p_steps=9, tilt=False)
        assert not d.strips
        assert next(s for s in d.surfaces if s.key == "hull").X.shape[0] == 9
