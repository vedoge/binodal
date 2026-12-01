from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, ClassVar, Optional

import numpy as np
from scipy.constants import R, bar

from model.thermo.component import endmember
from model.thermo.eos import BermanVolume
from model.thermo.eos.van_der_waals import VanDerWaals
from model.thermo.excess import LinearExcess
from model.thermo.heat_capacity import BermanBrown, HaasFisher
from model.thermo.phase import binary_phase, vdw_one_fluid_phase
from model.thermo.system import binary_system

type num = np.number[Any]

# ---------------------------------------------------------------------------
# The ten worked examples of the Java BinaryApplet
# ---------------------------------------------------------------------------
#
# Ported from `Component.getPredefinedComponent`, `Phase.getPredefinedPhase`
# and `BinaryApplet.setMessage` of the applet (Nizar Almoussa under Paul
# Asimow, Caltech, 2008).
#
# Two conventions differ between the two codebases and are reconciled here
# rather than at the call site:
#
# * Units. The applet works in bar and J/bar throughout; this project works in
#   SI. The tables below keep the published Berman-style numbers verbatim, and
#   `BermanVolume.from_berman_units` performs the conversion, so the literals
#   can be diffed against the Java source line for line.
#
# * Which endmember the composition axis measures. The applet writes
#   `G(x) = g01*(1-x) + g02*x + ...`, so its `x` is the mole fraction of the
#   *second* component, while `binary_phase` measures X of the *first*. The
#   components are therefore swapped on the way in -- `component1` below is the
#   applet's `c2` -- which makes the Python X and the applet's x the same
#   number, and the resulting G-x curves directly comparable.
#
# The reference state is the applet's: 1 bar and 298.15 K.

REFERENCE_P = 1.0e5
"""Reference pressure of every example, in Pa (the applet's Pr = 1 bar)."""

REFERENCE_T = 298.15
"""Reference temperature of every example, in K (the applet's Tr)."""


@dataclass(frozen=True)
class ComponentSpec:
    """Berman-style parameters of one endmember, in the applet's units.

    :ivar H0: Reference-state enthalpy in J/mol.
    :ivar S0: Reference-state entropy in J/(mol K).
    :ivar k: Heat-capacity coefficients (k0, k1, k2, k3) of
             Cp = k0 + k1*T^-0.5 + k2*T^-2 + k3*T^-3, in J/(mol K).
    :ivar v: Volume coefficients (V0, v1, v2, v3, v4) of
             V = V0*(1 + v1*dP + v2*dP^2 + v3*dT + v4*dT^2), with V0 in J/bar,
             v1 in bar^-1, v2 in bar^-2, v3 in K^-1 and v4 in K^-2.
    """

    H0: float
    S0: float
    k: tuple[float, float, float, float]
    v: tuple[float, float, float, float, float]

    def build(self) -> endmember:
        """Assemble the endmember this specification describes.

        :return: The endmember, with its parameters converted to SI.
        :rtype: endmember
        """
        return endmember(
            BermanVolume.from_berman_units(*self.v, P0=REFERENCE_P / bar,
                                           T0=REFERENCE_T),
            BermanBrown(*self.k),
            np.array([REFERENCE_P, REFERENCE_T, self.H0, self.S0]),
        )


@dataclass(frozen=True)
class PhaseSpec:
    """One regular binary solution of an example.

    :ivar name: The phase name the applet displays.
    :ivar w: Symmetric interaction parameter at :data:`REFERENCE_P`, in J/mol.
    :ivar c1: The applet's first component, at x = 0.
    :ivar c2: The applet's second component, at x = 1.
    :ivar dw_dP: Pressure derivative of ``w`` in J/bar, the applet's volume
        unit; the excess volume at x = 1/2 is a quarter of it. The applet has
        no such term, so it defaults to zero. Either way the phase gets a
        :class:`LinearExcess` anchored at :data:`REFERENCE_P`.
    """

    energy_scale: ClassVar[str] = "berman"
    """Which absolute energy origin the built phase's Gibbs energy is measured
    from; see :func:`can_share_a_system`."""

    name: str
    w: float
    c1: ComponentSpec
    c2: ComponentSpec
    dw_dP: float = 0.0

    def build(self) -> binary_phase:
        """Assemble the phase this specification describes.

        The components are swapped so that the resulting phase measures X from
        the applet's `c2`, matching the applet's own composition axis.

        :return: The phase, with SI parameters.
        :rtype: binary_phase
        """
        excess = LinearExcess(self.w, self.dw_dP / bar, REFERENCE_P)
        return binary_phase(self.c2.build(), self.c1.build(), excess, name=self.name)


@dataclass(frozen=True)
class OneFluidPhaseSpec:
    """One van der Waals one-fluid binary mixture, in SI.

    Unlike :class:`PhaseSpec`, which carries the applet's Berman-style
    endmember tables, this phase is fixed entirely by the two endmembers' van
    der Waals constants and one binary interaction parameter; see
    :class:`~model.thermo.phase.vdw_one_fluid_phase.vdw_one_fluid_phase`.

    :ivar name: The phase name the applet displays.
    :ivar a1: Attraction parameter of component 1 (X = 1), in Pa m^6/mol^2.
    :ivar b1: Excluded volume of component 1, in m^3/mol.
    :ivar a2: Attraction parameter of component 2 (X = 0), in Pa m^6/mol^2.
    :ivar b2: Excluded volume of component 2, in m^3/mol.
    :ivar k12: Binary interaction parameter of ``a12 = (1 - k12) sqrt(a1 a2)``,
        dimensionless.
    :ivar root: Which volume root the phase's potentials are evaluated on;
        see :attr:`~model.thermo.phase.vdw_one_fluid_phase.vdw_one_fluid_phase.root`.
        Defaults to "stable", the one choice under which a single phase
        describes liquid, vapour and their coexistence.
    """

    energy_scale: ClassVar[str] = "vdw_one_fluid"
    """Which absolute energy origin the built phase's Gibbs energy is measured
    from; see :func:`can_share_a_system`. Shared by every one-fluid phase,
    whatever its a and b: its zero is the translational ideal-gas reference
    fixed by ``kq_over_NA``, which is the same for all of them."""

    name: str
    a1: float
    b1: float
    a2: float
    b2: float
    k12: float
    root: str = "stable"

    @staticmethod
    def _endmember(a: float, b: float) -> endmember:
        """Wrap one set of van der Waals constants as an endmember.

        :class:`~model.thermo.phase.vdw_one_fluid_phase.vdw_one_fluid_phase`
        reads only the equation of state; its free energy fixes the heat
        capacity and absolute energy scale by itself. The heat-capacity model
        and reference state given here are therefore never consulted, and are
        chosen only to agree with that free energy rather than contradict it:
        the monatomic ideal-gas ``Cp = 5R/2`` its ``Cv = 3R/2`` implies, and a
        zero reference enthalpy and entropy.

        :param a: Attraction parameter, in Pa m^6/mol^2.
        :type a: float
        :param b: Excluded volume, in m^3/mol.
        :type b: float
        :return: The endmember.
        :rtype: endmember
        """
        return endmember(VanDerWaals(a, b), HaasFisher(2.5 * R, 0.0, 0.0, 0.0),
                         np.array([REFERENCE_P, REFERENCE_T, 0.0, 0.0]))

    def build(self) -> vdw_one_fluid_phase:
        """Assemble the phase this specification describes.

        :return: The phase, with X the mole fraction of component 1.
        :rtype: vdw_one_fluid_phase
        """
        return vdw_one_fluid_phase(self._endmember(self.a1, self.b1),
                                   self._endmember(self.a2, self.b2),
                                   k12=self.k12, name=self.name, root=self.root)


type ExampleKey = int | str
"""The key of a predefined example: an integer for a numbered example, or a
string such as ``"1a"`` for a variant of one."""

type AnyPhaseSpec = PhaseSpec | OneFluidPhaseSpec
"""Any phase specification an :class:`Example` can hold. Each exposes a
``name`` and a ``build()`` returning a :class:`~model.thermo.phase.phase.phase`."""


def can_share_a_system(phases: tuple[AnyPhaseSpec, ...]) -> bool:
    """Decide whether these phases may be compared in one common-tangent system.

    A common tangent between two Gibbs curves is only meaningful if both are
    measured from the same absolute energy and entropy origin. Every
    :class:`PhaseSpec` is anchored to Berman reference data (H0, S0 at
    :data:`REFERENCE_P`, :data:`REFERENCE_T`); a :class:`OneFluidPhaseSpec`
    instead sits on the private scale its ``kq_over_NA`` constant fixes (see
    :class:`~model.thermo.phase.vdw_one_fluid_phase.vdw_one_fluid_phase`).
    The applet's phase editor calls this before building a user-assembled
    system, so the rule lives here, with the physics, not in ``app/``.

    Each specification class declares its scale as ``energy_scale``; phases
    may share a system exactly when they all declare the same one. An empty
    or single-phase tuple is trivially compatible.

    :param phases: The phase specifications the user wants in one system.
    :type phases: tuple[AnyPhaseSpec, ...]
    :return: True if every pair of phases shares an energy scale.
    :rtype: bool
    """
    return len({type(p).energy_scale for p in phases}) <= 1


@dataclass(frozen=True)
class Example:
    """One worked example: the applet's ten, and those added since.

    :ivar number: The example's key in :data:`EXAMPLES`, or None for a system
        the user assembled in the applet's phase editor.
    :ivar description: The text the applet shows in its message panel.
    :ivar phases: The phases of the example, in the applet's order.
    :ivar T_range: The (T_min, T_max) window in K the example is meant to be
        viewed over, or None for the applet's own default window.
    :ivar P_range: The (P_min, P_max) window in Pa, likewise.
    :ivar state: The (P, T) state point, in Pa and K, the example opens at,
        or None for the middle of its window. Worth naming wherever the
        middle misses the physics: a window's linear midpoint in P can sit
        above every critical pressure of a fluid mixture, leaving the T-X
        section with nothing to show.
    """

    number: Optional[ExampleKey]
    description: str
    phases: tuple[AnyPhaseSpec, ...]
    T_range: Optional[tuple[float, float]] = None
    P_range: Optional[tuple[float, float]] = None
    state: Optional[tuple[float, float]] = None

    def build(self) -> binary_system:
        """Assemble the system this example describes.

        :return: A system holding every phase of the example, in applet order.
        :rtype: binary_system
        :raises ValueError: If the phases do not share an energy scale (see
            :func:`can_share_a_system`), or a range is empty or non-positive.
        """
        if not can_share_a_system(self.phases):
            scales = sorted({type(p).energy_scale for p in self.phases})
            raise ValueError(
                "These phases measure Gibbs energy from different absolute "
                f"origins ({', '.join(scales)}), so no common tangent between "
                "them is meaningful.")
        for label, span in (("T", self.T_range), ("P", self.P_range)):
            if span is not None and not 0.0 < span[0] < span[1]:
                raise ValueError(
                    f"The {label} range must be positive and ascending; got {span}.")
        return binary_system(*(p.build() for p in self.phases))

EXAMPLES: dict[ExampleKey, Example] = {
    1: Example(
        number=1,
        description=(
            "A single phase with a positive enthalpy of mixing. This system contains a "
            "miscibility gap at low temperature that terminates at a critical point."),
        phases=(
            PhaseSpec(
                name="Liquid",
                w=35000.0,
                c1=ComponentSpec(
                    H0=-500000.0,
                    S0=20.0,
                    k=(70.0, -300.0, -600000.0, 5000000.0),
                    v=(1.0, -1e-06, 2e-11, 0.00025, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-550000.0,
                    S0=18.0,
                    k=(60.0, -300.0, -600000.0, 5000000.0),
                    v=(1.5, -8e-07, 1.5e-11, 0.00025, 0.0),
                ),
            ),
        ),
    ),
    "1a": Example(
        number="1a",
        description=(
            "Example 1 with a pressure-dependent interaction parameter, "
            "W(P) = 35000 J/mol + 0.5 J/bar * (P - 1 bar). Not one of the Java "
            "applet's examples. The critical temperature Tc = W(P)/(2R) now "
            "rises by 0.5/(2R) = 0.030 K/bar, so the critical line is no longer "
            "vertical: it tilts from 2105 K at 1 bar to about 2706 K at 20 kbar. "
            "The positive dW/dP is a positive excess volume, so pressure favours "
            "unmixing. At a fixed T between those limits the P-X section shows "
            "the gap closing at a critical point."),
        phases=(
            PhaseSpec(
                name="Liquid",
                w=35000.0,
                c1=ComponentSpec(
                    H0=-500000.0,
                    S0=20.0,
                    k=(70.0, -300.0, -600000.0, 5000000.0),
                    v=(1.0, -1e-06, 2e-11, 0.00025, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-550000.0,
                    S0=18.0,
                    k=(60.0, -300.0, -600000.0, 5000000.0),
                    v=(1.5, -8e-07, 1.5e-11, 0.00025, 0.0),
                ),
                dw_dP=0.5,
            ),
        ),
    ),
    2: Example(
        number=2,
        description=(
            "Two phases with continuous nearly ideal solution across the binary. This "
            "generates a simple two-phase loop between the degenerate coincidences "
            "where the two pure substances change phase."),
        phases=(
            PhaseSpec(
                name="Liquid",
                w=4000.0,
                c1=ComponentSpec(
                    H0=-585670.0,
                    S0=20.5298,
                    k=(69.4245, -296.2, -621200.0, 5840000.0),
                    v=(0.78475, -9.7336e-07, 1.65939e-11, 0.000138821, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-908770.0,
                    S0=37.8324,
                    k=(90.1616, -374.7, -2455400.0, 280070000.0),
                    v=(3.3, -7.026e-06, 6.69145e-11, 0.0, 0.0),
                ),
            ),
            PhaseSpec(
                name="Olivine",
                w=-10000.0,
                c1=ComponentSpec(
                    H0=-605000.0,
                    S0=19.0,
                    k=(64.0, -296.2, -620000.0, 5840000.0),
                    v=(0.35533, -2.91e-07, 0.0, 1.0464e-05, 8.8633e-09),
                ),
                c2=ComponentSpec(
                    H0=-910000.0,
                    S0=44.0,
                    k=(79.5467, -667.1, 0.0, -38746000.0),
                    v=(1.35533, -7.91e-07, 1.351e-12, 2.9464e-05, 8.8633e-09),
                ),
            ),
        ),
    ),
    3: Example(
        number=3,
        description=(
            "Two phases with a coincidence or azeotrope point. Here liquid has a more "
            "negative enthalpy of mixing than solid, which gives a T minimum at the "
            "coincidence. The P-T panel shows two degenerate coincidences plus the "
            "binary coincidence."),
        phases=(
            PhaseSpec(
                name="Liquid",
                w=-47000.0,
                c1=ComponentSpec(
                    H0=-585670.0,
                    S0=20.5298,
                    k=(69.4245, -296.2, -621200.0, 5840000.0),
                    v=(0.78475, -9.7336e-07, 1.65939e-11, 0.000138821, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-908770.0,
                    S0=37.8324,
                    k=(90.1616, -374.7, -2455400.0, 280070000.0),
                    v=(3.3, -7.026e-06, 6.69145e-11, 0.0, 0.0),
                ),
            ),
            PhaseSpec(
                name="Olivine",
                w=-10000.0,
                c1=ComponentSpec(
                    H0=-605000.0,
                    S0=19.0,
                    k=(64.0, -296.2, -620000.0, 5840000.0),
                    v=(0.35533, -2.91e-07, 0.0, 1.0464e-05, 8.8633e-09),
                ),
                c2=ComponentSpec(
                    H0=-910000.0,
                    S0=44.0,
                    k=(79.5467, -667.1, 0.0, -38746000.0),
                    v=(1.35533, -7.91e-07, 1.351e-12, 2.9464e-05, 8.8633e-09),
                ),
            ),
        ),
    ),
    4: Example(
        number=4,
        description=(
            "Two phases with a coincidence or azeotrope point. Here liquid has a more "
            "positive enthalpy of mixing than solid, which gives a T maximum at the "
            "coincidence. The P-T panel shows two degenerate coincidences plus the "
            "binary coincidence."),
        phases=(
            PhaseSpec(
                name="Liquid",
                w=0.0,
                c1=ComponentSpec(
                    H0=-585670.0,
                    S0=20.5298,
                    k=(69.4245, -296.2, -621200.0, 5840000.0),
                    v=(0.78475, -9.7336e-07, 1.65939e-11, 0.000138821, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-908770.0,
                    S0=37.8324,
                    k=(90.1616, -374.7, -2455400.0, 280070000.0),
                    v=(3.3, -7.026e-06, 6.69145e-11, 0.0, 0.0),
                ),
            ),
            PhaseSpec(
                name="Olivine",
                w=-70000.0,
                c1=ComponentSpec(
                    H0=-605000.0,
                    S0=19.0,
                    k=(64.0, -296.2, -620000.0, 5840000.0),
                    v=(0.35533, -2.91e-07, 0.0, 1.0464e-05, 8.8633e-09),
                ),
                c2=ComponentSpec(
                    H0=-910000.0,
                    S0=44.0,
                    k=(79.5467, -667.1, 0.0, -38746000.0),
                    v=(1.35533, -7.91e-07, 1.351e-12, 2.9464e-05, 8.8633e-09),
                ),
            ),
        ),
    ),
    5: Example(
        number=5,
        description=(
            "Two phases with a coincidence and a miscibility gap. The interaction of "
            "these features generates a three-phase univariant line along which there "
            "is a critical end point where the critical line becomes metastable and a "
            "singular point where the coincidence becomes metastable."),
        phases=(
            PhaseSpec(
                name="Liquid",
                w=0.0,
                c1=ComponentSpec(
                    H0=-585670.0,
                    S0=20.5298,
                    k=(69.4245, -296.2, -621200.0, 5840000.0),
                    v=(0.78475, -9.7336e-07, 1.65939e-11, 0.000138821, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-908770.0,
                    S0=37.8324,
                    k=(90.1616, -374.7, -2455400.0, 280070000.0),
                    v=(3.3, -7.026e-06, 6.69145e-11, 0.0, 0.0),
                ),
            ),
            PhaseSpec(
                name="Olivine",
                w=30000.0,
                c1=ComponentSpec(
                    H0=-605000.0,
                    S0=19.0,
                    k=(64.0, -296.2, -620000.0, 5840000.0),
                    v=(0.35533, -2.91e-07, 0.0, 1.0464e-05, 8.8633e-09),
                ),
                c2=ComponentSpec(
                    H0=-910000.0,
                    S0=44.0,
                    k=(79.5467, -667.1, 0.0, -38746000.0),
                    v=(1.35533, -7.91e-07, 1.351e-12, 2.9464e-05, 8.8633e-09),
                ),
            ),
        ),
    ),
    6: Example(
        number=6,
        description=(
            "Three phases (two solids and a liquid), with a eutectic-type three-phase "
            "univariant reaction."),
        phases=(
            PhaseSpec(
                name="A",
                w=-4800000.0,
                c1=ComponentSpec(
                    H0=-600000.0,
                    S0=22.0,
                    k=(80.0, 0.0, 0.0, 0.0),
                    v=(1.45, 0.0, 0.0, 3e-05, 0.0),
                ),
                c2=ComponentSpec(
                    H0=4000000.0,
                    S0=28.0,
                    k=(80.0, 0.0, 0.0, 0.0),
                    v=(1.5, 0.0, 0.0, 3e-05, 0.0),
                ),
            ),
            PhaseSpec(
                name="B",
                w=-5800000.0,
                c1=ComponentSpec(
                    H0=5000000.0,
                    S0=25.0,
                    k=(84.0, 0.0, 0.0, 0.0),
                    v=(2.0, 0.0, 0.0, 2e-05, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-650000.0,
                    S0=25.0,
                    k=(84.0, 0.0, 0.0, 0.0),
                    v=(2.0, 0.0, 0.0, 2e-05, 0.0),
                ),
            ),
            PhaseSpec(
                name="Liquid",
                w=-150000.0,
                c1=ComponentSpec(
                    H0=-570000.0,
                    S0=27.0,
                    k=(100.0, 0.0, 0.0, 0.0),
                    v=(3.0, 0.0, 0.0, 0.00022, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-570000.0,
                    S0=32.0,
                    k=(95.0, 0.0, 0.0, 0.0),
                    v=(2.69, 0.0, 0.0, 0.0001, 0.0),
                ),
            ),
        ),
    ),
    7: Example(
        number=7,
        description=(
            "Three phases (two solids and a liquid). The three phase univariant changes "
            "from peritectic to eutectic at a singular point, where also a coincidence "
            "(congruent melting point on one phase) changes from stable to metastable."),
        phases=(
            PhaseSpec(
                name="A",
                w=-4800000.0,
                c1=ComponentSpec(
                    H0=-600000.0,
                    S0=22.0,
                    k=(80.0, 0.0, 0.0, 0.0),
                    v=(1.45, 0.0, 0.0, 3e-05, 0.0),
                ),
                c2=ComponentSpec(
                    H0=4000000.0,
                    S0=28.0,
                    k=(80.0, 0.0, 0.0, 0.0),
                    v=(1.5, 0.0, 0.0, 3e-05, 0.0),
                ),
            ),
            PhaseSpec(
                name="B",
                w=-23000000.0,
                c1=ComponentSpec(
                    H0=5100000.0,
                    S0=25.0,
                    k=(84.0, 0.0, 0.0, 0.0),
                    v=(0.5, 0.0, 0.0, 2e-05, 0.0),
                ),
                c2=ComponentSpec(
                    H0=5100000.0,
                    S0=25.0,
                    k=(84.0, 0.0, 0.0, 0.0),
                    v=(4.0, 0.0, 0.0, 2e-05, 0.0),
                ),
            ),
            PhaseSpec(
                name="Liquid",
                w=-150000.0,
                c1=ComponentSpec(
                    H0=-570000.0,
                    S0=27.0,
                    k=(100.0, 0.0, 0.0, 0.0),
                    v=(6.0, 0.0, 0.0, 0.00032, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-620000.0,
                    S0=32.0,
                    k=(95.0, 0.0, 0.0, 0.0),
                    v=(1.0, 0.0, 0.0, 0.0001, 0.0),
                ),
            ),
        ),
    ),
    8: Example(
        number=8,
        description=(
            "Four phases with an invariant point where four three-phase univariant "
            "reactions meet. The appearance of the T-X and P-X panels near the "
            "invariant point depends on its orientation. Here the T-X panel is Region I "
            "and the P-X panel is Region III (see the notes)."),
        phases=(
            PhaseSpec(
                name="A",
                w=-4500000.0,
                c1=ComponentSpec(
                    H0=-581500.0,
                    S0=26.951,
                    k=(61.11, -296.2, -621200.0, 5840000.0),
                    v=(1.125, -6.22e-07, 1.511e-12, 3.7477e-05, 3.556e-10),
                ),
                c2=ComponentSpec(
                    H0=3998500.0,
                    S0=26.951,
                    k=(61.11, -296.2, -621200.0, 5840000.0),
                    v=(1.125, -6.22e-07, 1.511e-12, 3.7477e-05, 3.556e-10),
                ),
            ),
            PhaseSpec(
                name="B",
                w=-700000000.0,
                c1=ComponentSpec(
                    H0=174247000.0,
                    S0=27.3218,
                    k=(83.29, -600.3, -1135300.0, -139570000.0),
                    v=(1.5665, -7.49e-07, 4.47e-13, 2.4656e-05, 7.467e-09),
                ),
                c2=ComponentSpec(
                    H0=174247000.0,
                    S0=27.3218,
                    k=(83.29, -600.3, -1135300.0, -139570000.0),
                    v=(1.5665, -7.49e-07, 4.47e-13, 2.4656e-05, 7.467e-09),
                ),
            ),
            PhaseSpec(
                name="C",
                w=-4250000.0,
                c1=ComponentSpec(
                    H0=4291370.0,
                    S0=44.207,
                    k=(75.37, 0.0, -5958100.0, 958250000.0),
                    v=(2.0, -1.238e-06, 7.087e-13, 0.0, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-908620.0,
                    S0=44.207,
                    k=(75.37, 0.0, -5958100.0, 958250000.0),
                    v=(1.0, -1.238e-06, 7.087e-13, 0.0, 0.0),
                ),
            ),
            PhaseSpec(
                name="Liquid",
                w=-55000.0,
                c1=ComponentSpec(
                    H0=-555670.0,
                    S0=20.5298,
                    k=(69.4245, -296.2, -621200.0, 5840000.0),
                    v=(0.78475, -8.7336e-07, 1.65939e-11, 0.000228821, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-908770.0,
                    S0=37.8324,
                    k=(90.1616, -374.7, -2455400.0, 280070000.0),
                    v=(2.69, -7.026e-06, 6.69145e-11, 0.0, 0.0),
                ),
            ),
        ),
    ),
    9: Example(
        number=9,
        description=(
            "Four phases with an invariant point where four three-phase univariant "
            "reactions meet. The appearance of the T-X and P-X panels near the "
            "invariant point depends on its orientation. Here the T-X panel is Region "
            "II and the P-X panel is Region III (see the notes)."),
        phases=(
            PhaseSpec(
                name="A",
                w=-4500000.0,
                c1=ComponentSpec(
                    H0=-860000.0,
                    S0=19.0,
                    k=(90.0, -375.0, 0.0, 0.0),
                    v=(2.69, -7e-06, 0.0, 0.0, 0.0),
                ),
                c2=ComponentSpec(
                    H0=2700000.0,
                    S0=37.0,
                    k=(90.0, -375.0, 0.0, 0.0),
                    v=(2.69, -7e-06, 0.0, 0.0, 0.0),
                ),
            ),
            PhaseSpec(
                name="B",
                w=-7000000.0,
                c1=ComponentSpec(
                    H0=195000.0,
                    S0=55.0,
                    k=(90.0, -375.0, 0.0, 0.0),
                    v=(3.59, -7e-06, 0.0, 0.0, 0.0),
                ),
                c2=ComponentSpec(
                    H0=1660000.0000000002,
                    S0=58.0,
                    k=(90.0, -375.0, 0.0, 0.0),
                    v=(3.59, -7e-06, 0.0, 0.0, 0.0),
                ),
            ),
            PhaseSpec(
                name="C",
                w=-4250000.0,
                c1=ComponentSpec(
                    H0=620000.0,
                    S0=53.6,
                    k=(90.0, -375.0, 0.0, 0.0),
                    v=(1.79, -7e-06, 0.0, 0.0, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-229999.99999999997,
                    S0=50.0,
                    k=(90.0, -375.0, 0.0, 0.0),
                    v=(1.79, -7e-06, 0.0, 0.0, 0.0),
                ),
            ),
            PhaseSpec(
                name="D",
                w=-4000000.0,
                c1=ComponentSpec(
                    H0=1960000.0,
                    S0=19.0,
                    k=(90.0, -375.0, 0.0, 0.0),
                    v=(2.69, -7e-06, 0.0, 0.0, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-880000.0000000001,
                    S0=17.0,
                    k=(90.0, -375.0, 0.0, 0.0),
                    v=(2.69, -7e-06, 0.0, 0.0, 0.0),
                ),
            ),
        ),
    ),
    10: Example(
        number=10,
        description=(
            "A complex phase approximating the real MgO-SiO2 system. There are six "
            "phases and many univariants and coincidences, including a set of "
            "degenerate coincidences meeting at the quartz-cristobalite-liquid triple "
            "point in the pure SiO2 subsystem."),
        phases=(
            PhaseSpec(
                name="Periclase",
                w=-4500000.0,
                c1=ComponentSpec(
                    H0=-601500.0,
                    S0=26.951,
                    k=(61.11, -296.2, -621200.0, 5840000.0),
                    v=(1.125, -6.22e-07, 1.511e-12, 3.7477e-05, 3.556e-10),
                ),
                c2=ComponentSpec(
                    H0=3998500.0,
                    S0=26.951,
                    k=(61.11, -296.2, -621200.0, 5840000.0),
                    v=(1.125, -6.22e-07, 1.511e-12, 3.7477e-05, 3.556e-10),
                ),
            ),
            PhaseSpec(
                name="Forsterite",
                w=-700000000.0,
                c1=ComponentSpec(
                    H0=77053000.0,
                    S0=22.2023,
                    k=(79.5467, -667.1, 0.0, -38746000.0),
                    v=(1.45533, -7.91e-07, 1.351e-12, 2.9464e-05, 8.8633e-09),
                ),
                c2=ComponentSpec(
                    H0=310386000.0,
                    S0=27.9654,
                    k=(79.5467, -667.1, 0.0, -38746000.0),
                    v=(1.45533, -7.91e-07, 1.351e-12, 2.9464e-05, 8.8633e-09),
                ),
            ),
            PhaseSpec(
                name="Enstatite",
                w=-700000000.0,
                c1=ComponentSpec(
                    H0=174227000.0,
                    S0=27.3218,
                    k=(83.29, -600.3, -1135300.0, -139570000.0),
                    v=(1.5665, -7.49e-07, 4.47e-13, 2.4656e-05, 7.467e-09),
                ),
                c2=ComponentSpec(
                    H0=174227000.0,
                    S0=27.3218,
                    k=(83.29, -600.3, -1135300.0, -139570000.0),
                    v=(1.5665, -7.49e-07, 4.47e-13, 2.4656e-05, 7.467e-09),
                ),
            ),
            PhaseSpec(
                name="Cristobalite",
                w=-4500000.0,
                c1=ComponentSpec(
                    H0=4293620.0,
                    S0=46.029,
                    k=(83.51, -374.7, -2455400.0, 280070000.0),
                    v=(2.73, -1.1e-06, 5.535e-12, 3.189e-06, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-906370.0,
                    S0=46.029,
                    k=(83.51, -374.7, -2455400.0, 280070000.0),
                    v=(2.73, -1.1e-06, 5.535e-12, 3.189e-06, 0.0),
                ),
            ),
            PhaseSpec(
                name="Quartz",
                w=-4250000.0,
                c1=ComponentSpec(
                    H0=4291370.0,
                    S0=44.207,
                    k=(75.37, 0.0, -5958100.0, 958250000.0),
                    v=(2.37, -1.238e-06, 7.087e-13, 0.0, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-908620.0,
                    S0=44.207,
                    k=(75.37, 0.0, -5958100.0, 958250000.0),
                    v=(2.37, -1.238e-06, 7.087e-13, 0.0, 0.0),
                ),
            ),
            PhaseSpec(
                name="Liquid",
                w=-38554.234,
                c1=ComponentSpec(
                    H0=-585670.0,
                    S0=20.5298,
                    k=(69.4245, -296.2, -621200.0, 5840000.0),
                    v=(0.78475, -8.7336e-07, 1.65939e-11, 0.000228821, 0.0),
                ),
                c2=ComponentSpec(
                    H0=-908770.0,
                    S0=37.8324,
                    k=(90.1616, -374.7, -2455400.0, 280070000.0),
                    v=(2.69, -7.026e-06, 6.69145e-11, 0.0, 0.0),
                ),
            ),
        ),
    ),
    11: Example(
        number=11,
        description=(
            "A van der Waals one-fluid N2-CH4 mixture (X = mole fraction N2), with "
            "a12 = (1 - k12) sqrt(a1 a2) and k12 = 0.05. Not one of the Java "
            "applet's examples. A single fluid phase describes liquid, vapour and "
            "supercritical fluid alike, its Gibbs energy taken on whichever volume "
            "root is stable, so vapour-liquid equilibrium is a miscibility gap of "
            "that one phase. The gap closes on the critical line, which runs from "
            "pure N2 (126 K, 33.9 bar) to pure CH4 (190 K, 45.9 bar)."),
        phases=(
            # Van der Waals constants of N2 and CH4 from their critical points
            # (a = 27 R^2 Tc^2 / 64 Pc, b = R Tc / 8 Pc); the same literature
            # fixtures as tests/conftest.py, where k12 = 0.05 is also the value
            # the critical-line regression tests were verified against.
            OneFluidPhaseSpec(name="Fluid", a1=0.1370, b1=3.87e-5,
                              a2=0.2303, b2=4.31e-5, k12=0.05),
        ),
        T_range=(80.0, 220.0),
        P_range=(1.0e5, 1.0e7),
        # Below both pure critical pressures and between the two critical
        # temperatures, so the T-X section at 20 bar runs the full loop from
        # pure CH4 to pure N2 boiling, and the P-X section at 150 K rises from
        # pure CH4 to a mixture critical point.
        state=(2.0e6, 150.0),
    ),
}
"""The predefined examples, keyed by example number: 1-10 are the Java
applet's, ported verbatim; later ones, and lettered variants such as "1a", are
this project's own. Insertion order is display order, since integer and string
keys do not sort together."""


def example(number: ExampleKey) -> binary_system:
    """Build the system of one of the applet's worked examples.

    :param number: The example's key in :data:`EXAMPLES`.
    :type number: ExampleKey
    :return: The system, with every phase of that example in applet order.
    :rtype: binary_system
    :raises KeyError: If no example carries that number.
    """
    return EXAMPLES[number].build()


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
