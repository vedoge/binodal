# binodal

A thermodynamically consistent generator of equilibrium phase diagrams for binary systems.

Each phase's Gibbs free energy is built from an equation of state plus a heat-capacity model. Common-tangent
construction and univariant tracing then turn those free energies into G-X, T-X, P-X and P-T
diagrams. The project grew out of the Java BinaryApplet. It is designed so that a new equation of
state or solution model plugs in without changes to the equilibrium algorithms.

![Applet, example 10 (MgO-SiO2)](docs/readme/applet_ex10.png)

*Example 10 (MgO–SiO₂). Top left: P-T projection; univariant curves red, coincidence curves blue,
metastable segments dashed, state point black. Top right: G-X at the state point. Bottom left: T-X
section. Bottom right: P-X section.*

## Capabilities

Equations of state:

- van der Waals
- Redlich–Kwong
- generic cubic
- virial
- Birch–Murnaghan (3rd order)
- Berman V(P, T)

Heat-capacity models:

- Berman–Brown
- Haas–Fisher

Phase models:

- regular solution, with interaction parameter linear in P (line compounds are modelled as regular
  solutions with a large negative interaction parameter)
- van der Waals one-fluid mixture, evaluated on the stable volume root, so one phase covers liquid,
  vapour and supercritical fluid

All thermodynamic properties of a phase (H, S, V, μᵢ and their composition derivatives) are derived
from its equation of state and heat-capacity model.

Equilibrium is found by common-tangent construction; the stable assemblage is the lower convex
envelope of the phases' G-X curves, determined analytically rather than on a composition grid.

| Diagram      | Method                                                                                      |
| ------------ | ------------------------------------------------------------------------------------------- |
| G-X          | Direct evaluation, with stable common tangents                                              |
| T-X, P-X     | Sweep in T or P: field boundaries, tie lines, three-phase isotherms/isobars                 |
| P-T          | Univariant, coincidence and critical curves by predictor–corrector continuation; each point classified stable or metastable |
| G-X-T, F-V-X | Free-energy surfaces; common-tangent strips in G-X-T, common-tangent plane in F-V-X         |

![Applet, example 11 (vdW one-fluid N2-CH4)](docs/readme/applet_ex11.png)

*Example 11: van der Waals one-fluid N₂–CH₄, k₁₂ = 0.05. The P-T projection shows the pure-component
vapour-pressure curves and the mixture critical line between the pure critical points.*

The applet (Tkinter, embedded matplotlib) shows the P-T, G-X, T-X and P-X panels for one state
point; clicking the P-T panel sets the state point. It includes a phase editor with JSON save/load
and a free-energy-surface window. Figures can also be exported through Wolfram Language.

Validation: quantities and T-X stable assemblages are compared against output of the Java
BinaryApplet; pure-component Maxwell constructions are tested for each equation of state; the
van der Waals one-fluid critical line and three-phase line are compared against independently
computed references.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/). The applet needs a Python build
with Tk support (the python.org installers include it).

```bash
uv sync                    # core + dev tools
uv sync --extra wolfram    # also install wolframclient for publication export
```

## Usage

Launch the interactive control panel:

```bash
uv run python -m app
```

Export a static figure through Wolfram Language (requires a local Wolfram Engine or Mathematica):

```bash
uv run python -m plotting.cli DIAGRAM EXAMPLE OUT
```

## Layout

| Package     | Role                                                                 |
| ----------- | -------------------------------------------------------------------- |
| `model/`    | Thermodynamics: EOS, heat capacity, components, phases, solvers (SI) |
| `plotting/` | Renderer-neutral drawings plus matplotlib and Wolfram backends       |
| `app/`      | Tkinter control panel with embedded matplotlib canvases              |

See `docs/` for the Sphinx documentation.

## Tests

```bash
uv run pytest
```

## Future work

- Redlich–Kister excess Gibbs energy; validation against [pycalphad](https://pycalphad.org).
- Testing of the van der Waals one-fluid model against all van Konynenburg–Scott types (I–VI).
  Currently tested: a type I critical line and a type II liquid–liquid–vapour line.
- Performance: P-T tracing and T-X/P-X sweeps.
