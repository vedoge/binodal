# Java reference data

`DumpJava.java` drives the Java BinaryApplet's own `Component` and `Phase`
classes over a grid of pressures, temperatures and compositions and prints
everything they compute as JSON. Its output, `tests/data/java_reference.json`,
is the golden data `tests/test_java_examples.py` checks the Python port
against.

Regenerate it with:

```sh
./tests/java/regenerate.sh          # or BINARY_APPLET=/path/to/applet ./tests/java/regenerate.sh
```

The applet source tree is only read, never written to: the script compiles it
into a temporary directory that it removes afterwards.

## What is in the file

Everything is in the applet's native units — pressure in bar, volume in J/bar,
energies in J/mol — so the numbers can be read against the Java source
directly. The Python side converts.

| key | meaning |
| --- | --- |
| `R`, `Pr`, `Tr` | the applet's gas constant and reference state |
| `P_grid`, `T_grid`, `X_grid` | the grid every phase is evaluated on |
| `examples[i].phases[j]` | name, interaction parameter `w`, and the Berman parameters of both components |
| `…phases[j].points[k]` | one `(P, T)` point: each component's `Cp`, `V`, `S`, `H`, `G0`, and the phase's `G`, `dG`, `d2G`, `Mu1`, `Mu2`, `V`, `S`, `H` across `X_grid` |

The endpoint compositions are included, so the file records the applet's
infinities as the JSON literals `Infinity` and `-Infinity`. Python's `json`
module reads those; a strict JSON parser will not.

## The diagrams the applet draws

`DumpDiagrams.java` goes one step further and runs the applet's own curve
tracers and stable-sequence construction, producing
`tests/data/java_diagrams.json`. `tests/test_java_diagrams.py` replays it.

```sh
./tests/java/regenerate_diagrams.sh
```

| key | meaning |
| --- | --- |
| `window` | the P-T window and pixel size traced over: the applet's default, P 1-20000 bar, T 298.15-4000 K, a 608-pixel plot |
| `examples[i].univariant`, `.coincidence`, `.critical` | every track, with its phase names, `P` (bar), `T` (K) and a per-point `stable` flag |
| `examples[i].sections` | the stable sequence at each of `section_P` bar, every `section_dT` K: `[phase, X]` for a phase field, `[ph1, ph2, x1, x2]` for a tie line |

The applet stores a stable point as a negative temperature; the dump turns
that into the `stable` flag. Its `TrackCollection` can hold a branch once per
border seed, so byte-identical tracks are written once, but a branch traced
from both ends still appears twice.

The applet is a reference, not an oracle. Its known errors in this data (a
miscibility gap dropped at a single temperature, compound fields at X = 1 too
narrow for it to resolve, a tracer that stops early, a coincidence stability
test made at the wrong composition) are documented in
`docs/handoffs/java_parity/HANDOFF.md`.

## Adding examples

The applet hardcodes its examples in three places that must stay in sync —
`BinaryApplet.setPhases`, `Phase.getPredefinedPhase` and
`Component.getPredefinedComponent`. `DumpJava` reads the first of those from
its own `N_PHASES` table, so if the applet gains an example, extend that table
and the loop bound in `main` alongside `model/examples.py`.
