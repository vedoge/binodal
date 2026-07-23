# Project Overall Structure
## Equation of State Handling
The `thermo/eos` module contains an `eos` abstract class and implementations (such as van der Waals, Birch-Murnaghan, Virial, Redlich-Kwong, etc).
## Heat capacity handling
The `thermo/heat_capacity` module contains a Cp class. Cv can be derived using Cp and the EOS.
## Components, phases, and systems
Components, phases, and systems are handled in files of those names in the `thermo` module.
### Components
`thermo/component.py` contains an `endmember` class. This is initialized using an equation of state, reference enthalpy and entropy values, and a heat capacity model.
### Phases
`thermo/component.py` contains endmember properties.
`thermo/phase.py` contains a `binary_phase` class. This enables the computation of G(x) curves, and subsequent enhancement.
### System
`thermo/system.py` should contain a system class. This will then be passed to the common tangent module to build the common tangents we need.

# Software Stack
## Packages Used
 - `numpy` (for easy numerical computation)
 - `scipy` (numeric integrals)
 - `PyQt6` / `PySide6` (Qt; graphical user interface)
 - `PyQtGraph` (easy graphing)
