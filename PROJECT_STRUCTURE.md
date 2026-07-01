# Project Overall Structure
## Equation of State Handling
The `thermo/eos` module contains an `eos` abstract class and implementations (such as van der Waals, Birch-Murnaghan, Virial, Redlich-Kwong, etc).
## Heat capacity handling
The `thermo/heat_capacity` module contains a Cp class. Cv can be derived using Cp and the EOS.
## Components, phases, and systems
Components, phases, and systems are handled in files of those names in the `thermo` module.
### Components
`thermo/components.py` contains a component class. This is initialized using an equation of state, reference enthalpy and entropy values, and a Cp object.
### Phases
`thermo/phases.py`
> [!NOTE]
> The final form of this is still yet to be fully decided. I'll think about it.
### System
`thermo/system.py` should contain a system class. This will then be passed to the common tangent module to build the common tangents we need.
