Binodal
=======

A thermodynamically consistent framework for computing equilibrium phase
diagrams of binary systems.

All thermodynamic properties -- enthalpy, entropy, Gibbs free energy,
Helmholtz free energy, internal energy, and the heat capacities -- are
derived from the underlying equation of state and heat capacity model
rather than reimplemented as independent empirical expressions. The
project follows one pipeline throughout:

.. code-block:: text

   Equation of State
           |
       Component
           |
         Phase
           |
        System
           |
   Free Energy Curves
           |
   Common Tangent Construction
           |
   Univariant Construction
           |
   Binary Phase Diagram

``model/`` computes and is pure SI; ``plotting/`` builds a renderer-neutral
``drawing`` record from what ``model/`` produces and hands it to one of two
backends -- a live matplotlib canvas for the applet, or an unevaluated
Wolfram Language expression for static publication export; ``app/`` presents
the former in a Tkinter control panel. Dependencies run one way only:
``model`` is never imported by, nor aware of, ``plotting`` or ``app``.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   api/index
