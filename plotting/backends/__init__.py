"""
The two renderers a :class:`~plotting.drawing.drawing` can be turned into.

:mod:`plotting.backends.mpl` draws onto a matplotlib ``Axes`` and drives the
live applet; :mod:`plotting.backends.wolfram` builds an unevaluated Wolfram
Language expression and drives static publication export via
:mod:`plotting.kernel`. Neither backend is imported by the other, and neither
is imported by :mod:`plotting.figures` -- both take a finished
:class:`~plotting.drawing.drawing` and never reach back into the model or the
diagram specification.

This package carries no code of its own.
"""
