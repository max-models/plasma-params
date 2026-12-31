"""The names of the equations that a run solves for the fields and the markers.

`plasma_params.Case.equations` is one of them. They say what is computed, not how: the scheme
and the rest of the numerics are each code's own (``Case.codes``). Two forms of the same
equations have one name, such as the electric field from the charge (Poisson) or from the
current (Ampere).
"""

from __future__ import annotations

#: the equations that a case can name
EQUATIONS = (
    "electrostatic",  # E = -grad(phi) of the charge; B only from outside
    "darwin",  # and the magnetic field of the currents, without light waves
    "maxwell",  # and the whole displacement current, with light waves
    "poisson",  # the potential of a charge density alone: the markers do not move
)
