"""Shared run parameters of plasma codes: physical units and boundary conditions.

The classes load on first use, so ``import plasma_params.units`` stays free of astropy for a bare
number.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from plasma_params.base import Params

if TYPE_CHECKING:
    from plasma_params.bc_params import (
        Dirichlet,
        FaceProfile,
        FieldBCs,
        FieldBoundaryCondition,
        Neumann,
        ParticleBC,
        ParticleBCs,
        Periodic,
        SymbolicSpaceFunction,
    )

try:
    __version__ = version("plasma-params")
except PackageNotFoundError:  # not installed, e.g. run from a source tree
    __version__ = "0.0.0+unknown"

__all__ = [
    "Dirichlet",
    "Neumann",
    "Periodic",
    "ParticleBC",
    "Params",
    "FaceProfile",
    "FieldBCs",
    "FieldBoundaryCondition",
    "ParticleBCs",
    "SymbolicSpaceFunction",
]


def __getattr__(name: str) -> Any:
    """Import the boundary-condition classes (and with them astropy) when first asked for."""
    if name in __all__ and name != "Params":
        return getattr(import_module("plasma_params.bc_params"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
