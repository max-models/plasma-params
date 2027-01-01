"""Shared run parameters of plasma codes.

Each group of parameters is in a module of its own:

* `plasma_params.units`: quantities with units (``"0.1 ns"``, ``5 * u.kV``) to numbers,
* `plasma_params.boundary`: the conditions on the faces of the box (`FieldBCs`, `ParticleBCs`),
* `plasma_params.external_field`: magnetic and electric fields from outside (`ExternalField`),
* `plasma_params.background`: a neutral gas the species collide with (`BackgroundGas`),
* `plasma_params.domain`: the box (`Domain`) and a uniform grid on it (`UniformGrid`),
* `plasma_params.electrodes`: electrodes and the circuit to their generator (`Electrode`, `Circuit`),
* `plasma_params.timing`: the time axis (`Timing`),
* `plasma_params.particles`: particles by name (`particle`: mass, charge, element),
* `plasma_params.objects`: electrodes, walls and probes inside the domain (`CaseObject`),
* `plasma_params.shapes`: the geometry of an object (`Circle`, `Rectangle`, `Sphere`, ...),
* `plasma_params.collisions`: the collision processes of the species with a gas (`Collision`),
* `plasma_params.sources`: particles added in a volume or through a face (`VolumeSource`, `SurfaceSource`),
* `plasma_params.species`: the particle species (`Species`), also custom ones,
* `plasma_params.loading`: how markers are placed at the start (`InitialLoading`),
* `plasma_params.distributions`: velocity distributions (`Maxwellian`, `Kappa`, `Beam`, `LossCone`, `Tabulated`),
* `plasma_params.rng`: the random numbers (`RandomParams`, `Generator`),
* `plasma_params.output`: what a run records, how often and where (`Output`),
* `plasma_params.case`: a whole run, its groups checked against each other (`Case`),
* `plasma_params.capabilities`: what a code supports (`Capabilities`),
* `plasma_params.scales`: the plasma scales and the resolution criteria,
* `plasma_params.summary`: a case at a glance (`Case.summary`, `CaseSummary`), also
  ``python -m plasma_params check case.yaml``,
* `plasma_params.scan`: parameter scans over a case (`Scan`), products and zips of values.

The classes load on first use, so ``import plasma_params.units`` stays free of astropy for a bare
number.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from plasma_params.base import Params

if TYPE_CHECKING:
    from plasma_params.background import BackgroundGas
    from plasma_params.boundary import (
        DC,
        DCRF,
        RF,
        Absorbing,
        Axis,
        Dirichlet,
        FaceProfile,
        FieldBCs,
        FieldBoundaryCondition,
        Kill,
        MultiFrequency,
        Neumann,
        ParticleBC,
        ParticleBCs,
        Periodic,
        Pulse,
        Ramp,
        Reflect,
        Reinject,
        SpaceFunction,
        Waveform,
    )
    from plasma_params.capabilities import Capabilities, UnsupportedError
    from plasma_params.case import Case, in_file, read_case_file
    from plasma_params.collisions import Collision, CrossSectionTable
    from plasma_params.distributions import (
        Beam,
        Distribution,
        Kappa,
        LossCone,
        Maxwellian,
        Moments,
        Tabulated,
    )
    from plasma_params.domain import Domain, UniformGrid
    from plasma_params.electrodes import Circuit, Electrode
    from plasma_params.external_field import (
        ElectricField,
        ExternalField,
        MagneticField,
    )
    from plasma_params.loading import (
        DensityPerturbation,
        InitialLoading,
        LoadingRegion,
        TemperaturePerturbation,
    )
    from plasma_params.normalization import Normalization
    from plasma_params.objects import CaseObject
    from plasma_params.output import Output
    from plasma_params.particles import Particle, particle
    from plasma_params.rng import Generator, RandomParams
    from plasma_params.scan import Scan
    from plasma_params.schema import SCHEMA_VERSION, validate
    from plasma_params.shapes import Shape
    from plasma_params.sources import Source, SurfaceSource, VolumeSource
    from plasma_params.species import Species
    from plasma_params.summary import CaseSummary
    from plasma_params.timing import Timing

try:
    __version__ = version("plasma-params")
except PackageNotFoundError:  # not installed, e.g. run from a source tree
    __version__ = "0.0.0+unknown"

#: the module of each class
_MODULES = {
    "BackgroundGas": "background",
    "Absorbing": "boundary",
    "Axis": "boundary",
    "DCRF": "boundary",
    "DC": "boundary",
    "Dirichlet": "boundary",
    "FaceProfile": "boundary",
    "FieldBCs": "boundary",
    "FieldBoundaryCondition": "boundary",
    "MultiFrequency": "boundary",
    "Neumann": "boundary",
    "ParticleBC": "boundary",
    "ParticleBCs": "boundary",
    "Kill": "boundary",
    "Reflect": "boundary",
    "Reinject": "boundary",
    "Periodic": "boundary",
    "Pulse": "boundary",
    "RF": "boundary",
    "Ramp": "boundary",
    "SpaceFunction": "boundary",
    "Waveform": "boundary",
    "Beam": "distributions",
    "Capabilities": "capabilities",
    "Case": "case",
    "in_file": "case",
    "read_case_file": "case",
    "CaseObject": "objects",
    "CaseSummary": "summary",
    "Circuit": "electrodes",
    "Collision": "collisions",
    "CrossSectionTable": "collisions",
    "Electrode": "electrodes",
    "UnsupportedError": "capabilities",
    "Distribution": "distributions",
    "Domain": "domain",
    "Kappa": "distributions",
    "LossCone": "distributions",
    "Maxwellian": "distributions",
    "Moments": "distributions",
    "Tabulated": "distributions",
    "TemperaturePerturbation": "loading",
    "UniformGrid": "domain",
    "ElectricField": "external_field",
    "ExternalField": "external_field",
    "MagneticField": "external_field",
    "DensityPerturbation": "loading",
    "InitialLoading": "loading",
    "LoadingRegion": "loading",
    "Particle": "particles",
    "particle": "particles",
    "Normalization": "normalization",
    "Output": "output",
    "Generator": "rng",
    "RandomParams": "rng",
    "validate": "schema",
    "SCHEMA_VERSION": "schema",
    "Scan": "scan",
    "Shape": "shapes",
    "Source": "sources",
    "SurfaceSource": "sources",
    "VolumeSource": "sources",
    "Species": "species",
    "Timing": "timing",
}

__all__ = [
    "BackgroundGas",
    "Params",
    "Beam",
    "Absorbing",
    "Axis",
    "Capabilities",
    "Case",
    "CaseObject",
    "CaseSummary",
    "Circuit",
    "Collision",
    "CrossSectionTable",
    "DCRF",
    "DC",
    "DensityPerturbation",
    "Dirichlet",
    "Distribution",
    "Domain",
    "ElectricField",
    "Electrode",
    "ExternalField",
    "FaceProfile",
    "Generator",
    "FieldBCs",
    "FieldBoundaryCondition",
    "InitialLoading",
    "Kappa",
    "LoadingRegion",
    "LossCone",
    "MagneticField",
    "Maxwellian",
    "Moments",
    "MultiFrequency",
    "Neumann",
    "Normalization",
    "Output",
    "Particle",
    "ParticleBC",
    "ParticleBCs",
    "Kill",
    "Reflect",
    "Reinject",
    "Periodic",
    "Pulse",
    "RF",
    "RandomParams",
    "Ramp",
    "SCHEMA_VERSION",
    "Scan",
    "Shape",
    "Source",
    "SurfaceSource",
    "VolumeSource",
    "Species",
    "SpaceFunction",
    "Tabulated",
    "TemperaturePerturbation",
    "Timing",
    "UniformGrid",
    "UnsupportedError",
    "Waveform",
    "particle",
    "validate",
    "in_file",
    "read_case_file",
]


def __getattr__(name: str) -> Any:
    """Import a class (and with it astropy) when first asked for."""
    if name in _MODULES:
        return getattr(import_module(f"plasma_params.{_MODULES[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
