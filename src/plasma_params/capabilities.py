"""What a code supports of the parameters, so that a case is checked the same way everywhere.

A code declares its `Capabilities` once::

    SAPIC = Capabilities(
        code="SAPIC",
        ndim=(2,),
        field_bcs=("periodic",),
        particle_bcs=("periodic",),
    )

and ``case.check(SAPIC)`` (or ``SAPIC.check(case)``) raises one `UnsupportedError` that lists
every feature of the case the code lacks.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral
from typing import TYPE_CHECKING, Any

from plasma_params.boundary import (
    WAVEFORM_KINDS,
    FaceProfile,
    ParticleBC,
    SpaceFunction,
    Waveform,
)
from plasma_params.boundary.values import SIDES
from plasma_params.collisions import COLLISION_TYPES
from plasma_params.equations import EQUATIONS
from plasma_params.external_field import EXTERNAL_FIELD_KINDS
from plasma_params.shapes import SHAPE_TYPES
from plasma_params.sources import SOURCE_KINDS

if TYPE_CHECKING:
    from plasma_params.case import Case

#: the entry-point group where a code package registers its `Capabilities` profile
CODES_GROUP = "plasma_params.capabilities"

FIELD_BC_TYPES = ("dirichlet", "neumann", "periodic", "axis", "absorbing")
FIELD_VALUE_KINDS = ("constant", "expression", "profile", "waveform")


class UnsupportedError(ValueError):
    """A case uses features its code does not support; ``problems`` lists them.

    Parameters
    ----------
    code : str
        The name of the code.
    problems : list of str
        The unsupported features, one sentence each.
    """

    def __init__(self, code: str, problems: list[str]) -> None:
        """Keep the code and its problems, and say them in the message."""
        self.code = code
        self.problems = problems
        lines = "\n".join(f"  - {problem}" for problem in problems)
        super().__init__(f"{code} does not support:\n{lines}")


def value_kind(value: Any) -> str:
    """Return the kind of a boundary value: constant, expression, profile or waveform.

    Parameters
    ----------
    value : float, SpaceFunction, FaceProfile or Waveform
        A stored boundary value.

    Returns
    -------
    str
        One of `FIELD_VALUE_KINDS`.
    """
    if isinstance(value, Waveform):
        return "waveform"
    if isinstance(value, SpaceFunction):
        return "expression"
    if isinstance(value, FaceProfile):
        return "profile"
    return "constant"


def _names(value: Any, name: str) -> tuple[str, ...]:
    """Return a name or a sequence of names as a tuple of strings."""
    if isinstance(value, str):
        items: tuple[Any, ...] = (value,)
    elif isinstance(value, (Mapping, bytes, bytearray)) or value is None:
        raise ValueError(f"{name}: a name or a sequence of names, got {value!r}")
    else:
        try:
            items = tuple(value)
        except TypeError as error:
            raise ValueError(
                f"{name}: a name or a sequence of names, got {value!r}"
            ) from error
    for item in items:
        if not isinstance(item, str):
            raise ValueError(f"{name}: names are strings, got {item!r}")
    return tuple(items)


def _integers(value: Any, name: str) -> tuple[int, ...]:
    """Return a whole number or a sequence of them as a tuple of ints."""
    if isinstance(value, bool):
        raise ValueError(f"{name}: whole numbers, got {value!r}")
    if isinstance(value, Integral):
        return (int(value),)
    if isinstance(value, (Mapping, bytes, bytearray, str)) or value is None:
        raise ValueError(f"{name}: whole numbers, got {value!r}")
    try:
        items = tuple(value)
    except TypeError as error:
        raise ValueError(f"{name}: whole numbers, got {value!r}") from error
    converted = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, Integral):
            raise ValueError(f"{name}: whole numbers, got {item!r}")
        converted.append(int(item))
    return tuple(converted)


@dataclass(frozen=True)
class Capabilities:
    """The parameters a code supports; by default everything plasma-params describes.

    Only the ``equations`` are ``electrostatic`` by default: a code has to name the others, so
    that it never solves other equations than those of the case unnoticed.

    Parameters
    ----------
    code : str
        The name of the code.
    ndim : tuple of int, optional
        The numbers of axes.
    nvel : tuple of int, optional
        The numbers of velocity components.
    coordinates : tuple of str, optional
        The coordinates: ``cartesian``, ``cylindrical``.
    field_bcs : tuple of str, optional
        The field conditions: ``dirichlet``, ``neumann``, ``periodic``, ``axis`` (the
        default) and ``absorbing``, for a code with the ``maxwell`` equations.
    field_values : tuple of str, optional
        How a boundary value may be given: ``constant``, ``expression``, ``profile``,
        ``waveform``.
    waveforms : tuple of str, optional
        The kinds of `Waveform`: ``dc``, ``rf``, ``dcrf``, ``multi_frequency``,
        ``pulse``, ``ramp``.
    time_dependent_fields : bool, optional
        Boundary values and external fields that change in time.
    external_fields : tuple of str, optional
        How an external field may be given: ``uniform``, ``expression``, ``file``.
    backgrounds : bool, optional
        A background gas.
    background_profiles : bool, optional
        A density profile of a background gas.
    collisions : tuple of str, optional
        The types of `Collision` with a background gas, names of `COLLISION_TYPES`.
    sources : tuple of str, optional
        The kinds of particle source: ``volume``, ``surface``.
    source_pairs : bool, optional
        Sources that add their particles at the same places.
    objects : bool, optional
        Solids inside the domain, whose potential and particle condition are checked
        like those of a face.
    shapes : tuple of str, optional
        The shapes of the objects, names of `plasma_params.shapes.SHAPE_TYPES`.
    electrodes : bool, optional
        Electrodes, whose voltage is checked like the value of a face.
    circuits : bool, optional
        A circuit between the generator and an electrode.
    particle_bcs : tuple of str, optional
        The particle conditions, names of `ParticleBC`.
    quiet_start : bool, optional
        A quiet start.
    perturbations : bool, optional
        Density perturbations of the loading.
    temperature_perturbations : bool, optional
        Temperature perturbations of the loading.
    jitter : bool, optional
        Random displacements of the loaded positions.
    loading_region : bool, optional
        A species that is placed in a part of the domain.
    custom_species : bool, optional
        A species without a particle.
    equations : tuple of str, optional
        The equations, names of `plasma_params.equations.EQUATIONS`. Default:
        ``electrostatic`` alone.
    """

    code: str
    ndim: tuple[int, ...] = (1, 2, 3)
    nvel: tuple[int, ...] = (1, 2, 3)
    coordinates: tuple[str, ...] = ("cartesian", "cylindrical")
    field_bcs: tuple[str, ...] = ("dirichlet", "neumann", "periodic", "axis")
    field_values: tuple[str, ...] = FIELD_VALUE_KINDS
    waveforms: tuple[str, ...] = WAVEFORM_KINDS
    time_dependent_fields: bool = True
    external_fields: tuple[str, ...] = EXTERNAL_FIELD_KINDS
    backgrounds: bool = True
    background_profiles: bool = True
    collisions: tuple[str, ...] = COLLISION_TYPES
    sources: tuple[str, ...] = SOURCE_KINDS
    source_pairs: bool = True
    objects: bool = True
    shapes: tuple[str, ...] = SHAPE_TYPES
    electrodes: bool = True
    circuits: bool = True
    particle_bcs: tuple[str, ...] = field(
        default_factory=lambda: tuple(bc.value for bc in ParticleBC)
    )
    quiet_start: bool = True
    perturbations: bool = True
    temperature_perturbations: bool = True
    jitter: bool = True
    loading_region: bool = True
    custom_species: bool = True
    equations: tuple[str, ...] = ("electrostatic",)

    def __post_init__(self) -> None:
        """Store the lists as tuples and check the names."""
        for name in ("ndim", "nvel"):
            object.__setattr__(self, name, _integers(getattr(self, name), name))
        for name in (
            "coordinates",
            "field_bcs",
            "field_values",
            "waveforms",
            "external_fields",
            "collisions",
            "sources",
            "shapes",
            "equations",
        ):
            object.__setattr__(self, name, _names(getattr(self, name), name))
        particle_bcs = tuple(
            ParticleBC(bc).value for bc in _names(self.particle_bcs, "particle_bcs")
        )
        object.__setattr__(self, "particle_bcs", particle_bcs)
        for name, known in (
            ("field_bcs", FIELD_BC_TYPES),
            ("field_values", FIELD_VALUE_KINDS),
            ("waveforms", WAVEFORM_KINDS),
            ("external_fields", EXTERNAL_FIELD_KINDS),
            ("collisions", COLLISION_TYPES),
            ("sources", SOURCE_KINDS),
            ("shapes", SHAPE_TYPES),
            ("equations", EQUATIONS),
        ):
            unknown = sorted(set(getattr(self, name)) - set(known))
            if unknown:
                raise ValueError(f"{name}: unknown {unknown}; known: {list(known)}")

    def _particle_bc_problems(self, bcs: Any, prefix: str) -> list[str]:
        """Return the unsupported faces of ``bcs`` (a `ParticleBCs` or None); unset ones pass."""
        if bcs is None:
            return []
        return [
            f"{prefix}particle boundary {axis}/{side}: {bc.value}"
            for axis in bcs.axes
            for side, bc in zip(SIDES, bcs.pair(axis), strict=True)
            if bc is not None and bc.value not in self.particle_bcs
        ]

    def _field_value_problems(self, bc: Any, who: str) -> list[str]:
        """Return what is unsupported of the value of ``bc`` (a `Dirichlet` or `Neumann`)."""
        problems: list[str] = []
        if bc.value is None:  # the voltage of an electrode, which is checked there
            return problems
        kind = value_kind(bc.value)
        if kind not in self.field_values:
            problems.append(f"{who}: a value given as {kind}")
        if isinstance(bc.value, Waveform) and bc.value.kind not in self.waveforms:
            problems.append(f"{who}: a {bc.value.kind} waveform")
        if bc.is_time_dependent and not self.time_dependent_fields:
            problems.append(f"{who}: a time-dependent value")
        return problems

    def problems(self, case: Case) -> list[str]:
        """Return each feature of ``case`` the code does not support, as a sentence.

        Parameters
        ----------
        case : Case
            The case to check.

        Returns
        -------
        list of str
            One sentence per unsupported feature.
        """
        problems: list[str] = []
        if case.equations not in self.equations:
            problems.append(
                f"the {case.equations} equations (supported: {list(self.equations)})"
            )
        domain = case.domain
        if domain.ndim not in self.ndim:
            problems.append(f"{domain.ndim} axes (supported: {list(self.ndim)})")
        if case.nvel not in self.nvel:
            problems.append(
                f"{case.nvel} velocity components (supported: {list(self.nvel)})"
            )
        if domain.coordinates not in self.coordinates:
            problems.append(f"{domain.coordinates} coordinates")
        if case.field_bcs is not None:
            for axis in case.field_bcs.axes:
                for side, bc in zip(SIDES, case.field_bcs.pair(axis), strict=True):
                    face = f"field boundary {axis}/{side}"
                    if bc.bc_type not in self.field_bcs:
                        problems.append(f"{face}: {bc.bc_type}")
                        continue
                    if bc.bc_type in ("periodic", "axis", "absorbing"):
                        continue
                    problems += self._field_value_problems(bc, face)
        problems += self._particle_bc_problems(case.particle_bcs, "")
        if case.external_field is not None:
            for name, external in case.external_field.fields.items():
                if external.kind not in self.external_fields:
                    problems.append(f"external {name} field: given as {external.kind}")
                if external.is_time_dependent and not self.time_dependent_fields:
                    problems.append(f"external {name} field: a time-dependent value")
        for gas in case.backgrounds:
            if not self.backgrounds:
                problems.append(f"background {gas.name!r}: a background gas")
            elif gas.profile is not None and not self.background_profiles:
                problems.append(f"background {gas.name!r}: a density profile")
        for item in case.collisions:
            if item.type not in self.collisions:
                problems.append(
                    f"species {item.species!r}: {item.type} collisions with {item.background!r}"
                )
        for source in case.sources:
            if source.kind not in self.sources:
                problems.append(f"species {source.species!r}: a {source.kind} source")
            elif getattr(source, "pair", None) is not None and not self.source_pairs:
                problems.append(f"species {source.species!r}: a source in a pair")
        for item in case.objects:
            who = f"object {item.name!r}"
            if not self.objects:
                problems.append(f"{who}: an object in the domain")
                continue
            if item.shape is not None and item.shape.kind not in self.shapes:
                problems.append(f"{who}: the shape {item.shape.kind}")
            if item.field_bc is not None:
                problems += self._field_value_problems(item.field_bc, who)
            if item.particle_bc.value not in self.particle_bcs:
                problems.append(f"{who}: particle boundary {item.particle_bc.value}")
        for electrode in case.electrodes:
            who = f"electrode {electrode.name!r}"
            if not self.electrodes:
                problems.append(f"{who}: an electrode")
                continue
            problems += self._field_value_problems(electrode.generator, who)
            if electrode.circuit is not None and not self.circuits:
                problems.append(f"{who}: a circuit")
        for species in case.species:
            who = f"species {species.name!r}"
            problems += self._particle_bc_problems(species.particle_bcs, f"{who}: ")
            if species.is_custom and not self.custom_species:
                problems.append(f"{who}: a custom species (no particle)")
            loading = species.loading
            if loading is None:
                continue
            if loading.quiet and not self.quiet_start:
                problems.append(f"{who}: a quiet start")
            if loading.perturbations and not self.perturbations:
                problems.append(f"{who}: density perturbations")
            if loading.temperature_perturbations and not self.temperature_perturbations:
                problems.append(f"{who}: temperature perturbations")
            if loading.jitter and not self.jitter:
                problems.append(f"{who}: jitter")
            if loading.region is not None and not self.loading_region:
                problems.append(f"{who}: a loading region")
        return problems

    def check(self, case: Case) -> None:
        """Raise `UnsupportedError` listing every unsupported feature of ``case``.

        Parameters
        ----------
        case : Case
            The case to check.

        Raises
        ------
        UnsupportedError
            If the code lacks a feature of the case.
        """
        problems = self.problems(case)
        if problems:
            raise UnsupportedError(self.code, problems)


def named_capabilities() -> dict[str, Capabilities]:
    """Return the code profiles registered under the `CODES_GROUP` entry-point group.

    A code package declares its profile once in its ``pyproject.toml``::

        [project.entry-points."plasma_params.capabilities"]
        sapic = "sapic:CAPABILITIES"

    Returns
    -------
    dict of str to Capabilities
        The profiles by the name of their entry point.

    Raises
    ------
    TypeError
        If an entry point loads anything other than a `Capabilities`.
    """
    from importlib.metadata import entry_points

    profiles: dict[str, Capabilities] = {}
    for point in entry_points(group=CODES_GROUP):
        profile = point.load()
        if not isinstance(profile, Capabilities):
            raise TypeError(
                f"entry point {point.name!r} loads {type(profile).__name__}, "
                "not a Capabilities profile"
            )
        profiles[point.name] = profile
    return profiles


def capabilities_for(name: str) -> Capabilities:
    """Return the `Capabilities` profile called ``name``.

    Parameters
    ----------
    name : str
        A registered `CODES_GROUP` entry point, or a ``module:attribute`` path to a
        `Capabilities` object (for a profile in an importable local module).

    Returns
    -------
    Capabilities
        The profile.

    Raises
    ------
    ValueError
        If `name` matches neither or does not load a `Capabilities`.
    TypeError
        If a registered entry point does not load a `Capabilities`.
    """
    if ":" in name:
        module_name, _, attribute = name.partition(":")
        if not module_name or not attribute:
            raise ValueError(f"unknown code {name!r}")
        try:
            module = importlib.import_module(module_name)
            profile = getattr(module, attribute)
        except (ImportError, AttributeError) as error:
            raise ValueError(f"unknown code {name!r}: {error}") from error
    else:
        profiles = named_capabilities()
        if name not in profiles:
            known = ", ".join(sorted(profiles)) or "none registered"
            raise ValueError(
                f"unknown code {name!r}; registered codes: {known} "
                "(or give module:attribute)"
            )
        profile = profiles[name]
    if not isinstance(profile, Capabilities):
        raise ValueError(
            f"code {name!r} is a {type(profile).__name__}, not a Capabilities profile"
        )
    return profile
