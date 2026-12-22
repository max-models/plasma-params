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

if TYPE_CHECKING:
    from plasma_params.case import Case

FIELD_BC_TYPES = ("dirichlet", "neumann", "periodic", "axis")
FIELD_VALUE_KINDS = ("constant", "expression", "profile", "waveform")


class UnsupportedError(ValueError):
    """A case uses features its code does not support; ``problems`` lists them."""

    def __init__(self, code: str, problems: list[str]) -> None:
        """Keep the code and its problems, and say them in the message."""
        self.code = code
        self.problems = problems
        lines = "\n".join(f"  - {problem}" for problem in problems)
        super().__init__(f"{code} does not support:\n{lines}")


def value_kind(value: Any) -> str:
    """Return the kind of a boundary value: constant, expression, profile or waveform."""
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

    ``ndim`` and ``nvel`` are the numbers of axes and velocity components, ``coordinates``,
    ``field_bcs`` (dirichlet, neumann, periodic), ``field_values`` (constant, expression,
    profile, waveform), ``waveforms`` (the `Waveform` kinds: dc, rf, dcrf, multi_frequency,
    pulse, ramp) and ``particle_bcs`` (the `ParticleBC` names) the kinds it takes;
    ``time_dependent_fields``, ``quiet_start``, ``perturbations``, ``jitter`` and
    ``custom_species`` (a species without a particle) switch features.
    """

    code: str
    ndim: tuple[int, ...] = (1, 2, 3)
    nvel: tuple[int, ...] = (1, 2, 3)
    coordinates: tuple[str, ...] = ("cartesian", "cylindrical")
    field_bcs: tuple[str, ...] = FIELD_BC_TYPES
    field_values: tuple[str, ...] = FIELD_VALUE_KINDS
    waveforms: tuple[str, ...] = WAVEFORM_KINDS
    time_dependent_fields: bool = True
    particle_bcs: tuple[str, ...] = field(
        default_factory=lambda: tuple(bc.value for bc in ParticleBC)
    )
    quiet_start: bool = True
    perturbations: bool = True
    jitter: bool = True
    custom_species: bool = True

    def __post_init__(self) -> None:
        """Store the lists as tuples and check the names."""
        for name in ("ndim", "nvel"):
            object.__setattr__(self, name, _integers(getattr(self, name), name))
        for name in ("coordinates", "field_bcs", "field_values", "waveforms"):
            object.__setattr__(self, name, _names(getattr(self, name), name))
        particle_bcs = tuple(
            ParticleBC(bc).value for bc in _names(self.particle_bcs, "particle_bcs")
        )
        object.__setattr__(self, "particle_bcs", particle_bcs)
        for name, known in (
            ("field_bcs", FIELD_BC_TYPES),
            ("field_values", FIELD_VALUE_KINDS),
            ("waveforms", WAVEFORM_KINDS),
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

    def problems(self, case: Case) -> list[str]:
        """Return each feature of ``case`` the code does not support, as a sentence."""
        problems: list[str] = []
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
                    if bc.bc_type in ("periodic", "axis"):
                        continue
                    kind = value_kind(bc.value)
                    if kind not in self.field_values:
                        problems.append(f"{face}: a value given as {kind}")
                    if (
                        isinstance(bc.value, Waveform)
                        and bc.value.kind not in self.waveforms
                    ):
                        problems.append(f"{face}: a {bc.value.kind} waveform")
                    if bc.is_time_dependent and not self.time_dependent_fields:
                        problems.append(f"{face}: a time-dependent value")
        problems += self._particle_bc_problems(case.particle_bcs, "")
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
            if loading.jitter and not self.jitter:
                problems.append(f"{who}: jitter")
        return problems

    def check(self, case: Case) -> None:
        """Raise `UnsupportedError` listing every unsupported feature of ``case``."""
        problems = self.problems(case)
        if problems:
            raise UnsupportedError(self.code, problems)
