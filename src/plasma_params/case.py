"""A whole run: the parameter groups together, checked against each other.

::

    case = Case(
        domain=Domain(ndim=1, upper_bound="2 cm"),
        timing=Timing(dt="10 ps", t_end="100 ns"),
        species=[Species("e-", number_density="1e15 m^-3", temperature="3 eV")],
        field_bcs=FieldBCs.grounded(1),
        particle_bcs=ParticleBCs.absorbing(1),
    )
    case.check(capabilities)        # what the code supports (`Capabilities`)
    case.check_resolution(dx=1e-4)  # the plasma scales against the grid and the time step

A code with its own groups (a `Domain` with a resolution) subclasses `Case` and sets
``group_classes``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from plasma_params._types import ConfigDict
from plasma_params.background import BackgroundGas
from plasma_params.base import Params
from plasma_params.boundary import Axis, FieldBCs, ParticleBC, ParticleBCs, Periodic
from plasma_params.boundary.values import AXES, SIDES
from plasma_params.domain import Domain, UniformGrid
from plasma_params.external_field import ExternalField
from plasma_params.normalization import Normalization
from plasma_params.objects import CaseObject
from plasma_params.output import Output
from plasma_params.rng import RandomParams
from plasma_params.scales import ResolutionIssue, ResolutionResult
from plasma_params.schema import SCHEMA_VERSION, YAML_SCHEMA_HEADER
from plasma_params.sources import Source, SurfaceSource
from plasma_params.species import Species
from plasma_params.timing import Timing

if TYPE_CHECKING:
    from plasma_params.capabilities import Capabilities
    from plasma_params.summary import CaseSummary

#: the groups of a case and their classes, in the order of the file form
GROUP_CLASSES: dict[str, type[Params]] = {
    "domain": Domain,
    "normalization": Normalization,
    "timing": Timing,
    "field_bcs": FieldBCs,
    "particle_bcs": ParticleBCs,
    "external_field": ExternalField,
    "random": RandomParams,
    "output": Output,
}


def _check_gas_pair(path: str, tokens: list[str], gas: dict[str, Any]) -> None:
    """Raise if ``path`` sets the one of a gas's pressure and density that follows."""
    pair = {"pressure": "number_density", "number_density": "pressure"}
    if len(tokens) == 3 and tokens[0] == "backgrounds" and tokens[2] in pair:
        given = pair[tokens[2]]
        if given in gas:
            raise ValueError(
                f"path {path!r}: the background is given by its {given}, and "
                f"{tokens[2]} follows from pressure = number_density * k_B * temperature; "
                f"replace {given}"
            )


def _assign_path(data: Any, path: str, value: Any) -> None:
    """Replace the value at the dotted ``path`` of the file form ``data`` in place.

    A step into a mapping is a key; a step into a sequence is a non-negative index or the
    name of an item (its ``name``, else its ``particle``, or the ``species`` of a source).
    """
    if not isinstance(path, str):
        raise TypeError(f"a replace path is a string, got {path!r}")
    tokens = path.split(".")
    if not path or any(not token for token in tokens):
        raise ValueError(f"path {path!r} must be dotted non-empty keys and indices")
    current = data
    for position, token in enumerate(tokens):
        last = position == len(tokens) - 1
        if isinstance(current, dict):
            if token not in current:
                _check_gas_pair(path, tokens, current)
                known = sorted(str(key) for key in current)
                raise KeyError(
                    f"unknown path {path!r}: no key {token!r}; known: {known}"
                )
            if last:
                current[token] = value
            else:
                current = current[token]
        elif isinstance(current, list):
            if token.isdigit() or (token.startswith("-") and token[1:].isdigit()):
                index = int(token)
                if index < 0 or index >= len(current):
                    raise ValueError(
                        f"path {path!r}: index {token!r} is out of range for "
                        f"{len(current)} items"
                    )
            else:
                labels = [
                    item.get("name", item.get("particle", item.get("species")))
                    if isinstance(item, dict)
                    else None
                    for item in current
                ]
                matches = [i for i, label in enumerate(labels) if label == token]
                if not matches:
                    names = [label for label in labels if label is not None]
                    raise KeyError(
                        f"unknown path {path!r}: no item {token!r}; names: {names}"
                    )
                if len(matches) > 1:
                    raise ValueError(
                        f"path {path!r}: item {token!r} is ambiguous "
                        f"({len(matches)} matches)"
                    )
                index = matches[0]
            if last:
                current[index] = value
            else:
                current = current[index]
        else:
            raise TypeError(
                f"path {path!r}: cannot step into {token!r} "
                f"in a {type(current).__name__}"
            )


#: the required and optional keys of the provenance mapping written by `Case.to_file`
PROVENANCE_REQUIRED = ("code", "code_version", "plasma_params_version", "git_hash")
PROVENANCE_OPTIONAL = ("date",)
PROVENANCE_KEYS = (*PROVENANCE_REQUIRED, *PROVENANCE_OPTIONAL)


def _check_date(value: str) -> None:
    """Raise ValueError unless ``value`` is an ISO 8601 UTC date or datetime."""
    from datetime import datetime, timedelta

    text = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError as error:
        raise ValueError(
            f"provenance date {value!r} is not ISO 8601, e.g. 2026-01-02T03:04:05Z"
        ) from error
    if stamp.tzinfo is None and len(text) == 10:
        return  # a calendar date is taken as UTC
    if stamp.tzinfo is None or stamp.utcoffset() != timedelta(0):
        raise ValueError(
            f"provenance date {value!r} must be in UTC (a trailing Z or +00:00)"
        )


def _check_provenance(provenance: Mapping[str, Any]) -> ConfigDict:
    """Return the checked provenance mapping, preserving required keys then the date."""
    if not isinstance(provenance, Mapping):
        raise ValueError(f"provenance must be a mapping, got {provenance!r}")
    unknown = sorted(set(provenance) - set(PROVENANCE_KEYS))
    if unknown:
        raise ValueError(
            f"unknown provenance key(s) {unknown}; known: {list(PROVENANCE_KEYS)}"
        )
    missing = [key for key in PROVENANCE_REQUIRED if key not in provenance]
    if missing:
        raise ValueError(f"provenance misses required key(s) {missing}")
    checked: ConfigDict = {}
    for key in PROVENANCE_KEYS:
        if key not in provenance:
            continue
        value = provenance[key]
        if not isinstance(value, str) or not value:
            raise ValueError(
                f"provenance {key!r} must be a non-empty string, got {value!r}"
            )
        if key == "date":
            _check_date(value)
        checked[key] = value
    return checked


def _write_temporary(path: Path, text: str) -> Path:
    """Write ``text`` to a temporary file next to ``path`` and return its path."""
    import os
    import tempfile

    descriptor, name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


@dataclass
class Case(Params):
    """The parameter groups of a run, checked against each other.

    ``domain`` is required, a `Domain` or a `UniformGrid` (in the file form, a domain with
    ``num_gridpoints`` is read as one); ``species`` is a list of `Species` with distinct names, ``nvel``
    the number of velocity components (1 to 3). The checks: the boundary conditions are along
    exactly the axes of the domain; a periodic field axis has periodic particle faces on both
    sides, and two periodic particle faces a periodic field axis (one periodic particle face
    opposite another kind stays allowed); each loading fits ``ndim`` and ``nvel``; the
    expressions of ``external_field`` and the profiles of ``backgrounds`` use only axes of the
    domain. ``backgrounds`` is a list of `BackgroundGas` with distinct names; a gas may have the
    name of a species (its tracked atoms). ``sources`` is a list of `VolumeSource` and
    `SurfaceSource`: their species is one of the case, their region or face lies in the domain,
    and no face is periodic or the axis r = 0. Sources of the same species add. ``objects`` is a
    list of `CaseObject` with distinct names; the expression of a potential uses only axes of
    the domain.
    """

    #: the class of each group; a code with its own groups overrides entries
    group_classes: ClassVar[dict[str, type[Params]]] = GROUP_CLASSES

    domain: Any = None
    timing: Timing | None = None
    species: Sequence[Species] = field(default_factory=tuple)
    field_bcs: FieldBCs | None = None
    particle_bcs: ParticleBCs | None = None
    external_field: ExternalField | None = None
    backgrounds: Sequence[BackgroundGas] = field(default_factory=tuple)
    sources: Sequence[Source] = field(default_factory=tuple)
    objects: Sequence[CaseObject] = field(default_factory=tuple)
    random: RandomParams | None = None
    output: Output | None = None
    normalization: Normalization | None = None
    nvel: int = 3

    def normalize(self) -> None:
        """Read each group from its mapping, and store the species as a tuple.

        With a `Normalization`, plain numbers in the mappings of the physical groups are in
        its units and are converted to SI here; groups given as objects are already SI.
        """
        normalization = self.normalization
        if normalization is not None:
            if not isinstance(normalization, (dict, Normalization)):
                raise ValueError(
                    "normalization must be a mapping or Normalization, got "
                    f"{normalization!r}"
                )
            normalization = Normalization.from_value(normalization)
            self._set("normalization", normalization)
        for name, cls in self.group_classes.items():
            if name == "normalization":
                continue
            value = getattr(self, name)
            if normalization is not None and isinstance(value, dict):
                value = normalization.to_si_group(name, value)
            if cls is Domain and isinstance(value, dict) and "num_gridpoints" in value:
                cls = UniformGrid  # a domain with nodes, as a UniformGrid writes it
            self._set(name, cls.from_value(value))
        if self.domain is None:
            raise ValueError("a case needs a domain")
        species = self.species
        if normalization is not None and isinstance(species, (list, tuple)):
            species = [
                normalization.to_si_species(s) if isinstance(s, dict) else s
                for s in species
            ]
        if isinstance(species, (Species, dict)):
            raise TypeError("species is a list of Species or their mappings")
        self._set("species", tuple(Species.from_value(s) for s in species))
        backgrounds = self.backgrounds
        if not isinstance(backgrounds, (list, tuple)):
            raise TypeError(
                "backgrounds is a list of BackgroundGas or their mappings, got "
                f"{backgrounds!r}"
            )
        gases = []
        for gas in backgrounds:
            if gas is None:
                raise TypeError("backgrounds: an entry is a BackgroundGas, got None")
            if normalization is not None and isinstance(gas, dict):
                gas = normalization.to_si_background(gas)
            gases.append(BackgroundGas.from_value(gas))
        self._set("backgrounds", tuple(gases))
        given = self.sources
        if not isinstance(given, (list, tuple)):
            raise TypeError(
                "sources is a list of VolumeSource and SurfaceSource or their mappings, got "
                f"{given!r}"
            )
        sources = []
        for source in given:
            if source is None:
                raise TypeError("sources: an entry is a Source, got None")
            if normalization is not None and isinstance(source, dict):
                source = normalization.to_si_source(source)
            sources.append(Source.from_value(source))
        self._set("sources", tuple(sources))
        if not isinstance(self.objects, (list, tuple)):
            raise TypeError(
                f"objects is a list of CaseObject or their mappings, got {self.objects!r}"
            )
        objects = []
        for item in self.objects:
            if item is None:
                raise TypeError("objects: an entry is a CaseObject, got None")
            if normalization is not None and isinstance(item, dict):
                item = normalization.to_si_object(item)
            objects.append(CaseObject.from_value(item))
        self._set("objects", tuple(objects))
        if isinstance(self.nvel, bool) or int(self.nvel) != self.nvel:
            raise ValueError(f"nvel must be an integer, got {self.nvel!r}")
        self._set("nvel", int(self.nvel))

    def validate(self) -> None:
        """Check the groups against each other; one error lists every problem."""
        problems = self.problems()
        if problems:
            raise ValueError(
                "inconsistent case:\n" + "\n".join(f"  - {p}" for p in problems)
            )

    def _periodicity_problems(
        self, particle_bcs: ParticleBCs | None, who: str
    ) -> list[str]:
        """Return the axes where the field and ``particle_bcs`` disagree on periodicity."""
        if self.field_bcs is None or particle_bcs is None:
            return []
        problems = []
        for axis in self.field_bcs.axes:
            if axis not in particle_bcs.axes:
                continue
            field_periodic = isinstance(self.field_bcs.pair(axis)[0], Periodic)
            particle_periodic = all(
                bc == ParticleBC.PERIODIC for bc in particle_bcs.pair(axis)
            )
            if field_periodic != particle_periodic:
                problems.append(
                    f"axis {axis}: the field is "
                    f"{'' if field_periodic else 'not '}periodic, {who} "
                    f"{'are' if particle_periodic else 'are not'} periodic on both faces"
                )
        return problems

    def _axis_problems(self) -> list[str]:
        """Return problems of axis faces against the domain's coordinates and origin."""
        entries: list[tuple[str, str, str]] = []
        for name in ("field_bcs", "particle_bcs"):
            bcs = getattr(self, name)
            if bcs is None:
                continue
            for axis in bcs.axes:
                for side, bc in zip(SIDES, bcs.pair(axis), strict=True):
                    if isinstance(bc, Axis) or bc is ParticleBC.AXIS:
                        entries.append((name, axis, side))
        for s in self.species:
            own = s.particle_bcs
            if own is None:
                continue
            for axis in own.axes:
                for side, bc in zip(SIDES, own.pair(axis), strict=True):
                    if bc is ParticleBC.AXIS:
                        entries.append((f"species {s.name!r}", axis, side))
        problems: list[str] = []
        radial: set[str] = set()
        for who, axis, side in entries:
            face = f"{who}: axis face {axis}/{side}"
            if side != "min":
                problems.append(f"{face}: an axis face is only on the lower face")
                continue
            if self.domain.coordinates != "cylindrical":
                problems.append(
                    f"{face}: only in a cylindrical domain, got "
                    f"{self.domain.coordinates!r}"
                )
                continue
            if axis not in self.domain.axes:
                problems.append(f"{face}: the domain has axes {list(self.domain.axes)}")
                continue
            index = AXES.index(axis)
            if self.domain.lower_bound[index] != 0.0:
                problems.append(
                    f"{face}: needs lower_bound 0 on axis {axis}, got "
                    f"{self.domain.lower_bound[index]}"
                )
            radial.add(axis)
        if len(radial) > 1:
            problems.append(
                f"axis faces on more than one radial axis: {sorted(radial)}"
            )
        return problems

    @property
    def radial_axis(self) -> int | None:
        """Return the radial axis index implied by axis faces, or ``None``."""
        found: set[int] = set()
        for bcs in (self.field_bcs, self.particle_bcs):
            if bcs is not None:
                index = getattr(bcs, "radial_axis", None)
                if index is not None:
                    found.add(index)
        for species in self.species:
            own = species.particle_bcs
            if own is not None:
                index = getattr(own, "radial_axis", None)
                if index is not None:
                    found.add(index)
        if len(found) > 1:
            raise ValueError(
                f"axis faces on more than one radial axis: {sorted(found)}"
            )
        return next(iter(found), None)

    def _is_periodic(self, source: SurfaceSource, species: Species | None) -> bool:
        """Return whether the field or the particles are periodic at the face of ``source``."""
        axis, side = source.axis, SIDES.index(source.side)
        if self.field_bcs is not None and axis in self.field_bcs.axes:
            if isinstance(self.field_bcs.pair(axis)[side], Periodic):
                return True
        particle_bcs = self.particle_bcs
        own = None if species is None else species.particle_bcs
        for bcs in (own, particle_bcs):  # the first that sets the face holds
            if bcs is not None and axis in bcs.axes:
                condition = bcs.pair(axis)[side]
                if condition is not None:
                    return condition is ParticleBC.PERIODIC
        return False

    def _source_problems(self, source: Source) -> list[str]:
        """Return why ``source`` does not fit the species, the domain and its faces."""
        problems = source.problems(self.domain)
        species = next((s for s in self.species if s.name == source.species), None)
        if species is None:
            names = [s.name for s in self.species]
            problems.append(
                f"no species {source.species!r} for the {source.kind} source; the case has "
                f"{names}"
            )
        else:
            try:
                if source.loading is not None:
                    source.loading.check(source.species, self.domain.ndim, self.nvel)
                source.distribution_over(species)
            except ValueError as error:
                problems.append(str(error))
        if not isinstance(source, SurfaceSource) or source.axis not in self.domain.axes:
            return problems
        face = f"{source.kind} source of {source.species!r}: face {source.face}"
        if self._is_periodic(source, species):
            problems.append(f"{face} is periodic, no particles enter there")
        if self.domain.coordinates == "cylindrical":
            try:
                radial_axis = self.radial_axis
            except ValueError:  # more than one, reported by `_axis_problems`
                radial_axis = None
            if radial_axis is not None and radial_axis == AXES.index(source.axis):
                if source.side == "min" and self.domain.lower_bound[radial_axis] == 0.0:
                    problems.append(f"{face} is the axis r = 0, without an area")
        return problems

    def problems(self) -> list[str]:
        """Return each inconsistency between the groups, as a sentence."""
        problems: list[str] = []
        axes = self.domain.axes
        if self.nvel not in (1, 2, 3):
            problems.append(f"nvel is 1, 2 or 3, got {self.nvel}")
        for name in ("field_bcs", "particle_bcs"):
            bcs = getattr(self, name)
            if bcs is not None and bcs.axes != axes:
                problems.append(
                    f"{name} are along {list(bcs.axes)}, the domain has {list(axes)}"
                )
        if self.particle_bcs is not None and not self.particle_bcs.is_complete:
            problems.append(
                f"particle_bcs leave faces unset: {self.particle_bcs.unset_faces}"
            )
        problems += self._periodicity_problems(self.particle_bcs, "the particles")
        for s in self.species:
            own = s.particle_bcs
            if own is None:
                continue
            outside = sorted(set(own.axes) - set(axes))
            if outside:
                problems.append(
                    f"species {s.name!r}: particle_bcs along {outside}, the domain has "
                    f"{list(axes)}"
                )
            elif self.particle_bcs is not None:
                problems += self._periodicity_problems(
                    own.over(self.particle_bcs), f"species {s.name!r}"
                )
        names = [s.name for s in self.species]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            problems.append(f"species names must differ, repeated: {repeated}")
        for s in self.species:
            if s.loading is not None:
                try:
                    s.loading.check(s.name, self.domain.ndim, self.nvel)
                except ValueError as error:
                    problems.append(str(error))
        if self.external_field is not None:
            problems += self.external_field.problems(axes)
        names = [gas.name for gas in self.backgrounds]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            problems.append(f"background names must differ, repeated: {repeated}")
        for gas in self.backgrounds:
            problems += gas.problems(axes)
        for index, source in enumerate(self.sources):
            problems += [f"sources.{index}: {p}" for p in self._source_problems(source)]
        names = [item.name for item in self.objects]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            problems.append(f"object names must differ, repeated: {repeated}")
        for item in self.objects:
            problems += item.problems(axes)
        problems += self._axis_problems()
        return problems

    def species_named(self, name: str) -> Species:
        """Return the species called ``name``."""
        for s in self.species:
            if s.name == name:
                return s
        raise KeyError(
            f"no species {name!r}; the case has {[s.name for s in self.species]}"
        )

    def object_named(self, name: str) -> CaseObject:
        """Return the object called ``name``."""
        for item in self.objects:
            if item.name == name:
                return item
        raise KeyError(
            f"no object {name!r}; the case has {[item.name for item in self.objects]}"
        )

    def check(self, capabilities: Capabilities) -> None:
        """Raise `UnsupportedError` unless the code of ``capabilities`` supports the case."""
        capabilities.check(self)

    def max_magnetic_field(self) -> float | None:
        """Return the largest external ``|B|`` [T], or ``None`` without a magnetic field.

        nan when it is not known here: a field map, a time-dependent expression, or an
        expression without a `UniformGrid` or not finite on its nodes
        (`VectorField.max_magnitude`).
        """
        if self.external_field is None or self.external_field.magnetic is None:
            return None
        return self.external_field.magnetic.max_magnitude(self.domain, self.field_bcs)

    def resolution_report(
        self,
        dx: float | Sequence[float] | None = None,
        dt: float | None = None,
        radial_axis: int | None = None,
        **options: Any,
    ) -> list[ResolutionResult]:
        """Return every resolution criterion, with its pass, warning or failure status.

        ``dx`` defaults to the node spacing of a `UniformGrid` domain (periodic along the
        periodic field axes); ``dt`` [s] defaults to the timing's; ``options`` go to
        `plasma_params.scales.resolution_report` (``magnetic_field``, ``electromagnetic``,
        the limits). ``magnetic_field`` defaults to the largest ``|B|`` of ``external_field``
        (`max_magnetic_field`); where that is not known, its criteria are warnings of value nan.
        """
        from plasma_params.scales import resolution_report

        if options.get("magnetic_field") is None:
            magnetic_field = self.max_magnetic_field()
            if magnetic_field is not None and math.isnan(magnetic_field):
                options["unknown_magnetic_field"] = True
            elif magnetic_field:  # a zero field has no criterion
                options["magnetic_field"] = magnetic_field

        if dx is None:
            if not isinstance(self.domain, UniformGrid):
                raise ValueError(
                    "check_resolution needs dx: the domain is not a UniformGrid"
                )
            dx = self.domain.node_spacing(self.field_bcs)
        if dt is None:
            if self.timing is None:
                raise ValueError("check_resolution needs dt: the case has no timing")
            dt = self.timing.dt
        assert dt is not None
        if self.domain.coordinates == "cylindrical":
            if radial_axis is None:
                radial_axis = self.radial_axis
            if radial_axis is None:
                raise ValueError(
                    "a cylindrical resolution check needs radial_axis: set an Axis face "
                    "or pass radial_axis"
                )
            self.domain.volume(radial_axis=radial_axis)
            index = radial_axis
            if isinstance(dx, (int, float)):
                spacing = (float(dx),) * self.domain.ndim
            else:
                spacing = tuple(float(d) for d in dx)
                if len(spacing) != self.domain.ndim:
                    raise ValueError(
                        f"dx needs 1 or {self.domain.ndim} values, got {len(spacing)}"
                    )
            r_lo, r_hi = (
                self.domain.lower_bound[index],
                self.domain.upper_bound[index],
            )
            radial_bounds = (max(r_lo, r_hi - spacing[index]), r_hi)
            options["radial_axis"] = radial_axis
            options["radial_bounds"] = radial_bounds
        return resolution_report(
            self.species, dx, dt, ndim=self.domain.ndim, nvel=self.nvel, **options
        )

    def check_resolution(
        self,
        dx: float | Sequence[float] | None = None,
        dt: float | None = None,
        radial_axis: int | None = None,
        **options: Any,
    ) -> list[ResolutionIssue]:
        """Return the resolution criteria the grid spacing ``dx`` [m] breaches.

        ``dx`` defaults to the node spacing of a `UniformGrid` domain (periodic along the
        periodic field axes); ``dt`` [s] defaults to the timing's; ``options`` go to
        `plasma_params.scales.resolution_report` (``magnetic_field``, by default that of
        ``external_field``, ``electromagnetic``, the limits). A criterion that cannot be
        evaluated here is a warning of `resolution_report`, not an issue.
        """
        return [
            ResolutionIssue(r.criterion, r.species, r.value, r.limit)
            for r in self.resolution_report(
                dx=dx, dt=dt, radial_axis=radial_axis, **options
            )
            if r.status == "failure"
        ]

    def summary(
        self,
        code: Capabilities | str | None = None,
        *,
        dx: float | Sequence[float] | str | None = None,
        dt: float | str | None = None,
        magnetic_field: float | str | None = None,
        electromagnetic: bool = False,
        radial_axis: int | None = None,
        **options: Any,
    ) -> CaseSummary:
        """Return a `plasma_params.summary.CaseSummary` of the case.

        The scales of each species, the margins of the resolution criteria for ``dx``
        [m] and ``dt`` [s] (also unit strings; defaults from the grid and timing), and the
        features the ``code`` `Capabilities` (or its registered name) lacks. See
        `plasma_params.summary.summarize`.
        """
        from plasma_params.summary import summarize

        return summarize(
            self,
            code=code,
            dx=dx,
            dt=dt,
            magnetic_field=magnetic_field,
            electromagnetic=electromagnetic,
            radial_axis=radial_axis,
            **options,
        )

    @classmethod
    def json_schema(cls) -> ConfigDict:
        """Return the schema of the file form: each group's schema under its key."""
        properties: ConfigDict = {
            "schema_version": {"const": SCHEMA_VERSION},
            **{name: group.json_schema() for name, group in cls.group_classes.items()},
        }
        if cls.group_classes["domain"] is Domain:
            properties["domain"] = {
                "anyOf": [Domain.json_schema(), UniformGrid.json_schema()]
            }
        properties["species"] = {"type": "array", "items": Species.json_schema()}
        properties["backgrounds"] = {
            "type": "array",
            "items": BackgroundGas.json_schema(),
        }
        properties["sources"] = {"type": "array", "items": Source.json_schema()}
        properties["objects"] = {"type": "array", "items": CaseObject.json_schema()}
        properties["nvel"] = {"enum": [1, 2, 3], "default": 3}
        return {
            "type": "object",
            "title": "Case",
            "description": "The parameter groups of a run.",
            "properties": properties,
            "required": ["schema_version", "domain"],
            "additionalProperties": False,
        }

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form: each group's, without the absent ones.

        It starts with ``schema_version`` (the current version of the file form). With a
        `Normalization`, the physical groups are written in its units (plain numbers); a
        case without one is written in SI.
        """
        params: ConfigDict = {"schema_version": SCHEMA_VERSION}
        for name in self.group_classes:
            group = getattr(self, name)
            if group is not None:
                params[name] = group.to_dict()
        if self.species:
            params["species"] = [s.to_dict() for s in self.species]
        if self.backgrounds:
            params["backgrounds"] = [gas.to_dict() for gas in self.backgrounds]
        if self.sources:
            params["sources"] = [source.to_dict() for source in self.sources]
        if self.objects:
            params["objects"] = [item.to_dict() for item in self.objects]
        params["nvel"] = self.nvel
        if self.normalization is not None:
            params = self.normalization.from_si_case(params)
        return params

    @classmethod
    def from_dict(cls, params: ConfigDict) -> Case:
        """Read the file form of the case: check and strip ``schema_version`` first.

        A missing or unknown ``schema_version`` raises ``ValueError`` naming the version
        found and the expected one.
        """
        if not isinstance(params, Mapping):
            raise TypeError(f"Case needs a mapping, got {params!r}")
        data = dict(params)
        missing = object()
        found = data.pop("schema_version", missing)
        if found is missing:
            raise ValueError(
                f"missing schema_version: found missing, expected {SCHEMA_VERSION!r}"
            )
        if isinstance(found, bool) or found != SCHEMA_VERSION:
            raise ValueError(
                f"unknown schema_version: found {found!r}, expected {SCHEMA_VERSION!r}"
            )
        return super().from_dict(data)

    def replace(self, path: str, value: Any) -> Case:
        """Return a new case with the parameter at the dotted ``path`` set to ``value``.

        ``path`` names an entry of the case's configuration-file form: keys of mappings,
        non-negative indices of sequences, or the name of a species, a background gas,
        an object or the only source of a species in a sequence, e.g. ``"species.e.temperature"``, ``"species.0.temperature"`` or
        ``"timing.dt"``. The new case is validated like one read from a file; the original
        case is not changed.
        """
        from copy import deepcopy

        data = deepcopy(self.to_dict())
        _assign_path(data, path, value)
        try:
            return type(self).from_dict(data)
        except ValueError as error:
            raise ValueError(f"path {path!r}: {error}") from error
        except TypeError as error:
            raise TypeError(f"path {path!r}: {error}") from error

    def to_file(
        self, path: str | Path, provenance: Mapping[str, Any] | None = None
    ) -> Path:
        """Write the case to the YAML file ``path`` and return it.

        The file starts with :data:`plasma_params.schema.YAML_SCHEMA_HEADER`, pointing at
        the published schema, and starts its data with ``schema_version``. With
        ``provenance``, a mapping of run metadata, write it in the sibling
        ``<stem>.provenance.yaml``: required keys ``code``, ``code_version``,
        ``plasma_params_version`` and ``git_hash``, optional ``date`` (ISO 8601, UTC); all
        values are strings. Invalid provenance raises ``ValueError`` before any file is
        written.
        """
        import os

        import yaml

        path = Path(path)
        text = (
            f"{YAML_SCHEMA_HEADER}\n{yaml.safe_dump(self.to_dict(), sort_keys=False)}"
        )
        checked = None if provenance is None else _check_provenance(provenance)
        provenance_path = (
            None if checked is None else path.with_name(f"{path.stem}.provenance.yaml")
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        case_tmp = _write_temporary(path, text)
        provenance_tmp = None
        try:
            if checked is not None:
                assert provenance_path is not None
                provenance_tmp = _write_temporary(
                    provenance_path, yaml.safe_dump(checked, sort_keys=False)
                )
                os.replace(provenance_tmp, provenance_path)
            os.replace(case_tmp, path)
        except BaseException:
            case_tmp.unlink(missing_ok=True)
            if provenance_tmp is not None:
                provenance_tmp.unlink(missing_ok=True)
            if (
                checked is not None
                and provenance_path is not None
                and (provenance_path.is_file() or provenance_path.is_symlink())
            ):
                provenance_path.unlink(missing_ok=True)
            raise
        return path

    @classmethod
    def from_file(cls, path: str | Path) -> Case:
        """Read a case from the YAML file ``path`` (see :meth:`to_file`).

        A malformed YAML file, an unknown field or an inconsistent case raises an error
        that names the file.
        """
        import yaml

        path = Path(path)
        try:
            with path.open(encoding="utf-8") as file:
                data = yaml.safe_load(file)
        except yaml.YAMLError as error:
            raise yaml.YAMLError(f"{path}: {error}") from error
        if not isinstance(data, dict):
            raise ValueError(f"{path}: a case file holds a mapping, got {data!r}")
        try:
            return cls.from_dict(data)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise type(error)(f"{path}: {error}") from error
