"""A whole run: the parameter groups together, checked against each other.

::

    case = Case(
        domain=Domain(ndim=1, upper_bound="2 cm"),
        timing=Timing(dt="10 ps", t_end="100 ns"),
        species=[Species("e-", number_density="1e15 m^-3", temperature="3 eV")],
        field_bcs=Dirichlet(0.0),
        particle_bcs=Kill(),
    )
    case.check(capabilities)        # what the code supports (`Capabilities`)
    case.check_resolution(dx=1e-4)  # the plasma scales against the grid and the time step

A code with its own groups (a `Domain` with a resolution) subclasses `Case` and sets
``group_classes``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from plasma_params._types import ConfigDict
from plasma_params.background import BackgroundGas
from plasma_params.base import Params
from plasma_params.boundary import (
    Absorbing,
    Axis,
    AxisConditions,
    Dirichlet,
    FieldBCs,
    ParticleBC,
    ParticleBCs,
    Periodic,
)
from plasma_params.boundary.values import AXES, SIDES
from plasma_params.collisions import Collision
from plasma_params.domain import Domain, UniformGrid
from plasma_params.electrodes import AREA_TOLERANCE, Electrode, same_voltage
from plasma_params.equations import EQUATIONS
from plasma_params.external_field import ExternalField
from plasma_params.normalization import Normalization
from plasma_params.objects import CaseObject
from plasma_params.output import Output
from plasma_params.rng import RandomParams
from plasma_params.scales import ResolutionIssue, ResolutionResult
from plasma_params.schema import SCHEMA_VERSION, YAML_SCHEMA_HEADER
from plasma_params.sources import Source, SurfaceSource, VolumeSource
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


def _own_settings(codes: Any) -> dict[str, dict[str, Any]]:
    """Return a copy of the ``codes`` of a case: a mapping of settings for each code."""
    from copy import deepcopy

    if not isinstance(codes, Mapping):
        raise TypeError(f"codes is a mapping by the name of the code, got {codes!r}")
    for name, settings in codes.items():
        if not isinstance(name, str) or not name:
            raise TypeError(f"codes: a key is the name of a code, got {name!r}")
        if not isinstance(settings, Mapping):
            raise TypeError(f"codes.{name} is a mapping of settings, got {settings!r}")
    return {name: deepcopy(dict(settings)) for name, settings in codes.items()}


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


def _assign_path(data: Any, path: str, value: Any, *, create: bool = False) -> None:
    """Replace the value at the dotted ``path`` of the file form ``data`` in place.

    A step into a mapping is a key; a step into a sequence is a non-negative index or the
    name of an item (its ``name``, else its ``particle``, or the ``species`` of a source).
    With `create`, a mapping gets the keys that it lacks.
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
            if create and not last and current.get(token) is None:
                current[token] = {}
            if token not in current and not create:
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


def _leave_out_third(data: dict[str, Any], changed_paths: Iterable[str]) -> None:
    """Remove from the timing of ``data`` what the changed ones of its three values replace.

    Two of the number of steps, the end and the time step say the third.
    """
    timing = data.get("timing")
    if not isinstance(timing, dict):
        return
    three = ("num_steps", "t_end", "dt")
    changed = [name for name in three if f"timing.{name}" in changed_paths]
    if changed and all(timing.get(name) is not None for name in three):
        for name in [name for name in three if name not in changed][:1]:
            del timing[name]


def _apply_changes(data: dict[str, Any], changes: Mapping[str, Any]) -> None:
    """Set the values of `changes`, by their dotted paths, in the file form ``data``."""
    for path, value in changes.items():
        _assign_path(data, path, value, create=True)
    _leave_out_third(data, changes)


def in_file(path: str | Path, error: Exception) -> Exception:
    """Return an error about a case file with the name of the file in front of its text.

    A code uses it for what it finds wrong itself in a file, after `read_case_file`.

    Parameters
    ----------
    path : str or Path
        The file.
    error : Exception
        The error, of a class that takes its message alone.

    Returns
    -------
    Exception
        One of the same class.
    """
    message = error.args[0] if isinstance(error, KeyError) else error
    return type(error)(f"{path}: {message}")


def _is_json(path: Path) -> bool:
    """Return whether a case file is JSON, by its name; the others are YAML."""
    return path.suffix.lower() == ".json"


def read_case_file(
    path: str | Path, changes: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Return what a case file holds, with other values for some of its parameters.

    Nothing is checked or filled in, so the result can be written to a file again.
    :meth:`Case.from_file` makes the case of it.

    Parameters
    ----------
    path : str or Path
        The YAML file, or a JSON file if its name ends in ``.json``.
    changes : mapping of str to object, optional
        The other values, as in :meth:`Case.from_file`. Default: none.

    Returns
    -------
    dict
        The file form of the case.

    Raises
    ------
    yaml.YAMLError
        If the file is not valid YAML; the message names the file, as those below.
    ValueError
        If the file is not valid JSON or does not hold a mapping, or a path of a change is
        malformed.
    KeyError
        If a change names an item that a list does not have.
    TypeError
        If a change steps into a plain value.

    Examples
    --------
    >>> from plasma_params.cases import case_file
    >>> data = read_case_file(case_file("two_stream"), {"timing.num_steps": 5})
    >>> data["timing"]
    {'dt': '0.4 ns', 'num_steps': 5}
    """
    import json

    import yaml

    path = Path(path)
    try:
        with path.open(encoding="utf-8") as file:
            data = json.load(file) if _is_json(path) else yaml.safe_load(file)
    except yaml.YAMLError as error:
        raise yaml.YAMLError(f"{path}: {error}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a case file holds a mapping, got {data!r}")
    try:
        _apply_changes(data, changes or {})
    except (KeyError, TypeError, ValueError) as error:
        raise in_file(path, error) from error
    return data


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

    Parameters
    ----------
    domain : Domain, UniformGrid or dict
        The domain, required; a mapping with ``num_gridpoints`` is read as a
        `UniformGrid`.
    timing : Timing or dict, optional
        The time axis.
    species : sequence of Species or dict, optional
        The species, with distinct names.
    field_bcs : FieldBCs, dict, condition or str, optional
        The conditions on the potential at the faces; one, ``Periodic()``, holds on every face.
    particle_bcs : ParticleBCs, dict, condition or str, optional
        What markers do at the faces; one, ``Kill()``, holds on every face.
    external_field : ExternalField or dict, optional
        The fields imposed from outside.
    backgrounds : sequence of BackgroundGas or dict, optional
        The background gases, with distinct names; a gas may have the name of a species
        (its tracked atoms).
    collisions : sequence of Collision or dict, optional
        The collision processes of the species with the background gases.
    sources : sequence of Source or dict, optional
        The particle sources, `VolumeSource` and `SurfaceSource`; those of the same
        species add.
    objects : sequence of CaseObject or dict, optional
        The solids inside the domain, with distinct names.
    electrodes : sequence of Electrode or dict, optional
        The electrodes, with distinct names, each on a face or an object of its own.
    random : RandomParams or dict, optional
        The random numbers.
    output : Output or dict, optional
        What the run records.
    normalization : Normalization or dict, optional
        The reference scales; with them, plain numbers in the mappings of the physical
        groups are in normalized units.
    equations : str, optional
        The equations of the run, one of `EQUATIONS`: ``electrostatic`` (the default),
        ``darwin``, ``maxwell`` or ``poisson``. A code that does not have them refuses the case
        (`Capabilities.equations`). How they are solved is each code's own.
    nvel : int, optional
        The number of velocity components, 1 to 3; default 3.
    codes : mapping of str to dict, optional
        The settings that only one code has (its scheme, its solver), by the name of the
        code, as plain data. A code reads its own and leaves out those of the others, so
        what changes the physics belongs in the groups above. Plain numbers are never in
        normalized units here.

    Notes
    -----
    The checks (`problems`):

    * the boundary conditions are along exactly the axes of the domain;
    * an absorbing field face needs the ``maxwell`` equations;
    * a periodic field axis has periodic particle faces on both sides, and two periodic
      particle faces a periodic field axis (one periodic particle face opposite another kind
      stays allowed);
    * each loading fits ``ndim`` and ``nvel``;
    * the expressions of ``external_field``, the profiles of ``backgrounds`` and the
      potentials of ``objects`` use only axes of the domain;
    * the shape of an object has as many axes as the domain;
    * a collision names species of the case and one of its ``backgrounds``, and the
      names of the collisions of a species differ;
    * sources with the same ``pair`` are of different species, and have the same rate density
      and region;
    * the species of a source is one of the case, its region or face lies in the domain, and
      its face is not periodic or the axis r = 0;
    * the face of an electrode is not periodic or the axis r = 0, and what the face or the
      object says of its potential is nothing or the voltage of the electrode;
    * a Dirichlet face without a value has an electrode.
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
    collisions: Sequence[Collision] = field(default_factory=tuple)
    sources: Sequence[Source] = field(default_factory=tuple)
    objects: Sequence[CaseObject] = field(default_factory=tuple)
    electrodes: Sequence[Electrode] = field(default_factory=tuple)
    random: RandomParams | None = None
    output: Output | None = None
    normalization: Normalization | None = None
    equations: str = "electrostatic"
    nvel: int = 3
    codes: Mapping[str, dict[str, Any]] = field(default_factory=dict)

    def normalize(self) -> None:
        """Read each group from its mapping, and store the species as a tuple.

        With a `Normalization`, plain numbers in the mappings of the physical groups are in
        its units and are converted to SI here; groups given as objects are already SI.
        """
        if self.domain is None:
            raise ValueError("a case needs a domain")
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
            if issubclass(cls, AxisConditions) and self.domain is not None:
                # one condition holds on every face, and the domain knows the axes
                self._set(name, cls.for_box(value, self.domain.ndim))
            else:
                self._set(name, cls.from_value(value))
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
        if not isinstance(self.collisions, (list, tuple)):
            raise TypeError(
                "collisions is a list of Collision or their mappings, got "
                f"{self.collisions!r}"
            )
        if any(item is None for item in self.collisions):
            raise TypeError("collisions: an entry is a Collision, got None")
        self._set("collisions", tuple(Collision.from_value(c) for c in self.collisions))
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
        if not isinstance(self.electrodes, (list, tuple)):
            raise TypeError(
                "electrodes is a list of Electrode or their mappings, got "
                f"{self.electrodes!r}"
            )
        electrodes = []
        for item in self.electrodes:
            if item is None:
                raise TypeError("electrodes: an entry is an Electrode, got None")
            if normalization is not None and isinstance(item, dict):
                item = normalization.to_si_electrode(item)
            electrodes.append(Electrode.from_value(item))
        self._set("electrodes", tuple(electrodes))
        if isinstance(self.nvel, bool) or int(self.nvel) != self.nvel:
            raise ValueError(f"nvel must be an integer, got {self.nvel!r}")
        self._set("nvel", int(self.nvel))
        self._set("codes", _own_settings(self.codes))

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

    def _is_periodic(self, face: str, species: Species | None = None) -> bool:
        """Return whether the field or the particles are periodic at ``face`` (``"x/min"``)."""
        axis, name = face.split("/")
        side = SIDES.index(name)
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

    def _is_axis_face(self, face: str) -> bool:
        """Return whether ``face`` is the axis r = 0 of a cylindrical domain.

        The radius is the axis with an axis face, and in one dimension the only axis.
        """
        axis, side = face.split("/")
        if self.domain.coordinates != "cylindrical" or side != "min":
            return False
        try:
            radial_axis = self.radial_axis
        except ValueError:  # more than one, reported by `_axis_problems`
            return False
        if radial_axis is None and self.domain.ndim == 1:
            radial_axis = 0
        return (
            radial_axis is not None
            and radial_axis == AXES.index(axis)
            and self.domain.lower_bound[radial_axis] == 0.0
        )

    def _collision_problems(self) -> list[str]:
        """Return the collisions of species or gases that are not there, or with one name."""
        problems = []
        species = [s.name for s in self.species]
        gases = [gas.name for gas in self.backgrounds]
        for index, item in enumerate(self.collisions):
            unknown = [
                name
                for name in dict.fromkeys((item.species, *item.products.values()))
                if name not in species
            ]
            if unknown:
                problems.append(
                    f"collisions.{index}: no species {unknown}; the case has {species}"
                )
            if item.background not in gases:
                problems.append(
                    f"collisions.{index}: no background {item.background!r}; the case has "
                    f"{gases}"
                )
        named = [(c.species, c.name) for c in self.collisions if c.name is not None]
        repeated = sorted({pair for pair in named if named.count(pair) > 1})
        if repeated:
            problems.append(
                f"the names of the collisions of a species must differ, repeated: {repeated}"
            )
        return problems

    def _pair_problems(self) -> list[str]:
        """Return why sources with one ``pair`` label cannot make their particles together."""
        pairs: dict[str, list[VolumeSource]] = {}
        for source in self.sources:
            if isinstance(source, VolumeSource) and source.pair is not None:
                pairs.setdefault(source.pair, []).append(source)
        problems = []
        for label, members in pairs.items():
            names = [source.species for source in members]
            who = f"sources: the pair {label!r}"
            if len(members) < 2 or len(set(names)) < len(names):
                problems.append(f"{who} needs two or more species, got {names}")
            elif len({(source.rate_density, source.region) for source in members}) > 1:
                problems.append(f"{who} needs one rate_density and one region")
        return problems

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
        if self._is_periodic(source.face, species):
            problems.append(f"{face} is periodic, no particles enter there")
        if self._is_axis_face(source.face):
            problems.append(f"{face} is the axis r = 0, without an area")
        return problems

    def _area_of_face(self, face: str) -> float | None:
        """Return the area [m^2] of ``face``, or ``None`` where the domain does not give it.

        A Cartesian domain gives it in 3D, a cylindrical one with a known radius in r and z.
        """
        cylindrical = self.domain.coordinates == "cylindrical"
        if self.domain.ndim != (2 if cylindrical else 3):
            return None
        axis, side = face.split("/")
        try:
            radial_axis = self.radial_axis if cylindrical else None
            if cylindrical and radial_axis is None:
                return None
            return self.domain.face_area(axis, side, radial_axis=radial_axis)
        except ValueError:  # reported by `_axis_problems`
            return None

    def _area_problems(self, electrode: Electrode) -> list[str]:
        """Return why the area of a circuit on a face is missing or not that of the face."""
        circuit = electrode.circuit
        assert circuit is not None and electrode.face is not None
        given, area = circuit.area, self._area_of_face(electrode.face)
        who = f"electrode {electrode.name!r}: the circuit"
        if given is None:
            if area is None and circuit.needs_area:
                return [
                    f"{who} needs the area of the electrode, the domain does not give that of "
                    f"face {electrode.face}"
                ]
        elif area is not None and not math.isclose(given, area, rel_tol=AREA_TOLERANCE):
            return [
                f"{who} has an area of {given} m^2, face {electrode.face} has {area} m^2"
            ]
        return []

    def _electrode_problems(self, electrode: Electrode) -> list[str]:
        """Return why ``electrode`` does not fit the faces, the objects and the units."""
        who = f"electrode {electrode.name!r}"
        circuit = electrode.circuit
        problems = []
        if circuit is not None and self.normalization is not None:
            problems.append(
                f"{who}: a circuit has no normalized units (no reference for F and ohm); "
                "write the case in SI units"
            )
        if electrode.object is not None:
            known = {item.name: item for item in self.objects}
            if electrode.object not in known:
                return [
                    *problems,
                    f"{who}: no object {electrode.object!r}; the case has {list(known)}",
                ]
            condition = known[electrode.object].field_bc
        else:
            assert electrode.face is not None
            face, axis = electrode.face, electrode.face[0]
            if axis not in self.domain.axes:
                return [
                    *problems,
                    f"{who}: face {face} is on axis {axis}, the domain has "
                    f"{list(self.domain.axes)}",
                ]
            if any(self._is_periodic(face, s) for s in (None, *self.species)):
                return [*problems, f"{who}: face {face} is periodic"]
            condition = None
            if self.field_bcs is not None and axis in self.field_bcs.axes:
                condition = self.field_bcs.get_bc(*face.split("/"))
            if self._is_axis_face(face) or isinstance(condition, Axis):
                return [*problems, f"{who}: face {face} is the axis r = 0"]
            if circuit is not None:
                problems += self._area_problems(electrode)
        if condition is None:
            return problems
        if not isinstance(condition, Dirichlet):
            problems.append(
                f"{who}: {electrode.place} has a {condition.bc_type} condition, an electrode "
                "fixes the potential (dirichlet)"
            )
        elif condition.value is not None and not same_voltage(
            condition.value, electrode.voltage
        ):
            problems.append(
                f"{who}: {electrode.place} has the potential {condition.value!r}, the "
                f"electrode {electrode.voltage!r}; give it to the electrode only"
            )
        return problems

    def _electrodes_problems(self) -> list[str]:
        """Return the problems of the electrodes, and the Dirichlet faces that lack one."""
        problems = []
        names = [electrode.name for electrode in self.electrodes]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            problems.append(f"electrode names must differ, repeated: {repeated}")
        places = [electrode.place for electrode in self.electrodes]
        for place in sorted({p for p in places if places.count(p) > 1}):
            on = [e.name for e in self.electrodes if e.place == place]
            problems.append(f"more than one electrode on {place}: {on}")
        for electrode in self.electrodes:
            problems += self._electrode_problems(electrode)
        if self.field_bcs is None:
            return problems
        for axis in self.field_bcs.axes:
            for side, bc in zip(SIDES, self.field_bcs.pair(axis), strict=True):
                if not isinstance(bc, Dirichlet) or bc.value is not None:
                    continue
                if f"face {axis}/{side}" not in places:
                    problems.append(
                        f"field boundary {axis}/{side}: a dirichlet face needs a value, or "
                        "an electrode on it"
                    )
        return problems

    def problems(self) -> list[str]:
        """Return each inconsistency between the groups, as a sentence."""
        problems: list[str] = []
        axes = self.domain.axes
        if self.nvel not in (1, 2, 3):
            problems.append(f"nvel is 1, 2 or 3, got {self.nvel}")
        if self.equations not in EQUATIONS:
            problems.append(
                f"equations is one of {list(EQUATIONS)}, got {self.equations!r}"
            )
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
        if self.field_bcs is not None and self.equations != "maxwell":
            problems += [
                f"field boundary {axis}/{side}: absorbing needs the maxwell equations, "
                f"the case has the {self.equations} ones"
                for axis in self.field_bcs.axes
                for side, bc in zip(SIDES, self.field_bcs.pair(axis), strict=True)
                if isinstance(bc, Absorbing)
            ]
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
                if s.loading.region is not None:
                    try:
                        self.domain.check_region(s.loading.region)
                    except ValueError as error:
                        problems.append(f"species {s.name!r}: {error}")
        if self.external_field is not None:
            problems += self.external_field.problems(axes)
        names = [gas.name for gas in self.backgrounds]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            problems.append(f"background names must differ, repeated: {repeated}")
        for gas in self.backgrounds:
            problems += gas.problems(axes)
        problems += self._collision_problems()
        problems += self._pair_problems()
        for index, source in enumerate(self.sources):
            problems += [f"sources.{index}: {p}" for p in self._source_problems(source)]
        names = [item.name for item in self.objects]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            problems.append(f"object names must differ, repeated: {repeated}")
        for item in self.objects:
            problems += item.problems(axes)
        problems += self._electrodes_problems()
        problems += self._axis_problems()
        return problems

    def species_named(self, name: str) -> Species:
        """Return the species called ``name``.

        Parameters
        ----------
        name : str
            The name of the species.

        Returns
        -------
        Species
            The species.

        Raises
        ------
        KeyError
            If the case has no such species.
        """
        for s in self.species:
            if s.name == name:
                return s
        raise KeyError(
            f"no species {name!r}; the case has {[s.name for s in self.species]}"
        )

    def object_named(self, name: str) -> CaseObject:
        """Return the object called ``name``.

        Parameters
        ----------
        name : str
            The name of the object.

        Returns
        -------
        CaseObject
            The object.

        Raises
        ------
        KeyError
            If the case has no such object.
        """
        for item in self.objects:
            if item.name == name:
                return item
        raise KeyError(
            f"no object {name!r}; the case has {[item.name for item in self.objects]}"
        )

    def check(self, capabilities: Capabilities) -> None:
        """Raise `UnsupportedError` unless the code of ``capabilities`` supports the case.

        Parameters
        ----------
        capabilities : Capabilities
            What the code supports.

        Raises
        ------
        UnsupportedError
            If the code lacks a feature of the case.
        """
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

        Parameters
        ----------
        dx : float or sequence of float, optional
            The grid spacing [m]; by default the node spacing of a `UniformGrid` domain
            (periodic along the periodic field axes).
        dt : float, optional
            The time step [s]; by default the timing's.
        radial_axis : int, optional
            The index of the radial axis of a cylindrical domain; by default that of an
            `Axis` face.
        **options : object
            Further arguments of `plasma_params.scales.resolution_report`
            (``electromagnetic``, the limits). ``magnetic_field`` is by default the
            largest ``|B|`` of ``external_field`` (`max_magnetic_field`).

        Returns
        -------
        list of ResolutionResult
            The criteria. Where the magnetic field is not known, its criteria are
            warnings of value nan.

        Raises
        ------
        ValueError
            If `dx`, `dt` or `radial_axis` is needed and missing, or a number is out of
            its range.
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
        """Return the resolution criteria the grid spacing and the time step breach.

        A criterion that cannot be evaluated here is a warning of `resolution_report`,
        not an issue.

        Parameters
        ----------
        dx : float or sequence of float, optional
            The grid spacing [m]; by default the node spacing of a `UniformGrid` domain
            (periodic along the periodic field axes).
        dt : float, optional
            The time step [s]; by default the timing's.
        radial_axis : int, optional
            The index of the radial axis of a cylindrical domain; by default that of an
            `Axis` face.
        **options : object
            Further arguments of `plasma_params.scales.resolution_report`
            (``electromagnetic``, the limits). ``magnetic_field`` is by default the
            largest ``|B|`` of ``external_field`` (`max_magnetic_field`).

        Returns
        -------
        list of ResolutionIssue
            The breached criteria.

        Raises
        ------
        ValueError
            If `dx`, `dt` or `radial_axis` is needed and missing, or a number is out of
            its range.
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

        Parameters
        ----------
        code : Capabilities or str, optional
            The code to check, a profile or its name (`capabilities_for`); without one
            the summary leaves capability problems out.
        dx : float, str or sequence, optional
            The grid spacing [m], also with a unit; by default the node spacing of a
            `UniformGrid` domain.
        dt : float or str, optional
            The time step [s], also with a unit; by default the timing's.
        magnetic_field : float or str, optional
            The magnetic field [T], also with a unit, which adds the cyclotron
            frequency, the gyroradius and their criteria (nan for a field that is not
            known here). By default the largest ``|B|`` of the case's
            ``external_field``.
        electromagnetic : bool, optional
            Add the Courant condition of light.
        radial_axis : int, optional
            The index of the radial axis of a cylindrical domain; by default that of an
            `Axis` face.
        **options : object
            Further arguments of `plasma_params.scales.resolution_report` (limits,
            ``warning_fraction``).

        Returns
        -------
        CaseSummary
            The scales of each species, the margins of the resolution criteria and the
            features the code lacks.

        Raises
        ------
        ValueError
            If `code` is not known or a number is out of its range.
        TypeError
            If `code` is neither a profile nor a name.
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
        for name, group in cls.group_classes.items():
            if issubclass(group, AxisConditions):
                properties[name] = group.box_schema()
        properties["species"] = {"type": "array", "items": Species.json_schema()}
        properties["backgrounds"] = {
            "type": "array",
            "items": BackgroundGas.json_schema(),
        }
        properties["collisions"] = {"type": "array", "items": Collision.json_schema()}
        properties["sources"] = {"type": "array", "items": Source.json_schema()}
        properties["objects"] = {"type": "array", "items": CaseObject.json_schema()}
        properties["electrodes"] = {"type": "array", "items": Electrode.json_schema()}
        properties["equations"] = {
            "enum": list(EQUATIONS),
            "default": "electrostatic",
            "description": "The equations of the run; a code without them refuses the case.",
        }
        properties["nvel"] = {"enum": [1, 2, 3], "default": 3}
        properties["codes"] = {
            "type": "object",
            "description": "The settings that only one code has, by the name of the code.",
            "additionalProperties": {"type": "object"},
        }
        return {
            "type": "object",
            "title": "Case",
            "description": "The parameter groups of a run.",
            "properties": properties,
            "required": ["domain"],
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
        if self.collisions:
            params["collisions"] = [item.to_dict() for item in self.collisions]
        if self.sources:
            params["sources"] = [source.to_dict() for source in self.sources]
        if self.objects:
            params["objects"] = [item.to_dict() for item in self.objects]
        if self.electrodes:
            params["electrodes"] = [item.to_dict() for item in self.electrodes]
        params["equations"] = self.equations
        params["nvel"] = self.nvel
        if self.codes:
            params["codes"] = _own_settings(self.codes)
        if self.normalization is not None:
            params = self.normalization.from_si_case(params)
        return params

    @classmethod
    def from_dict(cls, params: ConfigDict) -> Case:
        """Read the file form of the case.

        Parameters
        ----------
        params : dict
            The file form. Without a ``schema_version`` it is the latest version.

        Returns
        -------
        Case
            The case.

        Raises
        ------
        ValueError
            If ``schema_version`` is unknown (the message names the version
            found and the expected one), a key is unknown, or the case is inconsistent.
        TypeError
            If `params` is not a mapping or a group has the wrong type.
        """
        if not isinstance(params, Mapping):
            raise TypeError(f"Case needs a mapping, got {params!r}")
        data = dict(params)
        found = data.pop("schema_version", SCHEMA_VERSION)
        if isinstance(found, bool) or found != SCHEMA_VERSION:
            raise ValueError(
                f"unknown schema_version: found {found!r}, expected {SCHEMA_VERSION!r}"
            )
        return super().from_dict(data)

    def replace(self, path: str, value: Any) -> Case:
        """Return a new case with the parameter at the dotted ``path`` set to ``value``.

        The new case is validated like one read from a file; the original case is not
        changed. Another time step or end keeps the other one of the two and sets the number of
        steps; another number of steps sets the end.

        Parameters
        ----------
        path : str
            An entry of the configuration-file form: keys of mappings, non-negative
            indices of sequences, or the name of a species, a background gas, an object,
            an electrode or the only source of a species in a sequence, e.g.
            ``"species.e.temperature"``, ``"species.0.temperature"`` or ``"timing.dt"``.
        value : object
            The new value, in its file form.

        Returns
        -------
        Case
            The new case.

        Raises
        ------
        KeyError
            If the path names an unknown key or item.
        ValueError
            If the path is malformed, out of range or ambiguous, or the new case is
            invalid.
        TypeError
            If the path steps into a plain value, or `value` has the wrong type.
        """
        from copy import deepcopy

        data = deepcopy(self.to_dict())
        _assign_path(data, path, value)
        _leave_out_third(data, [path])
        try:
            return type(self).from_dict(data)
        except ValueError as error:
            raise ValueError(f"path {path!r}: {error}") from error
        except TypeError as error:
            raise TypeError(f"path {path!r}: {error}") from error

    def to_file(
        self, path: str | Path, provenance: Mapping[str, Any] | None = None
    ) -> Path:
        """Write the case to the file ``path`` and return it.

        It is JSON if its name ends in ``.json``, else YAML. A YAML file starts with :data:`plasma_params.schema.YAML_SCHEMA_HEADER`, pointing
        at the published schema, and starts its data with ``schema_version``.

        Parameters
        ----------
        path : str or Path
            The file to write; its directory is created.
        provenance : mapping, optional
            Metadata of the run, written to the sibling ``<stem>.provenance.yaml``. All
            values are strings; the keys are ``code``, ``code_version``,
            ``plasma_params_version`` and ``git_hash``, and optionally ``date`` (ISO
            8601, UTC).

        Returns
        -------
        Path
            The path of the case file.

        Raises
        ------
        ValueError
            If the provenance is invalid; no file is written then.
        """
        import json
        import os

        import yaml

        path = Path(path)
        if _is_json(path):
            text = json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"
        else:
            data = yaml.safe_dump(self.to_dict(), sort_keys=False)
            text = f"{YAML_SCHEMA_HEADER}\n{data}"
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
    def from_file(
        cls, path: str | Path, changes: Mapping[str, Any] | None = None
    ) -> Case:
        """Read a case from the YAML or JSON file ``path`` (see :meth:`to_file`).

        Parameters
        ----------
        path : str or Path
            The YAML file.
        changes : mapping of str to object, optional
            Other values for parameters of the file, in their file form, by dotted paths as
            in :meth:`replace`: ``{"timing.dt": "1 ps", "species.e-.weight": 1e5}``. They are
            set together, before the case is checked, also where the file does not have the
            parameter. When `dt`, `t_end` or `num_steps` changes and the file has the two
            others, the number of steps follows from the times, or the end time from the
            number of steps if that one changes. Default: none.

        Returns
        -------
        Case
            The case.

        Raises
        ------
        yaml.YAMLError
            If the file is not valid YAML; the message names the file, as those below.
        ValueError
            If the file does not hold a mapping, a field is unknown or the case is
            inconsistent, also after the changes.
        KeyError
            If a change names an item that a list does not have.
        TypeError
            If a group has the wrong type.
        """
        data = read_case_file(path, changes)
        try:
            return cls.from_dict(data)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise in_file(path, error) from error
