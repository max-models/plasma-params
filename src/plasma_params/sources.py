"""Particle sources of a run: markers of a species added in a volume or through a face.

::

    VolumeSource("e-", rate_density="1e22 m^-3 s^-1")
    VolumeSource(
        "e-",
        rate_density="1e22 m^-3 s^-1",
        region=LoadingRegion(lower_bound="5 mm", upper_bound="15 mm"),
        temperature="5 eV",
    )
    SurfaceSource("e-", face="x/min", flux="1e20 m^-2 s^-1", temperature="0.1 eV")

A mapping names its kind by ``type``, ``volume`` or ``surface``. Sources on objects, conversion,
profiles, waveforms and how the markers are sampled stay in each code.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from plasma_params.base import Params
from plasma_params.boundary.values import AXES, SIDES
from plasma_params.distributions import Distribution, Kappa, Maxwellian
from plasma_params.domain import Domain
from plasma_params.loading import InitialLoading, LoadingRegion
from plasma_params.units import (
    convert_units,
    temperature_field,
    unit_field,
    with_unit,
    with_unit_exact,
)

if TYPE_CHECKING:
    from plasma_params.species import Species

#: the kinds of source, the ``type`` of the file form
SOURCE_KINDS = ("volume", "surface")

#: the settings of an `InitialLoading` that describe an initial state, not a source
_INITIAL_ONLY = (
    "quiet",
    "perturbations",
    "temperature_perturbations",
    "jitter",
    "region",
)


def _sets_temperature(loading: InitialLoading) -> bool:
    """Return whether the distribution of ``loading`` has a temperature of its own."""
    distribution = loading.distribution
    if isinstance(distribution, (Maxwellian, Kappa)):
        return distribution.temperatures is not None
    return True


class Source(Params):
    """Base of the particle sources; ``type`` selects the kind in a mapping.

    The subclasses are `VolumeSource` and `SurfaceSource`.

    Attributes
    ----------
    kind : str
        The ``type`` of the source in the file form.
    strength : tuple of str
        The name of the field that gives the strength, and its unit.
    species : str
        The name of a species of the case.
    loading : InitialLoading or None
        The velocity distribution of the new particles; ``None`` for that of the species
        (`distribution_over`).
    temperature : float or None
        The temperature [J] where the distribution has none.
    """

    kind: ClassVar[str] = ""
    #: the field that gives the strength of the source, and its unit
    strength: ClassVar[tuple[str, str]] = ("", "")

    species: str
    loading: InitialLoading | None
    temperature: float | None

    @property
    def _who(self) -> str:
        """Return how messages name the source."""
        return f"{self.kind} source of {self.species!r}"

    def __post_init__(self) -> None:
        """Convert the unit fields, with the source named in an error, then validate."""
        if not isinstance(self.species, str) or not self.species:
            raise ValueError(
                f"{self.kind} source: species is the name of a species, got "
                f"{self.species!r}"
            )
        try:
            convert_units(self)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{self._who}: {error}") from error
        super().__post_init__()

    def normalize(self) -> None:
        """Read the loading from its mapping."""
        self._set("loading", InitialLoading.from_value(self.loading))

    def _check_number(self, key: str) -> None:
        """Raise unless the field ``key`` is one finite number >= 0."""
        value = getattr(self, key)
        if not isinstance(value, float) or not math.isfinite(value) or value < 0.0:
            raise ValueError(
                f"{self._who}: {key} must be one finite number >= 0, got {value!r}"
            )

    def validate(self) -> None:
        """Check the strength, the temperature and the loading."""
        name, unit = self.strength
        if getattr(self, name) is None:
            raise ValueError(
                f"{self._who}: a {self.kind} source needs a {name} [{unit}]"
            )
        self._check_number(name)
        if self.temperature is not None:
            self._check_number("temperature")
        if self.loading is None:
            return
        initial = [key for key in _INITIAL_ONLY if getattr(self.loading, key)]
        if initial:
            raise ValueError(
                f"{self._who}: {initial} of the loading describe an initial state, not a "
                "source"
            )
        if self.temperature is not None and _sets_temperature(self.loading):
            raise ValueError(
                f"{self._who}: the loading has a temperature of its own; give that or "
                "temperature, not both"
            )

    def distribution_over(self, species: Species) -> tuple[Distribution, float]:
        """Return the velocity distribution of the new particles of ``species``.

        Parameters
        ----------
        species : Species
            The species of the source.

        Returns
        -------
        distribution : Distribution
            The velocity distribution.
        temperature : float
            The temperature [J] that the distribution takes where it has none of its
            own, the ``temperature`` of `Distribution.component_temperatures`.

        Raises
        ------
        ValueError
            If `species` is another species, or the source has a ``temperature`` that
            the species' own distribution would not use.
        """
        if species.name != self.species:
            raise ValueError(f"{self._who}: got the species {species.name!r}")
        loading = self.loading if self.loading is not None else species.loading
        if loading is None:
            loading = InitialLoading()
        if self.temperature is None:
            return loading.distribution, species.temperature
        if _sets_temperature(loading):
            raise ValueError(
                f"{self._who}: temperature has no effect, the loading of the species has a "
                "temperature of its own; give the source a loading"
            )
        return loading.distribution, self.temperature

    def problems(self, domain: Domain) -> list[str]:
        """Return why the source does not fit in ``domain``, as sentences.

        Parameters
        ----------
        domain : Domain
            The domain of the case.

        Returns
        -------
        list of str
            The reasons; empty if the source fits.
        """
        raise NotImplementedError

    def _extent(self, domain: Domain, radial_axis: int | None) -> float:
        """Return the volume or the area the source covers in ``domain``."""
        raise NotImplementedError

    def rate(self, domain: Domain, radial_axis: int | None = None) -> float:
        """Return the particles added per second, over the axes ``domain`` has.

        In a Cartesian domain per second in 3D, and per second and per metre of every axis that
        is not there in 1D and 2D. In a cylindrical domain ``radial_axis`` is the axis that is r
        (`Case.radial_axis`), and the full turn about it is included: per second for r and z,
        per second and per metre of the length for r alone.

        Parameters
        ----------
        domain : Domain
            The domain of the case.
        radial_axis : int, optional
            The index of the axis that is r, needed in a cylindrical domain only.

        Returns
        -------
        float
            The rate.

        Raises
        ------
        ValueError
            If the source does not fit in `domain`, its volume or area cannot be
            computed, or the rate is out of range.
        """
        problems = self.problems(domain)
        if problems:
            raise ValueError(problems[0])
        strength = getattr(self, self.strength[0])
        try:
            extent = self._extent(domain, radial_axis)
        except (OverflowError, ValueError) as error:
            raise ValueError(f"{self._who}: {error}") from error
        total = strength * extent
        if not math.isfinite(total) or (total == 0.0) != (strength == 0.0):
            raise ValueError(f"{self._who}: the total rate is out of range")
        return total

    def _place(self) -> dict[str, Any]:
        """Return the entries of the file form that say where the source is."""
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration-file form: ``type`` first, without unset values."""
        name, unit = self.strength
        params = {
            "type": self.kind,
            "species": self.species,
            **self._place(),
            name: with_unit(getattr(self, name), unit),
        }
        if self.loading is not None:
            params["loading"] = self.loading.to_dict()
        if self.temperature is not None:
            params["temperature"] = with_unit_exact(self.temperature, "eV", "J")
        return params

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> Source:
        """Read the form of :meth:`to_dict`; ``type`` selects the kind.

        Parameters
        ----------
        params : dict
            The configuration-file form.

        Returns
        -------
        Source
            A `VolumeSource` or a `SurfaceSource`.

        Raises
        ------
        ValueError
            If the type or a key is unknown or a value is refused.
        """
        data = dict(params)
        kind = data.pop("type", cls.kind or None)
        if not isinstance(kind, str) or kind not in _SOURCES:
            raise ValueError(
                f"a source needs a type, one of {list(SOURCE_KINDS)}, got {kind!r}"
            )
        source: type[Any] = _SOURCES[kind]
        if not (cls is Source or source is cls):
            raise ValueError(f"a {cls.kind} source has type {cls.kind!r}, got {kind!r}")
        names = [entry.name for entry in dataclasses.fields(source)]
        unknown = sorted(str(key) for key in set(data) - set(names))
        if unknown:
            raise ValueError(
                f"{kind} source: unknown parameter(s) {unknown}; known: {sorted(names)}"
            )
        return source(**data)

    @classmethod
    def _place_schema(cls) -> dict[str, dict[str, Any]]:
        """Return the schemas of the entries of :meth:`_place`."""
        raise NotImplementedError

    @classmethod
    def _required(cls) -> list[str]:
        """Return the required keys after ``type``."""
        return ["species", cls.strength[0]]

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form, of either kind for `Source` itself."""
        from plasma_params.schema import dataclass_schema

        if cls is Source:
            return {"anyOf": [_SOURCES[kind].json_schema() for kind in SOURCE_KINDS]}
        name, unit = cls.strength
        loading = InitialLoading.json_schema()
        loading["properties"].update(
            quiet={"const": False},
            velocity_bases={"type": "null"},
            perturbations={"type": "array", "maxItems": 0},
            temperature_perturbations={"type": "array", "maxItems": 0},
            jitter={"const": 0},
            region={"type": "null"},
        )

        def nonnegative(unit: str) -> dict[str, Any]:
            return {
                "anyOf": [{"type": "number", "minimum": 0}, {"type": "string"}],
                "x-unit": unit,
            }

        schema = dataclass_schema(
            cls,
            {
                name: nonnegative(unit),
                "temperature": nonnegative("J"),
                "loading": {"anyOf": [loading, {"type": "null"}]},
                **cls._place_schema(),
            },
        )
        schema["properties"]["temperature"]["anyOf"].append({"type": "null"})
        for entry in schema["properties"].values():
            entry.pop("default", None)  # None and "" are "not given"
        schema["properties"] = {
            "type": {"const": cls.kind},
            **schema["properties"],
        }
        schema["properties"]["species"]["minLength"] = 1
        schema["title"] = cls.__name__
        schema["required"] = ["type", *cls._required()]
        return schema


@dataclass(frozen=True)
class VolumeSource(Source):
    """A source of particles spread evenly over a box.

    Parameters
    ----------
    species : str
        The name of a species of the case.
    rate_density : float or quantity
        The number of particles added per volume and time [m^-3 s^-1], the same
        everywhere in `region`; required.
    region : LoadingRegion or dict, optional
        The box; by default the whole domain.
    loading : InitialLoading or dict, optional
        The velocity distribution of the new particles (its drift, temperatures or
        distribution); by default that of the species.
    temperature : float or quantity, optional
        The temperature [J, or eV and K] where the distribution has none; by default
        that of the species.
    pair : str, optional
        A label. The sources of a case with the same label add their particles at the same
        places, one of each: an electron with its ion. They have the same `rate_density`
        and `region`.
    """

    kind: ClassVar[str] = "volume"
    strength: ClassVar[tuple[str, str]] = ("rate_density", "m^-3 s^-1")

    species: str = ""
    rate_density: float = unit_field("m^-3 s^-1", None)
    region: LoadingRegion = field(default_factory=LoadingRegion)
    loading: InitialLoading | None = None
    temperature: float | None = temperature_field(None)
    pair: str | None = None

    def normalize(self) -> None:
        """Read the region and the loading from their mappings."""
        super().normalize()
        self._set("region", LoadingRegion.from_value(self.region) or LoadingRegion())

    def validate(self) -> None:
        """Check the numbers and that the region has a thickness along every axis."""
        super().validate()
        if self.pair is not None and (not isinstance(self.pair, str) or not self.pair):
            raise ValueError(f"{self._who}: pair is a label, got {self.pair!r}")
        if self.region.is_whole_domain:
            return
        for axis, lo, hi in zip(
            AXES, self.region.lower_bound, self.region.upper_bound, strict=False
        ):
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError(
                    f"{self._who}: along {axis} the region needs finite bounds a distance "
                    f"apart, got {lo} to {hi} m"
                )

    def problems(self, domain: Domain) -> list[str]:
        """Return the axes along which the region leaves ``domain``.

        Parameters
        ----------
        domain : Domain
            The domain of the case.

        Returns
        -------
        list of str
            One sentence, or empty if the region fits.
        """
        try:
            lower, upper = domain.region_bounds(self.region)
        except ValueError as error:
            return [f"{self._who}: {error}"]
        thin = [
            a for a, lo, hi in zip(domain.axes, lower, upper, strict=True) if lo >= hi
        ]
        if thin:
            return [f"{self._who}: the region is outside the domain along {thin}"]
        return []

    def _extent(self, domain: Domain, radial_axis: int | None) -> float:
        """Return the volume of the region."""
        lower, upper = domain.region_bounds(self.region)
        box = Domain(
            ndim=domain.ndim,
            lower_bound=lower,
            upper_bound=upper,
            coordinates=domain.coordinates,
        )
        return box.volume(radial_axis=radial_axis)

    def _place(self) -> dict[str, Any]:
        """Return the region, unless it is the whole domain, and the label of the pair."""
        params: dict[str, Any] = {}
        if not self.region.is_whole_domain:
            params["region"] = self.region.to_dict()
        if self.pair is not None:
            params["pair"] = self.pair
        return params

    @classmethod
    def _place_schema(cls) -> dict[str, dict[str, Any]]:
        """Return the schemas of the region and the label."""
        return {
            "region": {"anyOf": [LoadingRegion.json_schema(), {"type": "null"}]},
            "pair": {"type": ["string", "null"], "minLength": 1},
        }


@dataclass(frozen=True)
class SurfaceSource(Source):
    """A source of particles that enter the domain through one of its faces.

    Parameters
    ----------
    species : str
        The name of a species of the case.
    face : str
        The face, axis and side, such as ``"x/min"``; required.
    flux : float or quantity
        The number of particles that enter per area and time [m^-2 s^-1], the same
        everywhere on `face`; required.
    loading : InitialLoading or dict, optional
        The velocity distribution of the new particles (its drift, temperatures or
        distribution); by default that of the species.
    temperature : float or quantity, optional
        The temperature [J, or eV and K] where the distribution has none; by default
        that of the species.
    """

    kind: ClassVar[str] = "surface"
    strength: ClassVar[tuple[str, str]] = ("flux", "m^-2 s^-1")

    species: str = ""
    face: str = ""
    flux: float = unit_field("m^-2 s^-1", None)
    loading: InitialLoading | None = None
    temperature: float | None = temperature_field(None)

    def validate(self) -> None:
        """Check the numbers and the name of the face."""
        super().validate()
        faces = [f"{axis}/{side}" for axis in AXES for side in SIDES]
        if self.face not in faces:
            raise ValueError(f"{self._who}: face is one of {faces}, got {self.face!r}")

    @property
    def axis(self) -> str:
        """Return the axis the face is on (``"x"``)."""
        return self.face.split("/")[0]

    @property
    def side(self) -> str:
        """Return the side the face is on (``"min"`` or ``"max"``)."""
        return self.face.split("/")[1]

    def problems(self, domain: Domain) -> list[str]:
        """Return the axis of the face when ``domain`` does not have it.

        Parameters
        ----------
        domain : Domain
            The domain of the case.

        Returns
        -------
        list of str
            One sentence, or empty if the domain has the axis.
        """
        if self.axis in domain.axes:
            return []
        return [
            f"{self._who}: face {self.face} is on axis {self.axis}, the domain has "
            f"{list(domain.axes)}"
        ]

    def _extent(self, domain: Domain, radial_axis: int | None) -> float:
        """Return the area of the face."""
        return domain.face_area(self.axis, self.side, radial_axis=radial_axis)

    def _place(self) -> dict[str, Any]:
        """Return the face."""
        return {"face": self.face}

    @classmethod
    def _place_schema(cls) -> dict[str, dict[str, Any]]:
        """Return the schema of the face."""
        return {"face": {"enum": [f"{axis}/{side}" for axis in AXES for side in SIDES]}}

    @classmethod
    def _required(cls) -> list[str]:
        """Return the required keys after ``type``."""
        return ["species", "face", "flux"]


_SOURCES: dict[str, type[Any]] = {"volume": VolumeSource, "surface": SurfaceSource}
