"""A background gas: a neutral gas the species of a run collide with.

::

    BackgroundGas("Ar", temperature="300 K", pressure="1 Pa")
    BackgroundGas("He", temperature="300 K", number_density="9.64e20 m^-3")
    BackgroundGas(name="H2", mass="3.347e-27 kg", temperature="500 K", pressure="0.3 Pa")
    BackgroundGas("Ar", temperature="300 K", pressure="1 Pa", profile="1 - 0.5 * x / 0.02")

The gas is not made of markers and does not change here. Its cross sections and processes, and
targets that are more than a gas (a tracked species, a depleted gas), stay in each code.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from plasma_params.base import Params
from plasma_params.boundary.values import (
    FUNC_SCHEMA,
    SpaceFunction,
    evaluate_value,
    number_or_function,
)
from plasma_params.particles import Particle, particle
from plasma_params.units import (
    convert_units,
    temperature_field,
    unit_field,
    with_unit,
    with_unit_exact,
)

if TYPE_CHECKING:
    from plasma_params.boundary import FieldBCs
    from plasma_params.domain import UniformGrid

#: the relative difference allowed between a given pressure and ``n k_B T``
PRESSURE_TOLERANCE = 1e-6


@dataclass(frozen=True)
class BackgroundGas(Params):
    """A neutral gas the species collide with, a Maxwellian at one ``temperature``.

    Give ``pressure`` or ``number_density``: the other follows from ``p = n k_B T``, and
    both given must agree to 1e-6.

    Parameters
    ----------
    particle : str, optional
        The gas atom (``"Ar"``), read by `plasma_params.particle`. A gas without one,
        such as a molecular gas, needs a `name` and a `mass`.
    temperature : float or quantity
        The temperature [J, or eV and K], required and positive.
    pressure : float or quantity, optional
        The pressure [Pa].
    number_density : float or quantity, optional
        The number density [m^-3].
    name : str, optional
        The name of the gas; by default `particle`.
    mass : float or quantity, optional
        The mass of one gas particle [kg]; by default that of `particle`.
    profile : float, str or function, optional
        A dimensionless factor on the pressure and the density: a constant or an
        expression of x, y, z [m].
    drift : tuple of float or quantity, optional
        The flow velocity [m/s], three components; by default at rest.
    """

    group: ClassVar[str | None] = "background"

    particle: str = ""
    temperature: float = temperature_field(None)
    pressure: float | None = unit_field("Pa", None)
    number_density: float | None = unit_field("m^-3", None)
    name: str = ""
    mass: float | None = unit_field("kg", None)
    profile: Any = None
    drift: tuple[float, float, float] = unit_field("m/s", (0.0, 0.0, 0.0))
    #: the fields filled in from the others (left out of the file form)
    _derived: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)

    @property
    def _who(self) -> str:
        """Return how messages name the gas."""
        return f"background {self.name or self.particle!r}"

    def __post_init__(self) -> None:
        """Convert the unit fields, with the gas named in an error, then validate."""
        try:
            convert_units(self)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{self._who}: {error}") from error
        super().__post_init__()

    def _check_number(self, key: str, *, positive: bool = False) -> None:
        """Raise unless the field ``key`` is a finite number, at least or above zero."""
        value = getattr(self, key)
        if not isinstance(value, float) or not math.isfinite(value):
            raise ValueError(f"{self._who}: {key} must be one finite number")
        if value < 0.0 or (positive and value == 0.0):
            raise ValueError(
                f"{self._who}: {key} must be {'>' if positive else '>='} 0, got {value}"
            )

    def _particle_mass(self) -> list[str]:
        """Fill in the name and the mass; return the fields that were derived."""
        for key in ("particle", "name"):
            if not isinstance(getattr(self, key), str):
                raise ValueError(
                    f"background: {key} is a string, got {getattr(self, key)!r}"
                )
        if not self.name:
            self._set("name", self.particle)
        if not self.name:
            raise ValueError(
                "background: give a particle (such as 'Ar') or a name and a mass"
            )
        try:
            known = self.particle_data
        except ValueError as error:
            raise ValueError(f"{self._who}: {error}") from error
        if known is not None and known.charge != 0.0:
            raise ValueError(
                f"{self._who}: a background is a neutral gas, {self.particle!r} is charged"
            )
        if self.mass is None:
            if known is None:
                raise ValueError(f"{self._who}: a gas without a particle needs a mass")
            self._set("mass", known.mass)
            return ["mass"]
        self._check_number("mass", positive=True)
        return []

    def _pressure_and_density(self) -> list[str]:
        """Fill in the pressure or the density; return the field that was derived."""
        if self.temperature is None:
            raise ValueError(f"{self._who}: a background needs a temperature")
        self._check_number("temperature", positive=True)
        pressure, density = self.pressure, self.number_density
        if pressure is None and density is None:
            raise ValueError(
                f"{self._who}: give pressure or number_density, got pressure=None and "
                "number_density=None"
            )
        for key in ("pressure", "number_density"):
            if getattr(self, key) is not None:
                self._check_number(key)
        if pressure is not None and density is not None:
            expected = density * self.temperature
            if not math.isclose(pressure, expected, rel_tol=PRESSURE_TOLERANCE):
                raise ValueError(
                    f"{self._who}: pressure {pressure} Pa and number_density {density} "
                    f"m^-3 disagree: n k_B T is {expected} Pa; give one of them"
                )
            return []
        if pressure is not None:
            key, given, derived = (
                "number_density",
                pressure,
                pressure / self.temperature,
            )
        else:
            assert density is not None
            key, given, derived = "pressure", density, density * self.temperature
        if not math.isfinite(derived) or (derived == 0.0) != (given == 0.0):
            raise ValueError(
                f"{self._who}: the {key} that follows from p = n k_B T is out of range"
            )
        self._set(key, derived)
        return [key]

    def normalize(self) -> None:
        """Fill in the name, the mass and the pressure or density, and read the profile."""
        derived = [*self._particle_mass(), *self._pressure_and_density()]
        self._set("_derived", tuple(derived))
        if self.profile is not None:
            self._set(
                "profile",
                number_or_function(self.profile, "", f"{self._who}: profile"),
            )

    def validate(self) -> None:
        """Check the profile and the drift."""
        if isinstance(self.profile, SpaceFunction):
            if self.profile.is_time_dependent:
                raise ValueError(
                    f"{self._who}: the profile is an expression of x, y, z, not of t"
                )
        elif self.profile is not None and self.profile < 0.0:
            raise ValueError(f"{self._who}: profile must be >= 0, got {self.profile}")
        drift = self.drift
        if (
            not isinstance(drift, tuple)
            or len(drift) != 3
            or not all(isinstance(v, float) and math.isfinite(v) for v in drift)
        ):
            raise ValueError(
                f"{self._who}: drift has three finite components, got {drift!r}"
            )

    @property
    def particle_data(self) -> Particle | None:
        """Return what ``particle`` names, ``None`` for a gas without a particle."""
        return particle(self.particle) if self.particle else None

    @property
    def derived(self) -> tuple[str, ...]:
        """Return the fields filled in from the others (``"mass"``, ``"pressure"``, ...)."""
        return self._derived

    def problems(self, axes: tuple[str, ...]) -> list[str]:
        """Return the coordinates of the profile that the domain ``axes`` do not have.

        Parameters
        ----------
        axes : tuple of str
            The names of the axes of the domain.

        Returns
        -------
        list of str
            One sentence if a coordinate is missing, else empty.
        """
        if not isinstance(self.profile, SpaceFunction):
            return []
        missing = [name for name in self.profile.coordinates if name not in axes]
        if not missing:
            return []
        return [f"{self._who}: profile uses {missing}, the domain has {list(axes)}"]

    def density_on(
        self, grid: UniformGrid, field_bcs: FieldBCs | None = None
    ) -> np.ndarray:
        """Return the number density [m^-3] on the nodes of ``grid``, with the profile.

        Parameters
        ----------
        grid : UniformGrid
            The grid; the nodes are those of `UniformGrid.node_positions`.
        field_bcs : FieldBCs, optional
            The field conditions, whose periodic axes are periodic axes of the grid. By
            default every axis is bounded.

        Returns
        -------
        numpy.ndarray
            The density [m^-3], one value per node.

        Raises
        ------
        ValueError
            If the profile uses a coordinate the grid does not have, fails, or is
            negative or not a finite real number on a node.
        """
        problems = self.problems(grid.axes)
        if problems:
            raise ValueError(problems[0])
        assert self.number_density is not None
        nodes = grid.node_positions(field_bcs)
        shape = tuple(len(positions) for positions in nodes)
        factor = 1.0
        if self.profile is not None:
            mesh = np.meshgrid(*nodes, indexing="ij", sparse=True)
            points = dict(zip(grid.axes, mesh, strict=True))
            try:
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    # a complex value would lose its imaginary part with only a warning
                    warnings.simplefilter("error", np.exceptions.ComplexWarning)
                    factor = evaluate_value(self.profile, **points)
            except Exception as error:  # whatever the user's function raises
                raise ValueError(
                    f"{self._who}: the profile cannot be evaluated: {error}"
                ) from error
            with np.errstate(all="ignore"):
                density = self.number_density * np.asarray(factor)
            wrong = ~(np.isfinite(density) & (np.asarray(factor) >= 0.0))
            if np.any(wrong):
                index = np.unravel_index(int(np.argmax(wrong)), wrong.shape)
                where = {
                    name: float(positions[i])
                    for name, positions, i in zip(grid.axes, nodes, index, strict=True)
                }
                raise ValueError(
                    f"{self._who}: the profile must be finite and >= 0, got "
                    f"{float(np.asarray(factor)[index])} at {where} m"
                )
        return np.array(np.broadcast_to(self.number_density * factor, shape))

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration-file form: temperature in eV, without derived values."""
        params: dict[str, Any] = {}
        if self.particle:
            params["particle"] = self.particle
        if self.name != self.particle:
            params["name"] = self.name
        if "mass" not in self._derived:
            params["mass"] = with_unit(self.mass, "kg")
        params["temperature"] = with_unit_exact(self.temperature, "eV", "J")
        if "pressure" not in self._derived:
            params["pressure"] = with_unit(self.pressure, "Pa")
        if "number_density" not in self._derived:
            params["number_density"] = with_unit(self.number_density, "m^-3")
        if isinstance(self.profile, SpaceFunction):
            params["profile"] = self.profile.to_dict()
        elif self.profile is not None:
            params["profile"] = self.profile
        params["drift"] = with_unit(self.drift, "m/s")
        return params

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> BackgroundGas:
        """Read the form of :meth:`to_dict`.

        Parameters
        ----------
        params : dict
            The configuration-file form.

        Returns
        -------
        BackgroundGas
            The gas.

        Raises
        ------
        ValueError
            If a key is unknown or a value is refused.
        """
        if "_derived" in params:
            raise ValueError("background: unknown parameter(s) ['_derived']")
        return super().from_dict(params)

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form: pressure, number_density or both."""
        from plasma_params.schema import QUANTITY, dataclass_schema, quantity

        schema = dataclass_schema(
            cls,
            {
                **{
                    key: quantity(unit)
                    for key, unit in (
                        ("temperature", "J"),
                        ("pressure", "Pa"),
                        ("number_density", "m^-3"),
                        ("mass", "kg"),
                    )
                },
                "profile": {
                    "anyOf": [
                        *QUANTITY["anyOf"],
                        {
                            "type": "object",
                            "properties": {"func": FUNC_SCHEMA},
                            "required": ["func"],
                            "additionalProperties": False,
                        },
                    ]
                },
                "drift": {
                    "anyOf": [
                        {
                            "type": "array",
                            "items": QUANTITY,
                            "minItems": 3,
                            "maxItems": 3,
                        },
                        {"type": "string"},
                    ],
                    "x-unit": "m/s",
                },
            },
        )
        for key in ("temperature", "pressure", "number_density", "mass", "profile"):
            schema["properties"][key].pop("default", None)  # None is "not given"
        schema["title"] = cls.__name__
        schema["required"] = ["temperature"]
        schema["allOf"] = [
            {"anyOf": [{"required": ["particle"]}, {"required": ["name", "mass"]}]},
            {"anyOf": [{"required": ["pressure"]}, {"required": ["number_density"]}]},
        ]
        return schema
