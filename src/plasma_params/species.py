"""A particle species: what it is (mass, charge) and how much of it there is at the start.

::

    Species("e-", number_density="1e16 m^-3", temperature="2 eV", particles_per_cell=100)
    Species("Ar+", temperature="300 K")
    Species(name="heavy", mass="1e-25 kg", charge="1.602e-19 C")

Each code adds what only it needs (subcycling, speed limits, injection) in its own class.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from plasma_params._types import ConfigDict
from plasma_params.base import Params
from plasma_params.loading import ELECTRON_VOLT, InitialLoading
from plasma_params.units import unit_field, with_unit

#: the elementary charge [C]
ELEMENTARY_CHARGE = 1.602176634e-19


def particle_mass_and_charge(particle: str) -> tuple[float, float]:
    """Return the mass [kg] and charge [C] of a particle named as PlasmaPy reads it.

    ``"e-"``, ``"p+"``, ``"H-"``, ``"Ar+"``, ``"Ar 2+"``, ``"D+"``; an atom without a charge
    (``"Ar"``) is neutral.
    """
    from plasmapy.particles import Particle
    from plasmapy.particles.exceptions import ChargeError

    p = Particle(particle)
    try:
        charge = float(p.charge.si.value)
    except (
        ChargeError
    ):  # pragma: no cover - older PlasmaPy raise for an atom without one
        charge = 0.0
    # an atom without a charge (``"Ar"``) is neutral; PlasmaPy gives it nan
    return float(p.mass.si.value), 0.0 if charge != charge else charge


@dataclass
class Species(Params):
    """A species of markers.

    ``particle`` names it as PlasmaPy reads it (``"e-"``, ``"Ar+"``), which gives the mass [kg]
    and the charge [C]; ``mass`` or ``charge`` override them (an effective mass, a benchmark's
    constants), and without a ``particle`` both are needed. ``name`` defaults to ``particle``.
    ``number_density`` [m^-3] and ``temperature`` [J, or eV and K] describe the plasma at the
    start; ``weight`` is the number of physical particles per marker and ``particles_per_cell``
    the markers per cell, either or both (a code derives the missing one from its grid).
    ``loading`` places the markers (`InitialLoading`).
    """

    particle: str = ""
    name: str = ""
    mass: float | None = unit_field("kg", None)
    charge: float | None = unit_field("C", None)
    number_density: float = unit_field("m^-3", 0.0)
    temperature: float = unit_field("J", 0.0)
    weight: float | None = None
    particles_per_cell: int | None = None
    loading: InitialLoading | None = None
    #: the fields that came from ``particle`` (left out of the file form)
    _derived: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)

    def normalize(self) -> None:
        """Fill in the name, mass and charge, and read the loading."""
        if not self.name:
            self.name = self.particle
        derived = []
        if self.particle and (self.mass is None or self.charge is None):
            mass, charge = particle_mass_and_charge(self.particle)
            for key, value in (("mass", mass), ("charge", charge)):
                if getattr(self, key) is None:
                    setattr(self, key, value)
                    derived.append(key)
        self._derived = tuple(derived)
        if isinstance(self.loading, dict):
            self.loading = InitialLoading.from_value(self.loading)
        if self.weight is not None:
            self.weight = float(self.weight)
        if self.particles_per_cell is not None:
            if int(self.particles_per_cell) != self.particles_per_cell:
                raise ValueError(
                    f"particles_per_cell must be an integer, got {self.particles_per_cell!r}"
                )
            self.particles_per_cell = int(self.particles_per_cell)

    def validate(self) -> None:
        """Check the mass, the amounts and the loading."""
        if self.mass is None or self.charge is None:
            raise ValueError(
                f"species {self.name!r}: give a particle (such as 'e-' or 'Ar+') or both "
                "mass and charge"
            )
        if not self.name:
            raise ValueError("a species needs a name or a particle")
        if not self.mass > 0.0:
            raise ValueError(
                f"species {self.name!r}: mass must be > 0, got {self.mass}"
            )
        for key in ("number_density", "temperature"):
            if not getattr(self, key) >= 0.0:
                raise ValueError(f"species {self.name!r}: {key} must be >= 0")
        if self.weight is not None and not self.weight > 0.0:
            raise ValueError(f"species {self.name!r}: weight must be > 0")
        if self.particles_per_cell is not None and self.particles_per_cell <= 0:
            raise ValueError(f"species {self.name!r}: particles_per_cell must be > 0")
        if self.loading is not None and not isinstance(self.loading, InitialLoading):
            raise TypeError(
                f"species {self.name!r}: loading is an InitialLoading or its mapping"
            )

    @property
    def derived(self) -> tuple[str, ...]:
        """Return the fields that came from ``particle`` (``"mass"``, ``"charge"``)."""
        return self._derived

    @property
    def charge_number(self) -> float:
        """Return the charge in units of the elementary charge."""
        assert self.charge is not None
        return self.charge / ELEMENTARY_CHARGE

    @property
    def thermal_speed(self) -> float:
        """Return ``sqrt(T / m)`` [m/s]."""
        assert self.mass is not None
        return (self.temperature / self.mass) ** 0.5

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form: temperature in eV, without unset values.

        The mass and the charge are left out when they come from ``particle``.
        """
        params: ConfigDict = {}
        if self.particle:
            params["particle"] = self.particle
        if self.name != self.particle:
            params["name"] = self.name
        for key, unit in (("mass", "kg"), ("charge", "C")):
            if key not in self._derived:
                params[key] = with_unit(getattr(self, key), unit)
        params["number_density"] = with_unit(self.number_density, "m^-3")
        params["temperature"] = with_unit(self.temperature / ELECTRON_VOLT, "eV")
        if self.weight is not None:
            params["weight"] = self.weight
        if self.particles_per_cell is not None:
            params["particles_per_cell"] = self.particles_per_cell
        if self.loading is not None:
            params["loading"] = self.loading.to_dict()
        return params

    @classmethod
    def from_dict(cls, params: ConfigDict) -> Species:
        """Read the form of :meth:`to_dict`."""
        params = dict(params)
        if "_derived" in params:
            raise ValueError("unknown parameter(s) ['_derived']")
        return super().from_dict(params)
