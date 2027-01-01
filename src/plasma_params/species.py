"""A particle species: what it is (mass, charge) and how much of it there is at the start.

::

    Species("e-", number_density="1e16 m^-3", temperature="2 eV", particles_per_cell=100)
    Species("Ar+", temperature="300 K")
    Species("e-", mass="1e-29 kg")                        # an effective mass
    Species(name="dust", mass="1e-15 kg", charge_number=-1000)  # a custom species

Each code adds what only it needs (subcycling, speed limits, injection) in its own class.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from plasma_params import scales
from plasma_params._types import ConfigDict
from plasma_params.base import Params
from plasma_params.boundary.particle import ParticleBCs
from plasma_params.constants import ELEMENTARY_CHARGE
from plasma_params.loading import InitialLoading
from plasma_params.particles import Particle, particle
from plasma_params.units import (
    temperature_field,
    unit_field,
    with_unit,
    with_unit_exact,
)


@dataclass
class Species(Params):
    """A species of markers.

    A species is named by its ``particle``, which gives the mass and the charge;
    ``mass``, ``charge`` or ``charge_number`` override them (an effective mass, a
    benchmark's constants). A *custom* species has no ``particle``: it needs a ``name``,
    a ``mass`` and a charge, and a code refuses it where it needs atomic data
    (collisions, cross sections).

    Parameters
    ----------
    particle : str, optional
        The particle (``"e-"``, ``"Ar+"``, ``"He-4 2+"``), read by
        `plasma_params.particle`.
    name : str, optional
        The name of the species; by default `particle`.
    mass : float or quantity, optional
        The mass [kg].
    charge : float or quantity, optional
        The charge [C].
    charge_number : float, optional
        The charge in elementary charges, any real number. Given together with `charge`,
        the two must agree.
    number_density : float or quantity, optional
        The number density at the start [m^-3]; default 0.
    temperature : float or quantity, optional
        The temperature at the start [J, or eV and K]; default 0.
    weight : float, optional
        The number of physical particles per marker.
    particles_per_cell : int, optional
        The number of markers per cell. A code derives a missing `weight` or
        `particles_per_cell` from its grid.
    loading : InitialLoading or dict, optional
        How the markers are placed; its per-component ``temperatures``, if given,
        replace `temperature` for the velocity distribution (`temperatures`).
    particle_bcs : ParticleBCs or dict, optional
        The species' own conditions at the faces: the faces it names override the run's,
        the others keep them (`ParticleBCs.over`).
    """

    particle: str = ""
    name: str = ""
    mass: float | None = unit_field("kg", None)
    charge: float | None = unit_field("C", None)
    charge_number: float | None = None
    number_density: float = unit_field("m^-3", 0.0)
    temperature: float = temperature_field(0.0)
    weight: float | None = None
    particles_per_cell: int | None = None
    loading: InitialLoading | None = None
    particle_bcs: ParticleBCs | None = None
    #: the fields filled in from the others (left out of the file form)
    _derived: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)

    def normalize(self) -> None:
        """Fill in the name, the mass and the charge, and read the loading."""
        if not self.name:
            self.name = self.particle
        derived = []
        known = self.particle_data
        if known is not None and self.mass is None:
            self.mass = known.mass
            derived.append("mass")
        if self.charge_number is not None:
            self.charge_number = float(self.charge_number)
        if self.charge is None and self.charge_number is None and known is not None:
            self.charge = known.charge
            self.charge_number = float(known.charge_number or 0)
            derived += ["charge", "charge_number"]
        elif self.charge is None and self.charge_number is not None:
            self.charge = self.charge_number * ELEMENTARY_CHARGE
            derived.append("charge")
        elif self.charge is not None and self.charge_number is None:
            self.charge_number = self.charge / ELEMENTARY_CHARGE
            derived.append("charge_number")
        self._derived = tuple(derived)
        if isinstance(self.loading, dict):
            self.loading = InitialLoading.from_value(self.loading)
        if isinstance(self.particle_bcs, dict):
            self.particle_bcs = ParticleBCs.from_value(self.particle_bcs)
        if self.weight is not None:
            self.weight = float(self.weight)
        if self.particles_per_cell is not None:
            if int(self.particles_per_cell) != self.particles_per_cell:
                raise ValueError(
                    f"particles_per_cell must be an integer, got {self.particles_per_cell!r}"
                )
            self.particles_per_cell = int(self.particles_per_cell)

    def validate(self) -> None:
        """Check the mass, the charge, the amounts and the loading."""
        if self.mass is None or self.charge is None:
            raise ValueError(
                f"species {self.name!r}: give a particle (such as 'e-' or 'Ar+') or a "
                "mass and a charge (charge or charge_number)"
            )
        if not self.name:
            raise ValueError("a custom species needs a name")
        if not self.mass > 0.0:
            raise ValueError(
                f"species {self.name!r}: mass must be > 0, got {self.mass}"
            )
        assert self.charge_number is not None
        if not math.isclose(
            self.charge, self.charge_number * ELEMENTARY_CHARGE, rel_tol=1e-9
        ):
            raise ValueError(
                f"species {self.name!r}: charge {self.charge} C is not charge_number "
                f"{self.charge_number} elementary charges: give one of them"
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
        if self.particle_bcs is not None and not isinstance(
            self.particle_bcs, ParticleBCs
        ):
            raise TypeError(
                f"species {self.name!r}: particle_bcs is a ParticleBCs or its mapping"
            )

    @property
    def particle_data(self) -> Particle | None:
        """Return what ``particle`` names (symbol, element, isotope), None for a custom species."""
        return particle(self.particle) if self.particle else None

    @property
    def is_custom(self) -> bool:
        """Return whether the species has no particle (only a mass and a charge)."""
        return not self.particle

    @property
    def is_electron(self) -> bool:
        """Return whether the species is the electron (also with an effective mass)."""
        known = self.particle_data
        return known is not None and known.symbol == "e-"

    @property
    def derived(self) -> tuple[str, ...]:
        """Return the fields filled in from the others (``"mass"``, ``"charge"``, ...)."""
        return self._derived

    @property
    def effective_temperature(self) -> float:
        """Return the scalar temperature [J] of the loading distribution or ``temperature``."""
        assert self.mass is not None
        if self.loading is not None:
            return self.loading.mean_temperature(self.temperature, self.mass)
        return self.temperature

    @property
    def thermal_speed(self) -> float:
        """Return the scalar thermal speed [m/s] of the loading distribution or temperature."""
        assert self.mass is not None
        return (self.effective_temperature / self.mass) ** 0.5

    @property
    def debye_length(self) -> float:
        """Return the Debye length of the species, ``sqrt(eps0 T / (n q^2))`` [m]."""
        assert self.charge is not None
        return scales.debye_length(
            self.number_density, self.effective_temperature, self.charge
        )

    @property
    def plasma_frequency(self) -> float:
        """Return the plasma frequency of the species, ``sqrt(n q^2 / (eps0 m))`` [rad/s]."""
        assert self.charge is not None and self.mass is not None
        return scales.plasma_frequency(self.number_density, self.charge, self.mass)

    def cyclotron_frequency(self, magnetic_field: float) -> float:
        """Return ``|q| B / m`` [rad/s] in a field of ``magnetic_field`` [T].

        Parameters
        ----------
        magnetic_field : float
            The magnitude of the magnetic field [T].

        Returns
        -------
        float
            The cyclotron frequency.
        """
        assert self.charge is not None and self.mass is not None
        return scales.cyclotron_frequency(self.charge, self.mass, magnetic_field)

    def temperatures(self, nvel: int) -> tuple[float, ...]:
        """Return the temperature [J] of each of ``nvel`` velocity components.

        The loading distribution's temperatures (the loading's ``temperatures`` for a
        Maxwellian, checked against ``nvel``) or ``temperature`` for every component.

        Parameters
        ----------
        nvel : int
            The number of velocity components.

        Returns
        -------
        tuple of float
            The temperatures, one per component.

        Raises
        ------
        ValueError
            If the loading has another number of temperatures than `nvel`.
        """
        if self.loading is not None:
            assert self.mass is not None
            try:
                return self.loading.temperatures_of(nvel, self.temperature, self.mass)
            except ValueError as error:
                if "components, nvel" not in str(error):
                    raise
                values = getattr(self.loading.distribution, "temperatures", None)
                count = len(values) if values is not None else 0
                raise ValueError(
                    f"species {self.name!r}: loading.temperatures has {count} values "
                    f"for {nvel} velocity components"
                ) from error
        return (self.temperature,) * nvel

    def thermal_speeds(self, nvel: int) -> tuple[float, ...]:
        """Return ``sqrt(T / m)`` [m/s] of each of ``nvel`` velocity components.

        Parameters
        ----------
        nvel : int
            The number of velocity components.

        Returns
        -------
        tuple of float
            The thermal speeds, one per component.

        Raises
        ------
        ValueError
            If the loading has another number of temperatures than `nvel`.
        """
        assert self.mass is not None
        return tuple((t / self.mass) ** 0.5 for t in self.temperatures(nvel))

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form: temperature in eV, without unset values.

        The mass and the charge are left out where they were filled in from the others.
        """
        params: ConfigDict = {}
        if self.particle:
            params["particle"] = self.particle
        if self.name != self.particle:
            params["name"] = self.name
        if "mass" not in self._derived:
            params["mass"] = with_unit(self.mass, "kg")
        if "charge" not in self._derived:
            params["charge"] = with_unit(self.charge, "C")
        if "charge_number" not in self._derived:
            params["charge_number"] = self.charge_number
        params["number_density"] = with_unit(self.number_density, "m^-3")
        params["temperature"] = with_unit_exact(self.temperature, "eV", "J")
        if self.weight is not None:
            params["weight"] = self.weight
        if self.particles_per_cell is not None:
            params["particles_per_cell"] = self.particles_per_cell
        if self.loading is not None:
            params["loading"] = self.loading.to_dict()
        if self.particle_bcs is not None:
            params["particle_bcs"] = self.particle_bcs.to_dict()
        return params

    @classmethod
    def from_dict(cls, params: ConfigDict) -> Species:
        """Read the form of :meth:`to_dict`.

        Parameters
        ----------
        params : dict
            The configuration-file form.

        Returns
        -------
        Species
            The species.

        Raises
        ------
        ValueError
            If a key is unknown or a value is refused.
        """
        params = dict(params)
        if "_derived" in params:
            raise ValueError("unknown parameter(s) ['_derived']")
        return super().from_dict(params)
