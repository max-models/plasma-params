"""How the markers of a species are placed at the start: region, distribution, density, noise.

::

    InitialLoading(
        drift=["1e6 m/s"],
        temperatures=["1 eV", "2 eV", "2 eV"],
        quiet=True,
        perturbations=[DensityPerturbation(amplitude=0.01, mode=1)],
        temperature_perturbations=[TemperaturePerturbation(amplitude=0.5)],
    )
    InitialLoading(region=LoadingRegion(["4 mm", "0 mm"], ["6 mm", "15 mm"]))
    InitialLoading(distribution=Kappa(kappa=5.0, temperatures=["2 eV"]))

The velocity shape is ``distribution`` (`Maxwellian` by default, which reads the legacy
``drift`` and ``temperatures`` fields); the other distributions are `Kappa`, `Beam`,
`LossCone` and `Tabulated`, with their fields documented in `plasma_params.distributions`.
Speeds are m/s (or strings such as ``"1 km/s"``), temperatures J (or eV, K); a temperature is
written to a file in eV.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from plasma_params._types import ConfigDict
from plasma_params.base import Params
from plasma_params.distributions import (
    DISTRIBUTION_SCHEMA,
    Distribution,
    Kappa,
    Maxwellian,
    _speeds,
    _temperatures,
)
from plasma_params.units import to_unit, unit_field, with_unit, with_unit_exact


def temperatures_to_eV(temperatures: tuple[float, ...]) -> list[str]:
    """Return temperatures [J] as the strings of a file, in eV.

    Parameters
    ----------
    temperatures : tuple of float
        The temperatures [J].

    Returns
    -------
    list of str
        The temperatures with their unit, which read back exactly.
    """
    return with_unit_exact(list(temperatures), "eV", "J")


@dataclass(frozen=True)
class CosinePerturbation(Params):
    """A cosine along one axis of the loading box, relative to a mean value.

    The factor on the mean is ``1 + amplitude cos(2 pi mode (x - lo) / L + phase)``, with
    ``lo`` and ``L`` the lower corner and the length of the loading box along ``axis`` (0 is
    x). `DensityPerturbation` and `TemperaturePerturbation` are such cosines.

    Parameters
    ----------
    amplitude : float
        The relative amplitude, between -1 and 1.
    mode : int, optional
        The number of periods in the box, >= 1; default 1.
    axis : int, optional
        The index of the axis, 0 (the default) is x.
    phase : float, optional
        The phase [rad]; default 0.
    """

    #: what the cosine modulates, for the messages
    quantity = "cosine"

    amplitude: float
    mode: int = 1
    axis: int = 0
    phase: float = 0.0

    def normalize(self) -> None:
        """Store the numbers as float and int."""
        for name in ("mode", "axis"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(
                    f"the {name} of a perturbation is an integer, got {value!r}"
                )
            self._set(name, int(value))
        self._set("amplitude", float(self.amplitude))
        self._set("phase", float(self.phase))

    def validate(self) -> None:
        """Check the amplitude, mode and axis."""
        if not (math.isfinite(self.amplitude) and math.isfinite(self.phase)):
            raise ValueError(
                f"a {self.quantity} perturbation needs a finite amplitude and phase, got "
                f"{self.amplitude} and {self.phase}"
            )
        if not abs(self.amplitude) < 1.0:
            raise ValueError(
                f"a {self.quantity} perturbation needs |amplitude| < 1, got "
                f"{self.amplitude}"
            )
        if self.mode < 1:
            raise ValueError(f"the mode of a perturbation is >= 1, got {self.mode}")
        if self.axis < 0:
            raise ValueError(f"the axis of a perturbation is >= 0, got {self.axis}")

    @property
    def wavenumber_factor(self) -> float:
        """Return ``2 pi mode``: the wavenumber times the box length."""
        return 2.0 * math.pi * self.mode

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form, without the defaults of axis and phase."""
        params: ConfigDict = {"amplitude": self.amplitude, "mode": self.mode}
        if self.axis:
            params["axis"] = self.axis
        if self.phase:
            params["phase"] = self.phase
        return params


@dataclass(frozen=True)
class DensityPerturbation(CosinePerturbation):
    """A cosine perturbation of the density along one axis of the loading box.

    The density is ``n0 (1 + amplitude cos(2 pi mode (x - lo) / L + phase))``, with ``lo`` and
    ``L`` the lower corner and the length of the loading box along ``axis`` (0 is x).

    Parameters
    ----------
    amplitude : float
        The relative amplitude, between -1 and 1.
    mode : int, optional
        The number of periods in the box, >= 1; default 1.
    axis : int, optional
        The index of the axis, 0 (the default) is x.
    phase : float, optional
        The phase [rad]; default 0.
    """

    quantity = "density"


@dataclass(frozen=True)
class TemperaturePerturbation(CosinePerturbation):
    """A cosine profile of the temperature along one axis of the loading box.

    The temperature of every velocity component is ``T (1 + amplitude cos(2 pi mode (x - lo) /
    L + phase))``, with ``lo`` and ``L`` the lower corner and the length of the loading box
    along ``axis`` (0 is x): the cosine of `DensityPerturbation`, for the temperature.

    Parameters
    ----------
    amplitude : float
        The relative amplitude, between -1 and 1.
    mode : int, optional
        The number of periods in the box, >= 1; default 1.
    axis : int, optional
        The index of the axis, 0 (the default) is x.
    phase : float, optional
        The phase [rad]; default 0.
    """

    quantity = "temperature"


#: the profiles of an `InitialLoading`, and the class of their cosines
_PERTURBATIONS: dict[str, type[CosinePerturbation]] = {
    "perturbations": DensityPerturbation,
    "temperature_perturbations": TemperaturePerturbation,
}


@dataclass(frozen=True)
class LoadingRegion(Params):
    """A box [m] in which markers are loaded or injected, from ``lower_bound`` to ``upper_bound``.

    Parameters
    ----------
    lower_bound : float, quantity or sequence, optional
        The lower corner [m], one value per axis; a scalar applies to every axis once
        the number of axes is known (:meth:`bounds`).
    upper_bound : float, quantity or sequence, optional
        The upper corner [m], in the same form. Give both bounds, or neither for the
        whole domain.
    """

    lower_bound: Any = unit_field("m", None)
    upper_bound: Any = unit_field("m", None)

    def normalize(self) -> None:
        """Store the bounds as tuples of floats."""
        if (self.lower_bound is None) != (self.upper_bound is None):
            raise ValueError("a loading region needs both lower_bound and upper_bound")
        for name in ("lower_bound", "upper_bound"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, tuple):
                self._set(
                    name, tuple(value) if isinstance(value, list) else (float(value),)
                )
            elif value is not None:
                self._set(name, tuple(float(v) for v in value))

    def validate(self) -> None:
        """Check that the box is not empty."""
        if self.lower_bound is None:
            return
        if len(self.lower_bound) != len(self.upper_bound):
            raise ValueError("lower_bound and upper_bound need as many values")
        if any(
            hi < lo for lo, hi in zip(self.lower_bound, self.upper_bound, strict=True)
        ):
            raise ValueError(
                f"upper_bound {self.upper_bound} must not be below lower_bound "
                f"{self.lower_bound}"
            )

    @property
    def is_whole_domain(self) -> bool:
        """Return whether no box is given: the markers fill the whole domain."""
        return self.lower_bound is None

    def bounds(
        self,
        ndim: int,
        domain_lower: Any = None,
        domain_upper: Any = None,
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return the lower and upper corner [m] with one value per axis.

        A scalar bound or a one-value region applies to every axis. A region with no
        bounds fills the whole domain.

        Parameters
        ----------
        ndim : int
            The number of axes.
        domain_lower : float, quantity or sequence, optional
            The lower corner of the domain [m], required for a region with no bounds.
        domain_upper : float, quantity or sequence, optional
            The upper corner of the domain [m], required for a region with no bounds.

        Returns
        -------
        tuple of tuple of float
            The lower and the upper corner.

        Raises
        ------
        ValueError
            If the domain's corners are needed and missing, or a bound does not have
            `ndim` values.
        """
        from plasma_params.domain import per_axis

        if self.is_whole_domain:
            if domain_lower is None or domain_upper is None:
                raise ValueError(
                    "a whole-domain loading needs the domain's lower and upper bounds"
                )
            return (
                tuple(
                    float(to_unit(value, "m", "domain_lower"))
                    for value in per_axis(domain_lower, ndim, "domain_lower")
                ),
                tuple(
                    float(to_unit(value, "m", "domain_upper"))
                    for value in per_axis(domain_upper, ndim, "domain_upper")
                ),
            )
        assert self.lower_bound is not None and self.upper_bound is not None
        lower = self.lower_bound[0] if len(self.lower_bound) == 1 else self.lower_bound
        upper = self.upper_bound[0] if len(self.upper_bound) == 1 else self.upper_bound
        return (
            tuple(float(v) for v in per_axis(lower, ndim, "lower_bound")),
            tuple(float(v) for v in per_axis(upper, ndim, "upper_bound")),
        )

    def to_dict(self) -> ConfigDict:
        """Return the bounds in metres, or ``{}`` for the whole domain."""
        if self.lower_bound is None:
            return {}
        return {
            "lower_bound": with_unit(self.lower_bound, "m"),
            "upper_bound": with_unit(self.upper_bound, "m"),
        }


@dataclass(frozen=True)
class InitialLoading(Params):
    """How the markers of a species are placed at the start.

    Parameters
    ----------
    drift : sequence of float or quantity, optional
        The mean velocity [m/s], one value per velocity component (fewer are padded with
        zeros).
    temperatures : sequence of float or quantity, optional
        The temperature of each velocity component [J, or eV and K]; by default the
        species' ``temperature`` for every one.
    quiet : bool, optional
        Ask for a quiet start: low-discrepancy positions, velocities by the inverse
        normal CDF.
    velocity_bases : tuple of int, optional
        The bases of the velocities of a quiet start, which decorrelate species loaded
        on the same positions.
    perturbations : sequence of DensityPerturbation or dict, optional
        Cosines that modulate the density. Those along one axis add up, the factors of
        several axes multiply.
    jitter : float, optional
        The random displacement of each position (standard deviation) as a fraction of
        the box length, wrapped into the box, to seed an instability from a quiet start;
        the temperature is the one at the displaced position.
    distribution : Distribution or dict, optional
        The shape of the velocity distribution: a `Maxwellian` by default, with `drift`
        and `temperatures`. `Kappa`, `Beam`, `LossCone` and `Tabulated` carry their own
        drift and shape.
    temperature_perturbations : sequence of TemperaturePerturbation or dict, optional
        Cosines that modulate the temperature of a Maxwellian, combined like
        `perturbations`.
    region : LoadingRegion or dict, optional
        The box in which the markers are placed, such as a layer or a slab; by default the
        whole domain. The ``number_density`` of the species is that in the box, outside it
        there are no markers, and the perturbations and the jitter are relative to the box.
    """

    drift: tuple[float, ...] = ()
    temperatures: tuple[float, ...] | None = None
    quiet: bool = False
    velocity_bases: tuple[int, ...] | None = None
    perturbations: tuple[DensityPerturbation, ...] = ()
    jitter: float = 0.0
    distribution: Distribution = field(default_factory=Maxwellian)
    temperature_perturbations: tuple[TemperaturePerturbation, ...] = ()
    region: LoadingRegion | None = None

    def normalize(self) -> None:
        """Convert the units, read the distribution and convert the perturbations."""
        drift = _speeds(self.drift)
        temperatures = _temperatures(self.temperatures)
        raw = self.distribution
        if isinstance(raw, dict):
            distribution = Distribution.from_dict(raw)
        elif isinstance(raw, Distribution):
            distribution = raw
        elif raw is None:
            distribution = Maxwellian()
        else:
            raise TypeError(
                f"distribution is a Distribution or its mapping, got {raw!r}"
            )
        if isinstance(distribution, Maxwellian):
            if drift and distribution.drift and drift != distribution.drift:
                raise ValueError(
                    "give drift on the loading or on the Maxwellian distribution, not both"
                )
            if (
                temperatures is not None
                and distribution.temperatures is not None
                and temperatures != distribution.temperatures
            ):
                raise ValueError(
                    "give temperatures on the loading or on the Maxwellian distribution, "
                    "not both"
                )
            combined_drift = distribution.drift or drift
            combined_temperatures = (
                distribution.temperatures
                if distribution.temperatures is not None
                else temperatures
            )
            distribution = Maxwellian(
                drift=combined_drift, temperatures=combined_temperatures
            )
            self._set("drift", combined_drift)
            self._set("temperatures", combined_temperatures)
        else:
            if drift or temperatures is not None:
                raise ValueError(
                    "with a non-Maxwellian distribution, give drift and temperatures on the "
                    "distribution, not on the loading"
                )
            self._set("drift", distribution.drift)
            self._set("temperatures", None)
        self._set("distribution", distribution)
        self._set("quiet", bool(self.quiet))
        if self.velocity_bases is not None:
            self._set("velocity_bases", tuple(int(b) for b in self.velocity_bases))
        for name, kind in _PERTURBATIONS.items():
            given = getattr(self, name)
            for p in given:
                if isinstance(p, CosinePerturbation) and not isinstance(p, kind):
                    raise TypeError(
                        f"{name} takes {kind.__name__}, got {type(p).__name__}"
                    )
            self._set(
                name, tuple(p if isinstance(p, kind) else kind(**p) for p in given)
            )
        self._set("jitter", float(self.jitter))
        region = LoadingRegion.from_value(self.region)
        whole = region is None or region.is_whole_domain
        self._set("region", None if whole else region)

    def validate(self) -> None:
        """Check the values."""
        if not all(math.isfinite(v) for v in self.drift):
            raise ValueError(f"drift must be finite, got {self.drift}")
        if self.temperatures is not None and not all(
            math.isfinite(t) and t >= 0.0 for t in self.temperatures
        ):
            raise ValueError(
                f"temperatures must be finite and >= 0, got {self.temperatures}"
            )
        if self.velocity_bases is not None and not self.quiet:
            raise ValueError("velocity_bases need a quiet start (quiet: true)")
        if not (math.isfinite(self.jitter) and self.jitter >= 0.0):
            raise ValueError(f"jitter must be finite and >= 0, got {self.jitter}")
        if self.temperature_perturbations and not isinstance(
            self.distribution, Maxwellian
        ):
            raise ValueError(
                "temperature_perturbations need a Maxwellian distribution, got "
                f"{type(self.distribution).__name__}"
            )
        if self.region is not None and any(
            not (math.isfinite(lo) and math.isfinite(hi) and lo < hi)
            for lo, hi in zip(
                self.region.lower_bound, self.region.upper_bound, strict=True
            )
        ):
            raise ValueError(
                "the region of a loading needs finite bounds a distance apart, got "
                f"{self.region.lower_bound} to {self.region.upper_bound} m"
            )

    @classmethod
    def json_schema(cls) -> ConfigDict:
        """Return the schema of the file form: speeds, temperatures and distributions."""
        from plasma_params.schema import dataclass_schema, quantity

        return dataclass_schema(
            cls,
            {
                "drift": quantity("m/s", per_axis=True),
                "temperatures": quantity("J", per_axis=True),
                "distribution": DISTRIBUTION_SCHEMA,
            },
        )

    def check(self, species: str, ndim: int, nvel: int) -> None:
        """Raise unless the loading fits a species of ``ndim`` axes and ``nvel`` velocities.

        Parameters
        ----------
        species : str
            The name of the species, for the messages.
        ndim : int
            The number of axes of the domain.
        nvel : int
            The number of velocity components of the model.

        Raises
        ------
        ValueError
            If the drift, the temperatures or a perturbation do not fit, or the
            perturbations along an axis add up to an amplitude of 1 or more.
        """
        if len(self.drift) > nvel:
            raise ValueError(
                f"species {species!r}: drift has {len(self.drift)} components, "
                f"the model nvel = {nvel}"
            )
        temperatures = (
            self.distribution.temperatures
            if isinstance(self.distribution, (Maxwellian, Kappa))
            else None
        )
        if temperatures is not None and len(temperatures) != nvel:
            raise ValueError(
                f"species {species!r}: temperatures has {len(temperatures)} "
                f"components, the model nvel = {nvel}"
            )
        for name, kind in _PERTURBATIONS.items():
            perturbations = getattr(self, name)
            for perturbation in perturbations:
                if perturbation.axis >= ndim:
                    raise ValueError(
                        f"species {species!r}: {kind.quantity} perturbation along axis "
                        f"{perturbation.axis}, the grid has {ndim}"
                    )
            for axis in range(ndim):
                total = sum(abs(p.amplitude) for p in perturbations if p.axis == axis)
                if total >= 1.0:
                    raise ValueError(
                        f"species {species!r}: the {kind.quantity} perturbations along "
                        f"axis {axis} add up to |amplitude| {total} >= 1 (negative "
                        f"{kind.quantity})"
                    )

    def drift_of(self, nvel: int) -> tuple[float, ...]:
        """Return the drift with one value per velocity component.

        Parameters
        ----------
        nvel : int
            The number of velocity components.

        Returns
        -------
        tuple of float
            The drift [m/s], padded with zeros.

        Raises
        ------
        ValueError
            If the drift has more than `nvel` components.
        """
        return self.distribution.drift_of(nvel)

    def temperatures_of(
        self, nvel: int, temperature: float, mass: float
    ) -> tuple[float, ...]:
        """Return the temperature [J] of each velocity component.

        Parameters
        ----------
        nvel : int
            The number of velocity components.
        temperature : float
            The temperature [J] of the species, for a distribution without its own.
        mass : float
            The mass of the species [kg].

        Returns
        -------
        tuple of float
            The temperatures, one per component.

        Raises
        ------
        ValueError
            If the distribution has another number of temperatures than `nvel`.
        """
        return self.distribution.component_temperatures(nvel, mass, temperature)

    def thermal_speeds(
        self, nvel: int, temperature: float, mass: float
    ) -> tuple[float, ...]:
        """Return the thermal speed ``sqrt(T / m)`` of each velocity component.

        Parameters
        ----------
        nvel : int
            The number of velocity components.
        temperature : float
            The temperature [J] of the species, for a distribution without its own.
        mass : float
            The mass of the species [kg].

        Returns
        -------
        tuple of float
            The thermal speeds [m/s], one per component.

        Raises
        ------
        ValueError
            If the distribution has another number of temperatures than `nvel`.
        """
        return self.distribution.thermal_speeds(nvel, mass, temperature)

    def mean_temperature(self, temperature: float, mass: float) -> float:
        """Return the scalar temperature [J] of the distribution moment.

        Parameters
        ----------
        temperature : float
            The temperature [J] of the species, for a distribution without its own.
        mass : float
            The mass of the species [kg].

        Returns
        -------
        float
            The temperature.
        """
        return self.distribution.mean_temperature(mass, temperature)

    def thermal_speed(self, temperature: float, mass: float) -> float:
        """Return the scalar thermal speed [m/s] of the distribution.

        Parameters
        ----------
        temperature : float
            The temperature [J] of the species, for a distribution without its own.
        mass : float
            The mass of the species [kg].

        Returns
        -------
        float
            The thermal speed.
        """
        return math.sqrt(self.mean_temperature(temperature, mass) / mass)

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form (m/s, temperatures in eV), without defaults."""
        params: ConfigDict = {}
        if isinstance(self.distribution, Maxwellian):
            if self.drift:
                params["drift"] = with_unit(list(self.drift), "m/s")
            if self.temperatures is not None:
                params["temperatures"] = temperatures_to_eV(self.temperatures)
        else:
            params["distribution"] = self.distribution.to_dict()
        if self.quiet:
            params["quiet"] = True
        if self.velocity_bases is not None:
            params["velocity_bases"] = list(self.velocity_bases)
        if self.perturbations:
            params["perturbations"] = [p.to_dict() for p in self.perturbations]
        if self.temperature_perturbations:
            params["temperature_perturbations"] = [
                p.to_dict() for p in self.temperature_perturbations
            ]
        if self.jitter:
            params["jitter"] = self.jitter
        if self.region is not None:
            params["region"] = self.region.to_dict()
        return params
