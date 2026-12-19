"""How the markers of a species are placed at the start: region, drift, temperatures, noise.

::

    InitialLoading(
        drift=["1e6 m/s"],
        temperatures=["1 eV", "2 eV", "2 eV"],
        quiet=True,
        perturbations=[DensityPerturbation(amplitude=0.01, mode=1)],
    )

Speeds are m/s (or strings such as ``"1 km/s"``), temperatures J (or eV, K); a temperature is
written to a file in eV.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from plasma_params._types import ConfigDict
from plasma_params.base import Params
from plasma_params.units import to_unit, unit_field, with_unit, with_unit_exact


def temperatures_to_eV(temperatures: tuple[float, ...]) -> list[str]:
    """Return temperatures [J] as the strings of a file, in eV."""
    return with_unit_exact(list(temperatures), "eV", "J")


@dataclass(frozen=True)
class DensityPerturbation(Params):
    """A cosine perturbation of the density along one axis of the loading box.

    The density is ``n0 (1 + amplitude cos(2 pi mode (x - lo) / L + phase))``, with ``lo`` and
    ``L`` the lower corner and the length of the loading box along ``axis`` (0 is x).
    """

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
                "a density perturbation needs a finite amplitude and phase, got "
                f"{self.amplitude} and {self.phase}"
            )
        if not abs(self.amplitude) < 1.0:
            raise ValueError(
                f"a density perturbation needs |amplitude| < 1, got {self.amplitude}"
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


def _speeds(value: Any) -> tuple[float, ...]:
    if value is None:
        return ()
    converted = to_unit(value, "m/s", "drift")
    if isinstance(converted, (int, float)):
        converted = [converted]
    return tuple(float(item) for item in converted)


def _temperatures(value: Any) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, int, float)) or (
        hasattr(value, "isscalar") and value.isscalar
    ):
        value = [value]
    return tuple(float(to_unit(item, "J", "temperatures")) for item in value)


@dataclass(frozen=True)
class InitialLoading(Params):
    """How the markers of a species are placed at the start.

    ``drift`` is the mean velocity, one value per velocity component (fewer are padded with
    zeros); ``temperatures`` the temperature of each velocity component (default: the species'
    ``temperature`` for every one). ``quiet`` asks for a quiet start (low-discrepancy positions,
    velocities by the inverse normal CDF), whose ``velocity_bases`` decorrelate species loaded
    on the same positions. ``perturbations`` modulate the density (`DensityPerturbation`).
    ``jitter`` displaces each position at random by that fraction of the box length (standard
    deviation), wrapped into the box, to seed an instability from a quiet start.
    """

    drift: tuple[float, ...] = ()
    temperatures: tuple[float, ...] | None = None
    quiet: bool = False
    velocity_bases: tuple[int, ...] | None = None
    perturbations: tuple[DensityPerturbation, ...] = ()
    jitter: float = 0.0

    def normalize(self) -> None:
        """Convert the units and the perturbations."""
        self._set("drift", _speeds(self.drift))
        self._set("temperatures", _temperatures(self.temperatures))
        self._set("quiet", bool(self.quiet))
        if self.velocity_bases is not None:
            self._set("velocity_bases", tuple(int(b) for b in self.velocity_bases))
        self._set(
            "perturbations",
            tuple(
                p if isinstance(p, DensityPerturbation) else DensityPerturbation(**p)
                for p in self.perturbations
            ),
        )
        self._set("jitter", float(self.jitter))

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

    @classmethod
    def json_schema(cls) -> ConfigDict:
        """Return the schema of the file form: speeds and temperatures with their units."""
        from plasma_params.schema import dataclass_schema, quantity

        return dataclass_schema(
            cls,
            {
                "drift": quantity("m/s", per_axis=True),
                "temperatures": quantity("J", per_axis=True),
            },
        )

    def check(self, species: str, ndim: int, nvel: int) -> None:
        """Raise unless the loading fits a species of ``ndim`` axes and ``nvel`` velocities."""
        if len(self.drift) > nvel:
            raise ValueError(
                f"species {species!r}: drift has {len(self.drift)} components, "
                f"the model nvel = {nvel}"
            )
        if self.temperatures is not None and len(self.temperatures) != nvel:
            raise ValueError(
                f"species {species!r}: temperatures has {len(self.temperatures)} "
                f"components, the model nvel = {nvel}"
            )
        for perturbation in self.perturbations:
            if perturbation.axis >= ndim:
                raise ValueError(
                    f"species {species!r}: perturbation along axis "
                    f"{perturbation.axis}, the grid has {ndim}"
                )
        for axis in range(ndim):
            total = sum(abs(p.amplitude) for p in self.perturbations if p.axis == axis)
            if total >= 1.0:
                raise ValueError(
                    f"species {species!r}: the perturbations along axis {axis} "
                    f"add up to |amplitude| {total} >= 1 (negative density)"
                )

    def drift_of(self, nvel: int) -> tuple[float, ...]:
        """Return the drift with one value per velocity component."""
        return self.drift + (0.0,) * (nvel - len(self.drift))

    def thermal_speeds(
        self, nvel: int, temperature: float, mass: float
    ) -> tuple[float, ...]:
        """Return the thermal speed ``sqrt(T / m)`` of each velocity component."""
        temperatures = (
            (temperature,) * nvel if self.temperatures is None else self.temperatures
        )
        return tuple((t / mass) ** 0.5 for t in temperatures)

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form (m/s, temperatures in eV), without defaults."""
        params: ConfigDict = {}
        if self.drift:
            params["drift"] = with_unit(list(self.drift), "m/s")
        if self.temperatures is not None:
            params["temperatures"] = temperatures_to_eV(self.temperatures)
        if self.quiet:
            params["quiet"] = True
        if self.velocity_bases is not None:
            params["velocity_bases"] = list(self.velocity_bases)
        if self.perturbations:
            params["perturbations"] = [p.to_dict() for p in self.perturbations]
        if self.jitter:
            params["jitter"] = self.jitter
        return params


@dataclass(frozen=True)
class LoadingRegion(Params):
    """A box [m] in which markers are loaded or injected, from ``lower_bound`` to ``upper_bound``.

    One value per axis (a scalar applies to every axis once the number of axes is known, see
    :meth:`bounds`).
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
        bounds fills the whole domain, whose corners ``domain_lower`` and ``domain_upper``
        are then required.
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
