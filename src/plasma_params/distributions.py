"""Velocity distributions for initial loading: Maxwellian, kappa, beam, loss cone and table.

A distribution describes the shape of the marker velocities; its moments are

* ``density``: the integral of the speed probability density (1 for the analytic shapes),
* ``drift``: the mean velocity per component [m/s],
* ``temperatures``: the kinetic temperature per velocity component [J],
* ``thermal_speeds``: ``sqrt(T / m)`` per component [m/s].

Constructor fields (velocities in m/s, temperatures in J or with a unit such as "2 eV", angles
in radians):

* `Maxwellian(drift=(), temperatures=None)`: the default. ``drift`` and per-component
  ``temperatures`` describe the gas; ``None`` temperatures take the species temperature.
* `Kappa(kappa, drift=(), temperatures=None)`: a kappa distribution with ``kappa > 3/2``;
  ``kappa`` sets the tail, ``temperatures`` the effective temperature (the same moments as a
  Maxwellian at that temperature).
* `Beam(spread, drift=())`: a drifting distribution with a positive Gaussian ``spread`` [m/s]
  per component (its temperature is ``m spread^2``).
* `LossCone(temperature, loss_angle, drift=())`: a Maxwellian with the pitch angles inside the
  loss cone of half-angle ``loss_angle`` [rad] (``0 < loss_angle < pi/2``) empty, symmetric
  around the parallel direction (the last velocity component holds the magnetic field).
* `Tabulated(knots, values, drift=())`: a speed distribution tabulated at ``knots`` [m/s], at
  least two strictly increasing non-negative knots with finite non-negative ``values``;
  linear between the knots and zero outside. Its moments integrate the table.

Each ``evaluate(v, mass=1.0, temperature=None)`` returns the 3D speed probability density
[1/(m/s)] at speed ``v`` [m/s] (scalar or array); ``mass`` [kg] converts temperatures to
thermal speeds and ``temperature`` is the fallback when ``temperatures`` is ``None``.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from plasma_params._types import Array, ConfigDict
from plasma_params.base import Params
from plasma_params.units import to_unit, with_unit, with_unit_exact

#: the velocity distribution kinds in the file form
DISTRIBUTION_KINDS = ("maxwellian", "kappa", "beam", "loss_cone", "tabulated")


def _speeds(value: Any) -> tuple[float, ...]:
    """Convert drift [m/s] (numbers, magnitudes with units or strings) to a tuple."""
    if value is None:
        return ()
    converted = to_unit(value, "m/s", "drift")
    if isinstance(converted, (int, float)):
        converted = [converted]
    return tuple(float(item) for item in converted)


def _temperatures(value: Any) -> tuple[float, ...] | None:
    """Convert temperatures [J] (numbers, magnitudes with units or strings) to a tuple."""
    if value is None:
        return None
    if isinstance(value, (str, int, float)) or (
        hasattr(value, "isscalar") and value.isscalar
    ):
        value = [value]
    return tuple(float(to_unit(item, "J", "temperatures")) for item in value)


def _number(value: Any, name: str) -> float:
    """Return ``value`` as a finite float, refusing bools and non-numeric values."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"the {name} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"the {name} must be finite, got {value!r}")
    return number


def _positive(value: Any, name: str, *, allow_zero: bool = False) -> float:
    """Return a finite number > 0 (or >= 0 with ``allow_zero``)."""
    number = _number(value, name)
    if number < 0.0 or (number == 0.0 and not allow_zero):
        relation = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"the {name} must be {relation}, got {value!r}")
    return number


def _floats(value: Any, name: str) -> tuple[float, ...]:
    """Convert a sequence of plain finite numbers."""
    if isinstance(value, (str, bytes, dict)):
        raise ValueError(f"{name} is a sequence of numbers, got {value!r}")
    try:
        items = list(value)
    except TypeError as error:
        raise ValueError(f"{name} is a sequence of numbers, got {value!r}") from error
    return tuple(_number(item, name) for item in items)


def _as_speed(v: Array | float | None) -> Array:
    """Return the speed argument ``v`` [m/s] as a float array; ``None`` is 0."""
    return np.asarray(0.0 if v is None else v, dtype=float)


def _speed_pdf(v: Array, v_th: float, *, kappa: float | None = None) -> Array:
    """Return the 3D speed PDF of a Maxwellian (or kappa) with thermal speed ``v_th``."""
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        if kappa is None:
            values = (
                math.sqrt(2.0 / math.pi)
                * v**2
                / v_th**3
                * np.exp(-(v**2) / (2.0 * v_th**2))
            )
        else:
            factor = (2.0 * kappa - 3.0) * v_th**2
            constant = (
                4.0
                * math.gamma(kappa + 1.0)
                / (
                    math.sqrt(math.pi)
                    * math.gamma(kappa - 0.5)
                    * ((2.0 * kappa - 3.0) ** 1.5)
                    * v_th**3
                )
            )
            values = constant * v**2 * (1.0 + v**2 / factor) ** (-(kappa + 1.0))
    return np.where(v < 0.0, 0.0, values)


def _drift_magnitude(drift: tuple[float, ...]) -> float:
    """Return the magnitude [m/s] of a drift vector."""
    return math.sqrt(sum(component * component for component in drift))


def _drifting_speed_pdf(v: Array, v_th: float, drift: float) -> Array:
    """Return the 3D speed PDF of a drifting Maxwellian with speed ``drift`` and ``v_th``."""
    if drift == 0.0:
        return _speed_pdf(v, v_th)
    x = v * drift / v_th**2
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        base = np.exp(-(v**2 + drift**2) / (2.0 * v_th**2))
        small = np.abs(x) < 1e-4
        series = 1.0 + x**2 / 6.0 + x**4 / 120.0
        safe = np.where(np.abs(x) < 1e-12, 1.0, 2.0 * x)
        first = np.exp(-((v - drift) ** 2) / (2.0 * v_th**2))
        second = np.exp(-((v + drift) ** 2) / (2.0 * v_th**2))
        factor = np.where(small, base * series, (first - second) / safe)
        values = math.sqrt(2.0 / math.pi) * v**2 / v_th**3 * factor
    return np.where(v < 0.0, 0.0, values)


def _kappa_drifting_speed_pdf(
    v: Array, v_th: float, kappa: float, drift: float
) -> Array:
    """Return the 3D speed PDF of a drifting kappa distribution."""
    if drift == 0.0:
        return _speed_pdf(v, v_th, kappa=kappa)
    factor = (2.0 * kappa - 3.0) * v_th**2
    velocity_norm = (
        math.gamma(kappa + 1.0) / (math.pi * factor) ** 1.5 / math.gamma(kappa - 0.5)
    )
    b = factor + v**2 + drift**2
    x = 2.0 * v * drift / b
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        small = np.abs(x) < 1e-4
        series = 1.0 + (kappa + 1.0) * (kappa + 2.0) / 6.0 * x**2
        safe = np.where(np.abs(x) < 1e-12, 1.0, 2.0 * kappa * x)
        exact = ((1.0 - x) ** (-kappa) - (1.0 + x) ** (-kappa)) / safe
        angular = np.where(small, series, exact)
        values = (
            4.0
            * math.pi
            * v**2
            * velocity_norm
            * (factor / b) ** (kappa + 1.0)
            * angular
        )
    return np.where(v < 0.0, 0.0, values)


def _loss_cone_drifting_speed_pdf(
    v: float, v_th: float, loss_angle: float, drift: tuple[float, ...]
) -> float:
    """Return the speed PDF of a drifting loss-cone distribution at one speed."""
    if v == 0.0:
        return 0.0
    cos_angle = math.cos(loss_angle)
    sin2 = 1.0 - cos_angle**2
    components = list(drift) + [0.0] * (3 - len(drift))
    if len(drift) == 1:
        components = [0.0, 0.0, drift[0]]
    elif len(drift) == 2:
        components = [drift[0], 0.0, drift[1]]
    vx, vy, vz = components[:3]
    sigma3 = (2.0 * math.pi * v_th**2) ** 1.5
    prefactor = 2.0 * math.pi * v * v / (cos_angle * sigma3)
    if vx == 0.0 and vy == 0.0:
        a = v * v + vz * vz
        discriminant = cos_angle**2 * (v * v - vz * vz * sin2)
        if discriminant <= 0.0:
            return 0.0
        root = math.sqrt(discriminant)
        mu1 = (vz * sin2 - root) / v
        mu2 = (vz * sin2 + root) / v
        low, high = max(-1.0, mu1), min(1.0, mu2)
        if low >= high:
            return 0.0
        slope = v * vz / v_th**2
        exponent_low = -(a - 2.0 * v * vz * low) / (2.0 * v_th**2)
        exponent_high = -(a - 2.0 * v * vz * high) / (2.0 * v_th**2)
        if abs(slope) < 1e-12:
            integral = math.exp(exponent_low) * (high - low)
        else:
            integral = (math.exp(exponent_high) - math.exp(exponent_low)) / slope
        return prefactor * integral
    mu_nodes, mu_weights = np.polynomial.legendre.leggauss(96)
    phi_nodes = np.linspace(0.0, 2.0 * math.pi, 65)[:-1]
    dphi = 2.0 * math.pi / len(phi_nodes)
    cos_theta = mu_nodes[:, None]
    sin_theta = np.sqrt(1.0 - cos_theta**2)
    cos_phi = np.cos(phi_nodes)[None, :]
    sin_phi = np.sin(phi_nodes)[None, :]
    wx = v * sin_theta * cos_phi - vx
    wy = v * sin_theta * sin_phi - vy
    wz = v * cos_theta - vz
    norm2 = wx**2 + wy**2 + wz**2
    allowed = wz**2 <= cos_angle**2 * norm2
    weights = mu_weights[:, None] * dphi
    values = np.exp(-norm2 / (2.0 * v_th**2)) * allowed * weights
    return float(v * v / (cos_angle * sigma3) * values.sum())


@dataclass(frozen=True)
class Moments:
    """The moments of a velocity distribution: density, drift, temperature, thermal speed."""

    density: float
    drift: tuple[float, ...]
    temperature: float
    thermal_speed: float
    temperatures: tuple[float, ...]
    thermal_speeds: tuple[float, ...]


class Distribution(Params):
    """Base of the velocity distributions; see the module docstring for the fields."""

    kind: ClassVar[str] = ""
    drift: tuple[float, ...]

    @classmethod
    def from_dict(cls, params: ConfigDict) -> Distribution:
        """Read a distribution mapping; ``kind`` selects the distribution."""
        if not isinstance(params, dict):
            raise TypeError(f"a distribution is a mapping, got {params!r}")
        if cls is Distribution:
            kind = params.get("kind")
            if kind is None:
                raise ValueError(
                    f"a distribution needs a kind, one of {list(DISTRIBUTION_KINDS)}"
                )
            if not isinstance(kind, str):
                raise ValueError(
                    f"a distribution kind is a string, one of "
                    f"{list(DISTRIBUTION_KINDS)}, got {kind!r}"
                )
            distribution_type = _DISTRIBUTIONS.get(kind)
            if distribution_type is None:
                raise ValueError(
                    f"unknown distribution kind {kind!r}; one of "
                    f"{list(DISTRIBUTION_KINDS)}"
                )
            cls = distribution_type
        else:
            kind = params.get("kind", cls.kind)
            if not isinstance(kind, str):
                raise ValueError(
                    f"a {cls.kind} distribution kind is a string, got {kind!r}"
                )
            if kind != cls.kind:
                raise ValueError(
                    f"a {cls.kind} distribution has kind {cls.kind!r}, got {kind!r}"
                )
        names = {
            entry.name
            for entry in dataclasses.fields(cls)  # type: ignore[arg-type]
        }
        unknown = sorted(set(params) - names - {"kind"})
        if unknown:
            raise ValueError(
                f"a {cls.kind} distribution has unknown parameter(s) {unknown}; "
                f"known: {sorted(names)}"
            )
        values = {name: value for name, value in params.items() if name != "kind"}
        missing = [
            entry.name
            for entry in dataclasses.fields(cls)  # type: ignore[arg-type]
            if entry.name not in values
            and entry.default is dataclasses.MISSING
            and entry.default_factory is dataclasses.MISSING
        ]
        if missing:
            raise ValueError(f"a {cls.kind} distribution needs {missing}")
        return cls(**values)

    @classmethod
    def from_value(cls, value: Any) -> Distribution:
        """Return ``value`` as a distribution: a mapping, an instance or ``None``."""
        if value is None:
            return Maxwellian()
        if isinstance(value, Distribution):
            return value
        if isinstance(value, dict):
            return Distribution.from_dict(value)
        raise TypeError(
            f"a distribution is a Distribution or its mapping, got {value!r}"
        )

    @property
    def density(self) -> float:
        """Return the zeroth moment of the speed distribution."""
        return 1.0

    def drift_of(self, nvel: int) -> tuple[float, ...]:
        """Return the drift with one value per velocity component."""
        if len(self.drift) > nvel:
            raise ValueError(f"drift has {len(self.drift)} components, nvel = {nvel}")
        return self.drift + (0.0,) * (nvel - len(self.drift))

    def _fallback_temperature(self, temperature: float | None) -> float:
        if temperature is None:
            raise ValueError(
                f"a {self.kind} distribution needs temperatures or a fallback temperature"
            )
        return _positive(temperature, "temperature", allow_zero=True)

    def component_temperatures(
        self,
        nvel: int,
        mass: float = 1.0,
        temperature: float | None = None,
    ) -> tuple[float, ...]:
        """Return the kinetic temperature [J] of each velocity component."""
        raise NotImplementedError

    def thermal_speeds(
        self,
        nvel: int,
        mass: float = 1.0,
        temperature: float | None = None,
    ) -> tuple[float, ...]:
        """Return ``sqrt(T / m)`` [m/s] of each velocity component."""
        return tuple(
            math.sqrt(t / mass)
            for t in self.component_temperatures(nvel, mass, temperature)
        )

    def evaluate(
        self,
        v: Array | float | None = None,
        mass: float = 1.0,
        temperature: float | None = None,
    ) -> Any:
        """Return the 3D speed PDF [1/(m/s)] at speed ``v`` [m/s]."""
        raise NotImplementedError

    def moments(
        self,
        mass: float = 1.0,
        nvel: int = 3,
        temperature: float | None = None,
    ) -> Moments:
        """Return the density, drift, temperatures and thermal speeds of the distribution."""
        temperatures = self.component_temperatures(nvel, mass, temperature)
        thermal_speeds = self.thermal_speeds(nvel, mass, temperature)
        mean_temperature = self.mean_temperature(mass, temperature)
        mean_thermal_speed = math.sqrt(mean_temperature / mass)
        return Moments(
            density=self.density,
            drift=self.drift_of(nvel),
            temperature=mean_temperature,
            thermal_speed=mean_thermal_speed,
            temperatures=temperatures,
            thermal_speeds=thermal_speeds,
        )

    def mean_temperature(
        self, mass: float = 1.0, temperature: float | None = None
    ) -> float:
        """Return the scalar (average per component) temperature [J]."""
        temperatures = self.component_temperatures(1, mass, temperature)
        return temperatures[0]

    def _base_dict(self, **fields: Any) -> ConfigDict:
        """Return the file form with ``kind`` and the given fields."""
        return {"kind": self.kind, **fields}

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form, with ``kind`` and the fields."""
        raise NotImplementedError


@dataclass(frozen=True)
class Maxwellian(Distribution):
    """A Maxwellian with drift [m/s] and per-component temperatures [J]."""

    drift: tuple[float, ...] = ()
    temperatures: tuple[float, ...] | None = None
    kind: ClassVar[str] = "maxwellian"

    def normalize(self) -> None:
        """Convert the drift and temperatures to SI tuples."""
        self._set("drift", _speeds(self.drift))
        self._set("temperatures", _temperatures(self.temperatures))

    def validate(self) -> None:
        """Check finite drift and non-negative temperatures."""
        if not all(math.isfinite(v) for v in self.drift):
            raise ValueError(f"drift must be finite, got {self.drift}")
        if self.temperatures is not None and not all(
            math.isfinite(t) and t >= 0.0 for t in self.temperatures
        ):
            raise ValueError(
                f"temperatures must be finite and >= 0, got {self.temperatures}"
            )

    def component_temperatures(
        self,
        nvel: int,
        mass: float = 1.0,
        temperature: float | None = None,
    ) -> tuple[float, ...]:
        """Return the per-component temperatures [J], falling back to ``temperature``."""
        if self.temperatures is None:
            fallback = self._fallback_temperature(temperature)
            return (fallback,) * nvel
        if len(self.temperatures) != nvel:
            raise ValueError(
                f"temperatures has {len(self.temperatures)} components, nvel = {nvel}"
            )
        return self.temperatures

    def mean_temperature(
        self, mass: float = 1.0, temperature: float | None = None
    ) -> float:
        """Return the mean of the component temperatures [J]."""
        if self.temperatures is None:
            return self._fallback_temperature(temperature)
        return sum(self.temperatures) / len(self.temperatures)

    def evaluate(
        self,
        v: Array | float | None = None,
        mass: float = 1.0,
        temperature: float | None = None,
    ) -> Any:
        """Return the Maxwellian 3D speed PDF [1/(m/s)] at speed ``v`` [m/s]."""
        speed = _as_speed(v)
        mean = self.mean_temperature(mass, temperature)
        v_th = math.sqrt(mean / mass)
        if v_th == 0.0:
            raise ValueError("the Maxwellian speed PDF needs a temperature > 0")
        values = _drifting_speed_pdf(speed, v_th, _drift_magnitude(self.drift))
        return float(values) if speed.shape == () else values

    def to_dict(self) -> ConfigDict:
        """Return the file form in m/s and eV."""
        params: ConfigDict = {"kind": self.kind}
        if self.drift:
            params["drift"] = with_unit(list(self.drift), "m/s")
        if self.temperatures is not None:
            params["temperatures"] = [
                with_unit_exact(t, "eV", "J") for t in self.temperatures
            ]
        return params


@dataclass(frozen=True)
class Kappa(Distribution):
    """A kappa distribution with ``kappa > 3/2`` and the moments of its temperature."""

    kappa: float
    drift: tuple[float, ...] = ()
    temperatures: tuple[float, ...] | None = None
    kind: ClassVar[str] = "kappa"

    def normalize(self) -> None:
        """Convert the drift and temperatures to SI tuples."""
        self._set("drift", _speeds(self.drift))
        self._set("temperatures", _temperatures(self.temperatures))

    def validate(self) -> None:
        """Check that ``kappa > 3/2``, the drift is finite and temperatures are valid."""
        value = _number(self.kappa, "kappa")
        if not value > 1.5:
            raise ValueError(f"kappa must be > 3/2, got {self.kappa!r}")
        if not all(math.isfinite(v) for v in self.drift):
            raise ValueError(f"drift must be finite, got {self.drift}")
        if self.temperatures is not None and not all(
            math.isfinite(t) and t >= 0.0 for t in self.temperatures
        ):
            raise ValueError(
                f"temperatures must be finite and >= 0, got {self.temperatures}"
            )

    def component_temperatures(
        self,
        nvel: int,
        mass: float = 1.0,
        temperature: float | None = None,
    ) -> tuple[float, ...]:
        """Return the per-component effective temperatures [J]."""
        if self.temperatures is None:
            fallback = self._fallback_temperature(temperature)
            return (fallback,) * nvel
        if len(self.temperatures) != nvel:
            raise ValueError(
                f"temperatures has {len(self.temperatures)} components, nvel = {nvel}"
            )
        return self.temperatures

    def mean_temperature(
        self, mass: float = 1.0, temperature: float | None = None
    ) -> float:
        """Return the mean of the component temperatures [J]."""
        if self.temperatures is None:
            return self._fallback_temperature(temperature)
        return sum(self.temperatures) / len(self.temperatures)

    def evaluate(
        self,
        v: Array | float | None = None,
        mass: float = 1.0,
        temperature: float | None = None,
    ) -> Any:
        """Return the kappa 3D speed PDF [1/(m/s)] at speed ``v`` [m/s]."""
        speed = _as_speed(v)
        mean = self.mean_temperature(mass, temperature)
        v_th = math.sqrt(mean / mass)
        if v_th == 0.0:
            raise ValueError("the kappa speed PDF needs a temperature > 0")
        values = _kappa_drifting_speed_pdf(
            speed, v_th, float(self.kappa), _drift_magnitude(self.drift)
        )
        return float(values) if speed.shape == () else values

    def to_dict(self) -> ConfigDict:
        """Return the file form in m/s and eV."""
        params: ConfigDict = {"kind": self.kind, "kappa": float(self.kappa)}
        if self.drift:
            params["drift"] = with_unit(list(self.drift), "m/s")
        if self.temperatures is not None:
            params["temperatures"] = [
                with_unit_exact(t, "eV", "J") for t in self.temperatures
            ]
        return params


@dataclass(frozen=True)
class Beam(Distribution):
    """A beam with drift [m/s] and Gaussian spread [m/s] per velocity component."""

    spread: float
    drift: tuple[float, ...] = ()
    kind: ClassVar[str] = "beam"

    def normalize(self) -> None:
        """Convert the drift and spread to SI floats."""
        self._set("drift", _speeds(self.drift))
        self._set("spread", float(to_unit(self.spread, "m/s", "spread")))

    def validate(self) -> None:
        """Check that the spread is positive and the drift is finite."""
        if not (math.isfinite(self.spread) and self.spread > 0.0):
            raise ValueError(f"beam spread must be finite and > 0, got {self.spread}")
        if not all(math.isfinite(v) for v in self.drift):
            raise ValueError(f"drift must be finite, got {self.drift}")

    def component_temperatures(
        self,
        nvel: int,
        mass: float = 1.0,
        temperature: float | None = None,
    ) -> tuple[float, ...]:
        """Return ``m spread^2`` for each velocity component."""
        return (mass * self.spread**2,) * nvel

    def thermal_speeds(
        self,
        nvel: int,
        mass: float = 1.0,
        temperature: float | None = None,
    ) -> tuple[float, ...]:
        """Return the spread for each velocity component."""
        return (self.spread,) * nvel

    def mean_temperature(
        self, mass: float = 1.0, temperature: float | None = None
    ) -> float:
        """Return ``m spread^2``."""
        return mass * self.spread**2

    def evaluate(
        self,
        v: Array | float | None = None,
        mass: float = 1.0,
        temperature: float | None = None,
    ) -> Any:
        """Return the 3D speed PDF of the beam's Gaussian spread at speed ``v`` [m/s]."""
        speed = _as_speed(v)
        values = _drifting_speed_pdf(speed, self.spread, _drift_magnitude(self.drift))
        return float(values) if speed.shape == () else values

    def to_dict(self) -> ConfigDict:
        """Return the file form in m/s."""
        params: ConfigDict = {
            "kind": self.kind,
            "spread": with_unit(self.spread, "m/s"),
        }
        if self.drift:
            params["drift"] = with_unit(list(self.drift), "m/s")
        return params


@dataclass(frozen=True)
class LossCone(Distribution):
    """A Maxwellian with a loss cone of half-angle ``loss_angle`` [rad] along the last axis."""

    temperature: float
    loss_angle: float
    drift: tuple[float, ...] = ()
    kind: ClassVar[str] = "loss_cone"

    def normalize(self) -> None:
        """Convert the drift, temperature and angle to SI floats."""
        self._set("drift", _speeds(self.drift))
        self._set("temperature", float(to_unit(self.temperature, "J", "temperature")))
        self._set("loss_angle", _number(self.loss_angle, "loss_angle"))

    def validate(self) -> None:
        """Check that the temperature and angle are in their valid ranges."""
        if not (math.isfinite(self.temperature) and self.temperature > 0.0):
            raise ValueError(
                f"loss_cone temperature must be finite and > 0, got {self.temperature}"
            )
        if not (0.0 < self.loss_angle < math.pi / 2.0):
            raise ValueError(
                f"loss_angle must be in (0, pi/2) rad, got {self.loss_angle}"
            )
        if not all(math.isfinite(v) for v in self.drift):
            raise ValueError(f"drift must be finite, got {self.drift}")

    def component_temperatures(
        self,
        nvel: int,
        mass: float = 1.0,
        temperature: float | None = None,
    ) -> tuple[float, ...]:
        """Return per-component temperatures: perpendicular, final component parallel."""
        cos2 = math.cos(self.loss_angle) ** 2
        parallel = self.temperature * cos2
        perpendicular = self.temperature * (3.0 - cos2) / 2.0
        if nvel == 1:
            return (parallel,)
        return (perpendicular,) * (nvel - 1) + (parallel,)

    def mean_temperature(
        self, mass: float = 1.0, temperature: float | None = None
    ) -> float:
        """Return the scalar temperature, the average of the parallel and perpendicular ones."""
        return self.temperature

    def evaluate(
        self,
        v: Array | float | None = None,
        mass: float = 1.0,
        temperature: float | None = None,
    ) -> Any:
        """Return the speed PDF [1/(m/s)] of the loss-cone distribution at speed ``v``."""
        speed = _as_speed(v)
        v_th = math.sqrt(self.temperature / mass)
        if not self.drift:
            values = _speed_pdf(speed, v_th)
        elif speed.shape == ():
            values = _loss_cone_drifting_speed_pdf(
                float(speed), v_th, self.loss_angle, self.drift
            )
        else:
            values = np.array(
                [
                    _loss_cone_drifting_speed_pdf(
                        float(s), v_th, self.loss_angle, self.drift
                    )
                    for s in speed.ravel()
                ],
                dtype=float,
            ).reshape(speed.shape)
        return float(values) if speed.shape == () else values

    def to_dict(self) -> ConfigDict:
        """Return the file form in m/s, eV and rad."""
        params: ConfigDict = {
            "kind": self.kind,
            "temperature": with_unit_exact(self.temperature, "eV", "J"),
            "loss_angle": self.loss_angle,
        }
        if self.drift:
            params["drift"] = with_unit(list(self.drift), "m/s")
        return params


@dataclass(frozen=True)
class Tabulated(Distribution):
    """A speed distribution tabulated at non-negative knots [m/s] with linear interpolation."""

    knots: tuple[float, ...]
    values: tuple[float, ...]
    drift: tuple[float, ...] = ()
    kind: ClassVar[str] = "tabulated"

    def normalize(self) -> None:
        """Convert the knots to m/s, the values to floats and the drift to a tuple."""
        self._set("drift", _speeds(self.drift))
        self._set("knots", _speeds(self.knots))
        self._set("values", _floats(self.values, "values"))

    def validate(self) -> None:
        """Check the knots and values: two increasing non-negative knots, non-negative values."""
        if len(self.knots) < 2:
            raise ValueError(
                f"a tabulated distribution needs at least two knots, got {len(self.knots)}"
            )
        if len(self.knots) != len(self.values):
            raise ValueError(
                f"knots and values need the same length, got {len(self.knots)} and "
                f"{len(self.values)}"
            )
        if any(not math.isfinite(k) or k < 0.0 for k in self.knots):
            raise ValueError(f"knots must be finite and >= 0, got {self.knots}")
        if any(b <= a for a, b in zip(self.knots, self.knots[1:], strict=False)):
            raise ValueError(f"knots must strictly increase, got {self.knots}")
        if any(not math.isfinite(v) or v < 0.0 for v in self.values):
            raise ValueError(f"values must be finite and >= 0, got {self.values}")
        if not all(math.isfinite(v) for v in self.drift):
            raise ValueError(f"drift must be finite, got {self.drift}")

    def _integrals(self) -> tuple[float, float, float]:
        """Return exact ``integral v^0, v^1, v^2`` of the piecewise-linear table."""
        zero, first, second = 0.0, 0.0, 0.0
        for a, b, fa, fb in zip(
            self.knots, self.knots[1:], self.values, self.values[1:], strict=False
        ):
            width = b - a
            middle = (fa + fb) / 2.0
            mid = (a + b) / 2.0
            zero += width * (fa + 4.0 * middle + fb) / 6.0
            first += width * (a * fa + 4.0 * mid * middle + b * fb) / 6.0
            second += width * (a**2 * fa + 4.0 * mid**2 * middle + b**2 * fb) / 6.0
        return zero, first, second

    @property
    def density(self) -> float:
        """Return ``integral f(v) dv`` [dimensionless]."""
        return self._integrals()[0]

    def _positive_integrals(self) -> tuple[float, float]:
        density, _, second = self._integrals()
        if density <= 0.0:
            raise ValueError("a tabulated distribution needs a positive integral")
        return density, second / density

    def component_temperatures(
        self,
        nvel: int,
        mass: float = 1.0,
        temperature: float | None = None,
    ) -> tuple[float, ...]:
        """Return ``m <v^2> / 3`` for each velocity component."""
        _, mean_square = self._positive_integrals()
        value = mass * mean_square / 3.0
        return (value,) * nvel

    def thermal_speeds(
        self,
        nvel: int,
        mass: float = 1.0,
        temperature: float | None = None,
    ) -> tuple[float, ...]:
        """Return ``sqrt(<v^2> / 3)`` for each velocity component."""
        _, mean_square = self._positive_integrals()
        value = math.sqrt(mean_square / 3.0)
        return (value,) * nvel

    def mean_temperature(
        self, mass: float = 1.0, temperature: float | None = None
    ) -> float:
        """Return ``m <v^2> / 3`` from the table."""
        _, mean_square = self._positive_integrals()
        return mass * mean_square / 3.0

    def evaluate(
        self,
        v: Array | float | None = None,
        mass: float = 1.0,
        temperature: float | None = None,
    ) -> Any:
        """Return the linearly interpolated table at speed ``v`` [m/s], zero outside."""
        speed = _as_speed(v)
        values = np.interp(speed, self.knots, self.values, left=0.0, right=0.0)
        return float(values) if speed.shape == () else values

    def to_dict(self) -> ConfigDict:
        """Return the file form with knots in m/s."""
        params: ConfigDict = {
            "kind": self.kind,
            "knots": with_unit(list(self.knots), "m/s"),
            "values": list(self.values),
        }
        if self.drift:
            params["drift"] = with_unit(list(self.drift), "m/s")
        return params


_DISTRIBUTIONS: dict[str, type[Distribution]] = {
    distribution.kind: distribution
    for distribution in (Maxwellian, Kappa, Beam, LossCone, Tabulated)
}

_NUMBER: dict[str, Any] = {"type": "number"}
_QUANTITY: dict[str, Any] = {"anyOf": [{"type": "number"}, {"type": "string"}]}
_DRIFT: dict[str, Any] = {
    "anyOf": [
        {"type": "number"},
        {"type": "string"},
        {"type": "array", "items": _QUANTITY},
    ]
}
_POSITIVE: dict[str, Any] = {
    "anyOf": [
        {"type": "number", "exclusiveMinimum": 0},
        {"type": "string"},
    ]
}
_TEMPERATURES: dict[str, Any] = {
    "anyOf": [
        {"type": "array", "items": _QUANTITY},
        _QUANTITY,
        {"type": "null"},
    ]
}
_DISTRIBUTION_SCHEMAS: dict[str, dict[str, Any]] = {
    "maxwellian": {
        "properties": {"drift": _DRIFT, "temperatures": _TEMPERATURES},
        "required": [],
    },
    "kappa": {
        "properties": {
            "kappa": {"type": "number", "exclusiveMinimum": 1.5},
            "drift": _DRIFT,
            "temperatures": _TEMPERATURES,
        },
        "required": ["kappa"],
    },
    "beam": {
        "properties": {"spread": _POSITIVE, "drift": _DRIFT},
        "required": ["spread"],
    },
    "loss_cone": {
        "properties": {
            "temperature": _POSITIVE,
            "loss_angle": {
                "type": "number",
                "exclusiveMinimum": 0,
                "exclusiveMaximum": math.pi / 2.0,
            },
            "drift": _DRIFT,
        },
        "required": ["temperature", "loss_angle"],
    },
    "tabulated": {
        "properties": {
            "knots": _DRIFT,
            "values": {"type": "array", "items": {"type": "number", "minimum": 0}},
            "drift": _DRIFT,
        },
        "required": ["knots", "values"],
    },
}

#: the schema of the ``distribution`` field of `InitialLoading`
DISTRIBUTION_SCHEMA: ConfigDict = {
    "oneOf": [
        {
            "type": "object",
            "properties": {"kind": {"const": kind}, **schema["properties"]},
            "required": ["kind", *schema["required"]],
            "additionalProperties": False,
        }
        for kind, schema in _DISTRIBUTION_SCHEMAS.items()
    ]
}
