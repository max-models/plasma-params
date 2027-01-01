"""The reference scales of a normalized case: density and temperature, or length and time.

A case with a `Normalization` is written in units of the Debye length ``lambda_D`` and the
inverse plasma frequency ``omega_p^-1`` of a reference electron plasma. The four reference
quantities are not independent: given ``number_density`` and ``temperature`` (``k_B T`` [J])
the code derives ``length`` (= lambda_D) and ``time`` (= 1 / omega_p); given ``length`` and
``time`` it derives the other pair. The default charge and mass are the electron's.

When a `Case` is read from a mapping or a YAML file with a ``normalization`` group, plain
numbers in the physical groups are in those normalized units and are converted to SI on
reading; quantities and strings with explicit units are taken as SI, as are typed functions
(which carry their own ``unit`` and ``length_unit``). Face profiles scale their points as
lengths and their values as the face unit. Plain species ``mass`` and ``charge`` are in
electron masses and elementary charges. `Case.to_dict` writes a case with a normalization back
in the normalized units, and a case without one unchanged.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from plasma_params.base import Params
from plasma_params.constants import (
    ELECTRON_MASS,
    ELEMENTARY_CHARGE,
    VACUUM_PERMITTIVITY,
)
from plasma_params.scales import debye_length, plasma_frequency
from plasma_params.units import (
    is_quantity,
    parse_quantity,
    temperature_field,
    to_unit,
    unit_field,
    with_unit,
    with_unit_exact,
)

#: boundary values of Dirichlet and Neumann faces have these SI units
_FACE_UNITS = {"dirichlet": "V", "neumann": "V/m"}


@dataclass(frozen=True)
class Normalization(Params):
    """Reference scales of a normalized case, in SI units internally.

    Give either ``(number_density, temperature)`` or ``(length, time)``, or both pairs
    when they are consistent; the other pair is derived.

    Parameters
    ----------
    number_density : float or quantity, optional
        The reference number density [m^-3].
    temperature : float or quantity, optional
        The reference temperature ``k_B T`` [J, or eV and K].
    length : float or quantity, optional
        The reference length [m], the Debye length.
    time : float or quantity, optional
        The reference time [s], the inverse plasma frequency.
    """

    number_density: float | None = unit_field("m^-3", None)
    temperature: float | None = temperature_field(None)
    length: float | None = unit_field("m", None)
    time: float | None = unit_field("s", None)

    def normalize(self) -> None:
        """Derive the missing pair and check that both given pairs agree."""
        n, temperature = self.number_density, self.temperature
        length, time = self.length, self.time
        has_density = n is not None
        has_temperature = temperature is not None
        has_length = length is not None
        has_time = time is not None
        if has_density != has_temperature:
            raise ValueError(
                "a normalization needs both number_density and temperature, or neither"
            )
        if has_length != has_time:
            raise ValueError("a normalization needs both length and time, or neither")
        if not (has_density and has_temperature) and not (has_length and has_time):
            raise ValueError(
                "a normalization needs (number_density, temperature) or (length, time)"
            )
        for name in ("number_density", "temperature", "length", "time"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not math.isfinite(value) or value <= 0.0
            ):
                raise ValueError(f"{name} must be finite and > 0, got {value!r}")
        if has_density and has_temperature:
            assert n is not None and temperature is not None
            derived_length = debye_length(n, temperature, ELEMENTARY_CHARGE)
            derived_time = 1.0 / plasma_frequency(n, ELEMENTARY_CHARGE, ELECTRON_MASS)
            if not (
                math.isfinite(derived_length)
                and derived_length > 0.0
                and math.isfinite(derived_time)
                and derived_time > 0.0
            ):
                raise ValueError(
                    "the normalization reference overflows or underflows: "
                    f"length = {derived_length!r}, time = {derived_time!r}"
                )
            if has_length and has_time:
                assert length is not None and time is not None
                if not math.isclose(length, derived_length, rel_tol=1e-9):
                    raise ValueError(
                        f"the normalization length {length!r} contradicts the "
                        f"(number_density, temperature) pair, whose Debye length is "
                        f"{derived_length!r}"
                    )
                if not math.isclose(time, derived_time, rel_tol=1e-9):
                    raise ValueError(
                        f"the normalization time {time!r} contradicts the "
                        f"(number_density, temperature) pair, whose plasma period is "
                        f"{derived_time!r}"
                    )
            else:
                self._set("length", derived_length)
                self._set("time", derived_time)
            return
        assert length is not None and time is not None
        try:
            derived_density = (
                VACUUM_PERMITTIVITY * ELECTRON_MASS / (ELEMENTARY_CHARGE**2 * time**2)
            )
            derived_temperature = ELECTRON_MASS * (length / time) ** 2
        except (OverflowError, ZeroDivisionError) as error:
            raise ValueError("the normalization reference overflows") from error
        if not (
            math.isfinite(derived_density)
            and derived_density > 0.0
            and math.isfinite(derived_temperature)
            and derived_temperature > 0.0
        ):
            raise ValueError(
                "the normalization reference overflows or underflows: "
                f"number_density = {derived_density!r}, "
                f"temperature = {derived_temperature!r}"
            )
        self._set("number_density", derived_density)
        self._set("temperature", derived_temperature)

    @property
    def debye_length(self) -> float:
        """Return the reference length ``lambda_D`` [m], equal to ``length``."""
        assert self.length is not None
        return self.length

    @property
    def plasma_period(self) -> float:
        """Return the reference time ``1 / omega_p`` [s], equal to ``time``."""
        assert self.time is not None
        return self.time

    @property
    def reference_density(self) -> float:
        """Return the reference number density [m^-3], equal to ``number_density``."""
        assert self.number_density is not None
        return self.number_density

    @property
    def reference_temperature(self) -> float:
        """Return the reference temperature ``k_B T`` [J], equal to ``temperature``."""
        assert self.temperature is not None
        return self.temperature

    @property
    def plasma_frequency(self) -> float:
        """Return the reference plasma frequency ``omega_p = 1 / time`` [rad/s]."""
        assert self.time is not None
        return 1.0 / self.time

    @property
    def velocity(self) -> float:
        """Return the reference velocity ``length / time`` [m/s]."""
        assert self.length is not None and self.time is not None
        return self.length / self.time

    @property
    def frequency(self) -> float:
        """Return the reference frequency ``1 / time`` [Hz], the unit of waveform frequencies."""
        return self.plasma_frequency

    @property
    def electric_field(self) -> float:
        """Return the reference electric field ``(temperature / e) / length`` [V/m]."""
        assert self.length is not None and self.temperature is not None
        return self.potential / self.length

    @property
    def magnetic_field(self) -> float:
        """Return the reference magnetic field ``m_e / (e time)`` [T], where omega_c = omega_p."""
        assert self.time is not None
        return ELECTRON_MASS / (ELEMENTARY_CHARGE * self.time)

    @property
    def pressure(self) -> float:
        """Return the reference pressure ``number_density * temperature`` [Pa]."""
        return self.reference_density * self.reference_temperature

    @property
    def rate_density(self) -> float:
        """Return the reference rate density ``number_density / time`` [m^-3 s^-1]."""
        return self.reference_density / self.plasma_period

    @property
    def flux(self) -> float:
        """Return the reference flux ``number_density * velocity`` [m^-2 s^-1]."""
        return self.reference_density * self.velocity

    @property
    def potential(self) -> float:
        """Return the reference potential ``temperature / e`` [V]."""
        assert self.temperature is not None
        return self.temperature / ELEMENTARY_CHARGE

    def to_dict(self) -> dict[str, Any]:
        """Return both pairs with their units, so the file states the reference scales."""
        assert (
            self.number_density is not None
            and self.temperature is not None
            and self.length is not None
            and self.time is not None
        )
        return {
            "number_density": with_unit(self.number_density, "m^-3"),
            "temperature": with_unit_exact(self.temperature, "eV", "J"),
            "length": with_unit(self.length, "m"),
            "time": with_unit(self.time, "s"),
        }

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the reference pair: density and temperature, or length and time."""
        pattern = (
            r"^\s*\+?(?!0+(?:\.0*)?(?:[eE][+-]?\d+)?\s)"
            r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?\d+)?\s*\S"
        )

        def reference(unit: str) -> dict[str, Any]:
            return {
                "anyOf": [
                    {"type": "number", "exclusiveMinimum": 0},
                    {"type": "string", "pattern": pattern},
                ],
                "x-unit": unit,
            }

        return {
            "type": "object",
            "title": "Normalization",
            "description": "The reference scales of a normalized case.",
            "properties": {
                "number_density": reference("m^-3"),
                "temperature": reference("J"),
                "length": reference("m"),
                "time": reference("s"),
            },
            "dependentRequired": {
                "number_density": ["temperature"],
                "temperature": ["number_density"],
                "length": ["time"],
                "time": ["length"],
            },
            "anyOf": [
                {"required": ["number_density", "temperature"]},
                {"required": ["length", "time"]},
            ],
            "additionalProperties": False,
        }

    # -- conversion of the case groups ------------------------------------------------

    def to_si_group(self, name: str, data: dict[str, Any]) -> dict[str, Any]:
        """Return a normalized mapping of the group ``name`` in SI units.

        Parameters
        ----------
        name : str
            The name of the group, a key of `Case.group_classes`.
        data : dict
            The file form; plain numbers are in normalized units, quantities and strings
            with a unit in SI.

        Returns
        -------
        dict
            A copy with the plain numbers in SI units.
        """
        return _GROUP_MAPPERS.get(name, lambda value, _norm, _to_si: value)(
            data, self, True
        )

    def to_si_species(self, data: dict[str, Any]) -> dict[str, Any]:
        """Return a normalized mapping of one species in SI units.

        Parameters
        ----------
        data : dict
            The file form; plain numbers are in normalized units, quantities and strings
            with a unit in SI.

        Returns
        -------
        dict
            A copy with the plain numbers in SI units.
        """
        return _map_species(data, self, True)

    def to_si_distribution(self, data: dict[str, Any]) -> dict[str, Any]:
        """Return a normalized mapping of one velocity distribution in SI units.

        Parameters
        ----------
        data : dict
            The file form; plain numbers are in normalized units, quantities and strings
            with a unit in SI.

        Returns
        -------
        dict
            A copy with the plain numbers in SI units.
        """
        return _map_distribution(data, self, True)

    def to_si_background(self, data: dict[str, Any]) -> dict[str, Any]:
        """Return a normalized mapping of one background gas in SI units.

        Parameters
        ----------
        data : dict
            The file form; plain numbers are in normalized units, quantities and strings
            with a unit in SI.

        Returns
        -------
        dict
            A copy with the plain numbers in SI units.
        """
        return _map_background(data, self, True)

    def to_si_source(self, data: dict[str, Any]) -> dict[str, Any]:
        """Return a normalized mapping of one particle source in SI units.

        Parameters
        ----------
        data : dict
            The file form; plain numbers are in normalized units, quantities and strings
            with a unit in SI.

        Returns
        -------
        dict
            A copy with the plain numbers in SI units.
        """
        return _map_source(data, self, True)

    def to_si_object(self, data: dict[str, Any]) -> dict[str, Any]:
        """Return a normalized mapping of one object in the domain in SI units.

        Parameters
        ----------
        data : dict
            The file form; plain numbers are in normalized units, quantities and strings
            with a unit in SI.

        Returns
        -------
        dict
            A copy with the plain numbers in SI units.
        """
        return _map_object(data, self, True)

    def to_si_electrode(self, data: dict[str, Any]) -> dict[str, Any]:
        """Return a normalized mapping of one electrode in SI units.

        Parameters
        ----------
        data : dict
            The file form; plain numbers are in normalized units, quantities and strings
            with a unit in SI.

        Returns
        -------
        dict
            A copy with the plain numbers in SI units.
        """
        return _map_electrode(data, self, True)

    def from_si_case(self, params: dict[str, Any]) -> dict[str, Any]:
        """Return the SI file form ``params`` written in normalized units.

        Parameters
        ----------
        params : dict
            The file form of a case in SI units.

        Returns
        -------
        dict
            A copy with the physical groups in normalized units.
        """
        out = dict(params)
        for name, mapper in _GROUP_MAPPERS.items():
            if isinstance(out.get(name), dict):
                out[name] = mapper(out[name], self, False)
        for name, mapper in (
            ("species", _map_species),
            ("backgrounds", _map_background),
            ("sources", _map_source),
            ("objects", _map_object),
            ("electrodes", _map_electrode),
        ):
            if isinstance(out.get(name), Sequence):
                out[name] = [
                    mapper(item, self, False) if isinstance(item, dict) else item
                    for item in out[name]
                ]
        return out


def _scale_quantity(value: Any, factor: float) -> Any:
    """Multiply plain normalized numbers by ``factor``; leave explicit-unit values as SI."""
    if value is None or isinstance(value, bool):
        return value
    if is_quantity(value):
        return value
    if isinstance(value, numbers.Real):
        try:
            return float(value) * factor
        except OverflowError as error:  # an integer beyond the floats
            raise ValueError(f"a normalized number is out of range: {error}") from error
    if isinstance(value, str):
        try:
            quantity = parse_quantity(value)
        except (TypeError, ValueError):
            return value
        import astropy.units as u  # noqa: PLC0415

        if quantity.unit == u.dimensionless_unscaled:
            return float(quantity.value) * factor
        return value
    if isinstance(value, (list, tuple)):
        return [_scale_quantity(item, factor) for item in value]
    return value


def _unscale_quantity(value: Any, factor: float, unit: str) -> Any:
    """Return an SI file-form quantity divided by ``factor`` as a plain number."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (list, tuple)):
        return [_unscale_quantity(item, factor, unit) for item in value]
    if isinstance(value, str) or is_quantity(value):
        number = float(to_unit(value, unit))
    elif isinstance(value, numbers.Real):
        number = float(value)
    else:
        return value
    return number / factor


def _map_quantity(value: Any, factor: float, unit: str, to_si: bool) -> Any:
    if to_si:
        return _scale_quantity(value, factor)
    return _unscale_quantity(value, factor, unit)


def _map_waveform(
    waveform: Any, value_factor: float, time_factor: float, frequency_factor: float
) -> Any:
    if not isinstance(waveform, dict):
        return waveform
    out = dict(waveform)
    for key in ("amplitude", "level", "start", "end"):
        if key in out:
            out[key] = _scale_quantity(out[key], value_factor)
    if "frequency" in out:
        out["frequency"] = _scale_quantity(out["frequency"], frequency_factor)
    for key in ("t_start", "t_end"):
        if key in out:
            out[key] = _scale_quantity(out[key], time_factor)
    if isinstance(out.get("components"), list):
        out["components"] = [
            _map_waveform(item, value_factor, time_factor, frequency_factor)
            if isinstance(item, dict)
            else item
            for item in out["components"]
        ]
    return out


def _map_profile(profile: Any, point_factor: float, value_factor: float) -> Any:
    """Scale a face profile: its points are lengths, its values the face unit."""
    if not isinstance(profile, dict):
        return profile
    out = dict(profile)
    if "points" in out:
        out["points"] = _scale_quantity(out["points"], point_factor)
    if "values" in out:
        out["values"] = _scale_quantity(out["values"], value_factor)
    return out


def _map_face(face: Any, face_type: str, norm: Normalization, to_si: bool) -> Any:
    """Scale one field face value (bare, value, waveform, func or profile)."""
    unit = _FACE_UNITS[face_type]
    value_scale = norm.potential if face_type == "dirichlet" else norm.electric_field
    if to_si:
        value_factor, time_factor, frequency_factor = (
            value_scale,
            norm.plasma_period,
            1.0 / norm.plasma_period,
        )
        point_factor = norm.debye_length

        def scalar(value: Any) -> Any:
            return _scale_quantity(value, value_scale)

    else:
        value_factor, time_factor, frequency_factor = (
            1.0 / value_scale,
            1.0 / norm.plasma_period,
            norm.plasma_period,
        )
        point_factor = 1.0 / norm.debye_length

        def scalar(value: Any) -> Any:
            return _unscale_quantity(value, value_scale, unit)

    if not isinstance(face, dict):
        return scalar(face)
    out = dict(face)
    if "value" in out:
        out["value"] = scalar(out["value"])
    if "waveform" in out:
        out["waveform"] = _map_waveform(
            out["waveform"], value_factor, time_factor, frequency_factor
        )
    if "profile" in out and isinstance(out["profile"], dict):
        out["profile"] = _map_profile(out["profile"], point_factor, value_factor)
    return out


def _map_field_bcs(
    data: dict[str, Any], norm: Normalization, to_si: bool
) -> dict[str, Any]:
    """Scale the Dirichlet/Neumann values, waveforms and frequencies of field boundaries."""
    out: dict[str, Any] = {}
    for axis, entry in data.items():
        if not isinstance(entry, dict):
            out[axis] = entry
            continue
        item = dict(entry)
        axis_type = item.get("type")
        if axis_type is None:
            for side in ("min", "max"):
                face = item.get(side)
                if isinstance(face, dict) and "type" in face:
                    axis_type = face["type"]
                    break
        if axis_type == "periodic" or axis_type is None:
            out[axis] = item
            continue
        if axis_type == "axis":
            for side in ("min", "max"):
                face = item.get(side)
                if isinstance(face, dict):
                    face_type = face.get("type")
                    if face_type in _FACE_UNITS:
                        item[side] = _map_face(face, face_type, norm, to_si)
            out[axis] = item
            continue
        if axis_type in _FACE_UNITS:
            for side in ("min", "max"):
                face = item.get(side)
                if face is None:
                    continue
                if isinstance(face, dict):
                    if face.get("type") == "axis":
                        continue
                    face_type = face.get("type", axis_type)
                else:
                    face_type = axis_type
                if face_type in _FACE_UNITS:
                    item[side] = _map_face(face, face_type, norm, to_si)
        out[axis] = item
    return out


def _map_domain(
    data: dict[str, Any], norm: Normalization, to_si: bool
) -> dict[str, Any]:
    out = dict(data)
    for key in ("lower_bound", "upper_bound"):
        if key in out:
            out[key] = _map_quantity(out[key], norm.debye_length, "m", to_si)
    return out


def _map_timing(
    data: dict[str, Any], norm: Normalization, to_si: bool
) -> dict[str, Any]:
    out = dict(data)
    for key in ("dt", "t_start", "t_end"):
        if key in out:
            out[key] = _map_quantity(out[key], norm.plasma_period, "s", to_si)
    return out


def _map_distribution(
    data: dict[str, Any], norm: Normalization, to_si: bool
) -> dict[str, Any]:
    out = dict(data)
    if "drift" in out:
        out["drift"] = _map_quantity(out["drift"], norm.velocity, "m/s", to_si)
    if "temperatures" in out:
        out["temperatures"] = _map_quantity(
            out["temperatures"], norm.reference_temperature, "J", to_si
        )
    if "spread" in out:
        out["spread"] = _map_quantity(out["spread"], norm.velocity, "m/s", to_si)
    if "temperature" in out:
        out["temperature"] = _map_quantity(
            out["temperature"], norm.reference_temperature, "J", to_si
        )
    if "knots" in out:
        out["knots"] = _map_quantity(out["knots"], norm.velocity, "m/s", to_si)
    if "values" in out and out.get("kind") == "tabulated":
        # the speed PDF is a density in velocity: its values scale inversely with velocity
        factor = 1.0 / norm.velocity if to_si else norm.velocity
        out["values"] = _scale_quantity(out["values"], factor)
    return out


def _map_loading(
    data: dict[str, Any], norm: Normalization, to_si: bool
) -> dict[str, Any]:
    out = dict(data)
    if "drift" in out:
        out["drift"] = _map_quantity(out["drift"], norm.velocity, "m/s", to_si)
    if "temperatures" in out:
        out["temperatures"] = _map_quantity(
            out["temperatures"], norm.reference_temperature, "J", to_si
        )
    if isinstance(out.get("distribution"), dict):
        out["distribution"] = _map_distribution(out["distribution"], norm, to_si)
    if isinstance(out.get("region"), dict):
        out["region"] = _map_domain(out["region"], norm, to_si)
    return out


def _map_species(
    data: dict[str, Any], norm: Normalization, to_si: bool
) -> dict[str, Any]:
    out = dict(data)
    if "number_density" in out:
        out["number_density"] = _map_quantity(
            out["number_density"], norm.reference_density, "m^-3", to_si
        )
    if "temperature" in out:
        out["temperature"] = _map_quantity(
            out["temperature"], norm.reference_temperature, "J", to_si
        )
    if "mass" in out:
        out["mass"] = _map_quantity(out["mass"], ELECTRON_MASS, "kg", to_si)
    if "charge" in out:
        out["charge"] = _map_quantity(out["charge"], ELEMENTARY_CHARGE, "C", to_si)
    if isinstance(out.get("loading"), dict):
        out["loading"] = _map_loading(out["loading"], norm, to_si)
    return out


def _map_background(
    data: dict[str, Any], norm: Normalization, to_si: bool
) -> dict[str, Any]:
    """Scale a background gas; its dimensionless profile (an expression in m) stays."""
    out = dict(data)
    for key, factor, unit in (
        ("mass", ELECTRON_MASS, "kg"),
        ("temperature", norm.reference_temperature, "J"),
        ("pressure", norm.pressure, "Pa"),
        ("number_density", norm.reference_density, "m^-3"),
        ("drift", norm.velocity, "m/s"),
    ):
        if key in out:
            out[key] = _map_quantity(out[key], factor, unit, to_si)
    return out


def _map_source(
    data: dict[str, Any], norm: Normalization, to_si: bool
) -> dict[str, Any]:
    """Scale a particle source, with its region and its loading."""
    out = dict(data)
    for key, factor, unit in (
        ("rate_density", norm.rate_density, "m^-3 s^-1"),
        ("flux", norm.flux, "m^-2 s^-1"),
        ("temperature", norm.reference_temperature, "J"),
    ):
        if key in out:
            out[key] = _map_quantity(out[key], factor, unit, to_si)
    if isinstance(out.get("region"), dict):
        out["region"] = _map_domain(out["region"], norm, to_si)
    if isinstance(out.get("loading"), dict):
        out["loading"] = _map_loading(out["loading"], norm, to_si)
    return out


def _map_object(
    data: dict[str, Any], norm: Normalization, to_si: bool
) -> dict[str, Any]:
    """Scale the lengths of the shape of an object, and its potential as that of a face."""
    out = dict(data)
    if isinstance(out.get("shape"), dict):
        out["shape"] = {
            key: value
            if key in ("type", "axis", "half_angle", "inverted")
            else _map_quantity(value, norm.debye_length, "m", to_si)
            for key, value in out["shape"].items()
        }
    if out.get("field_bc") is not None:
        out["field_bc"] = _map_face(out["field_bc"], "dirichlet", norm, to_si)
    return out


def _map_electrode(
    data: dict[str, Any], norm: Normalization, to_si: bool
) -> dict[str, Any]:
    """Scale the voltage of an electrode as that of a face; `Case` refuses a circuit."""
    out = dict(data)
    if out.get("voltage") is not None:
        out["voltage"] = _map_face(out["voltage"], "dirichlet", norm, to_si)
    return out


def _map_external_field(
    data: dict[str, Any], norm: Normalization, to_si: bool
) -> dict[str, Any]:
    """Scale the plain components of the external fields; expressions and paths stay."""
    out = dict(data)
    for name, factor, unit in (
        ("magnetic", norm.magnetic_field, "T"),
        ("electric", norm.electric_field, "V/m"),
    ):
        if isinstance(out.get(name), dict):
            out[name] = {
                key: _map_quantity(value, factor, unit, to_si)
                if key in ("x", "y", "z")
                else value
                for key, value in out[name].items()
            }
    return out


_GROUP_MAPPERS = {
    "domain": _map_domain,
    "timing": _map_timing,
    "field_bcs": _map_field_bcs,
    "external_field": _map_external_field,
}
