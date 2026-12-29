"""Electrodes of a run and the external circuit between the generator and each of them.

::

    Electrode("cathode", face="x/min", voltage="-300 V")
    Electrode(
        "rf",
        face="x/min",
        voltage=RF(450.0, 13.56e6),
        circuit=Circuit(capacitance="1 nF", resistance="50 ohm", area="100 cm^2"),
    )
    Electrode("probe", object="probe_tip", voltage="20 V")

The voltage is that of the generator. Without a circuit the electrode is at this voltage. With
one, the potential of the electrode is ``V(t) + V_bias(t) - R I(t)``, where ``I`` is the current
that flows from the generator into the electrode, and the bias follows the charge of the blocking
capacitor, ``dV_bias/dt = -I / C``. The code that runs the case computes ``I`` and solves this: the
self-bias is a result, and only its start value is given here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from plasma_params.base import Params
from plasma_params.boundary.field import Dirichlet
from plasma_params.boundary.values import (
    AXES,
    SIDES,
    boundary_value,
    value_to_dict,
)
from plasma_params.boundary.waveforms import DC, WAVEFORM_SCHEMA, Waveform
from plasma_params.units import convert_units, unit_field, with_unit

#: the relative difference allowed between two voltages that must be the same
VOLTAGE_TOLERANCE = 1e-9

#: the relative difference allowed between a given area and that of the face
AREA_TOLERANCE = 1e-6

#: the names of the faces of a box
FACES = tuple(f"{axis}/{side}" for axis in AXES for side in SIDES)


def _same(first: Any, second: Any) -> bool:
    """Return whether two parameters of waveforms (numbers, lists, mappings) are the same."""
    if isinstance(first, Mapping) and isinstance(second, Mapping):
        return first.keys() == second.keys() and all(
            _same(first[key], second[key]) for key in first
        )
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return len(first) == len(second) and all(map(_same, first, second))
    if isinstance(first, (int, float)) and isinstance(second, (int, float)):
        return math.isclose(first, second, rel_tol=VOLTAGE_TOLERANCE)
    return first == second


def same_voltage(first: Any, second: Any) -> bool:
    """Return whether two boundary values are the same voltage, up to rounding.

    A `DC` waveform is the same as its level. Two waveforms are the same if they are of one kind
    with the same parameters.

    Parameters
    ----------
    first : float or Waveform
        A boundary value.
    second : float or Waveform
        The value to compare it with.

    Returns
    -------
    bool
        Whether the numbers agree to `VOLTAGE_TOLERANCE`.
    """
    first, second = (v.level if isinstance(v, DC) else v for v in (first, second))
    if isinstance(first, Waveform) and isinstance(second, Waveform):
        return _same(first.to_dict(), second.to_dict())
    return _same(first, second)


@dataclass(frozen=True)
class Circuit(Params):
    """The elements in series between the generator and an electrode.

    Parameters
    ----------
    capacitance : float or quantity, optional
        The blocking capacitor [F]; ``None`` for no capacitor.
    resistance : float or quantity, optional
        The series resistance [ohm]; default 0.
    area : float or quantity, optional
        The area of the electrode [m^2], which turns the current density of a run in one
        or two dimensions into the current of the circuit; not needed where the domain
        gives it.
    initial_bias : float or quantity, optional
        The start value of the bias [V], which is added to the voltage of the generator
        (0 if not given); it needs a capacitor.
    """

    group: ClassVar[str | None] = "circuit"

    capacitance: float | None = unit_field("F", None)
    resistance: float = unit_field("ohm", 0.0)
    area: float | None = unit_field("m^2", None)
    initial_bias: float | None = unit_field("V", None)

    def __post_init__(self) -> None:
        """Convert the unit fields, with the circuit named in an error, then validate."""
        for name in ("capacitance", "resistance", "area", "initial_bias"):
            if isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(
                    f"circuit: {name} is a number, got {getattr(self, name)!r}"
                )
        try:
            convert_units(self)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError(f"circuit: {error}") from error
        super().__post_init__()

    def validate(self) -> None:
        """Check the numbers, and that a start value of the bias has a capacitor."""
        for name, bound in (("capacitance", ">"), ("resistance", ">="), ("area", ">")):
            value = getattr(self, name)
            if value is None and name != "resistance":
                continue
            if (
                not isinstance(value, float)
                or not math.isfinite(value)
                or value < 0.0
                or (bound == ">" and value == 0.0)
            ):
                raise ValueError(
                    f"circuit: {name} must be one finite number {bound} 0, got {value!r}"
                )
        bias = self.initial_bias
        if bias is None:
            return
        if not isinstance(bias, float) or not math.isfinite(bias):
            raise ValueError(
                f"circuit: initial_bias must be one finite number, got {bias!r}"
            )
        if self.capacitance is None:
            raise ValueError(
                "circuit: initial_bias is the start voltage of the blocking capacitor; "
                "give a capacitance"
            )

    @property
    def needs_area(self) -> bool:
        """Return whether the current matters: there is a capacitor or a resistance."""
        return self.capacitance is not None or self.resistance > 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration-file form, without what is not given."""
        return {
            name: with_unit(getattr(self, name), unit)
            for name, unit in (
                ("capacitance", "F"),
                ("resistance", "ohm"),
                ("area", "m^2"),
                ("initial_bias", "V"),
            )
            if getattr(self, name) is not None
        }

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form."""
        from plasma_params.schema import dataclass_schema, quantity

        names = {"capacitance": "F", "resistance": "ohm", "area": "m^2"}
        schema = dataclass_schema(
            cls,
            {
                **{name: quantity(unit) for name, unit in names.items()},
                "initial_bias": quantity("V"),
            },
        )
        for name in schema["properties"]:
            schema["properties"][name].pop("default", None)  # None is "not given"
        schema["title"] = cls.__name__
        schema["dependentRequired"] = {"initial_bias": ["capacitance"]}
        return schema


@dataclass(frozen=True)
class Electrode(Params):
    """An electrode: a face of the domain or an object in it, at the voltage of a generator.

    Give either ``face`` or ``object``. The face, or the object, leaves its own
    potential out (``Dirichlet()``, no ``field_bc``) or repeats the voltage.

    Parameters
    ----------
    name : str
        The name of the electrode, not empty.
    face : str, optional
        The face of the domain, axis and side, such as ``"x/min"``.
    object : str, optional
        The name of a `CaseObject` of the case.
    voltage : float, quantity or Waveform
        The voltage of the generator [V], the same everywhere on the electrode;
        required.
    circuit : Circuit or dict, optional
        The circuit between the generator and the electrode; without one the electrode
        is at the voltage of the generator.
    """

    group: ClassVar[str | None] = "electrode"

    name: str = ""
    face: str | None = None
    object: str | None = None
    voltage: float | Waveform | None = None
    circuit: Circuit | None = None

    @property
    def _who(self) -> str:
        """Return how messages name the electrode."""
        return f"electrode {self.name!r}"

    def _read_voltage(self, given: Any) -> float | Waveform:
        """Return ``given`` as a finite number of volts or a waveform."""
        who = f"{self._who}: voltage"
        if given is None:
            raise ValueError(f"{self._who}: an electrode needs a voltage")
        if isinstance(given, np.bool_):
            given = bool(given)
        kinds = "a number, a quantity or a waveform"
        if callable(given) or (
            isinstance(given, Mapping) and set(given) - {"value", "waveform"}
        ):
            raise ValueError(f"{who} is {kinds}, got {given!r}")
        try:
            value = boundary_value(given, "V", name=who)
        except (OverflowError, TypeError, ValueError) as error:
            text = str(error)
            raise ValueError(
                text if text.startswith(who) else f"{who}: {text}"
            ) from error
        if not isinstance(value, (float, Waveform)):
            raise ValueError(
                f"{who} is {kinds}, the same everywhere on the electrode, got {given!r}"
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{who} must be finite, got {given!r}")
        return value

    def normalize(self) -> None:
        """Read the voltage and the circuit."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(
                f"electrode: name is a non-empty string, got {self.name!r}"
            )
        self._set("voltage", self._read_voltage(self.voltage))
        try:
            self._set("circuit", Circuit.from_value(self.circuit))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{self._who}: {error}") from error

    def validate(self) -> None:
        """Check that the electrode is one face or one object."""
        if (self.face is None) == (self.object is None):
            raise ValueError(
                f"{self._who}: give either face or object, got face={self.face!r} and "
                f"object={self.object!r}"
            )
        if self.face is not None and self.face not in FACES:
            raise ValueError(
                f"{self._who}: face is one of {list(FACES)}, got {self.face!r}"
            )
        if self.object is not None and (
            not isinstance(self.object, str) or not self.object.strip()
        ):
            raise ValueError(
                f"{self._who}: object is the name of an object, got {self.object!r}"
            )

    @property
    def place(self) -> str:
        """Return what the electrode is, as messages name it (``face x/min``)."""
        if self.face is not None:
            return f"face {self.face}"
        return f"object {self.object!r}"

    @property
    def generator(self) -> Dirichlet:
        """Return the voltage of the generator as the condition of a face."""
        return Dirichlet(self.voltage)

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration-file form, without what is not given."""
        assert self.voltage is not None
        params: dict[str, Any] = {"name": self.name}
        for key in ("face", "object"):
            if getattr(self, key) is not None:
                params[key] = getattr(self, key)
        params["voltage"] = value_to_dict(self.voltage, "V")
        if self.circuit is not None:
            params["circuit"] = self.circuit.to_dict()
        return params

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form: a name, a face or an object, and a voltage."""
        from plasma_params.schema import QUANTITY, dataclass_schema, quantity

        text = {"type": "string", "pattern": r"\S"}
        forms = [
            {
                "type": "object",
                "properties": {key: form},
                "required": [key],
                "additionalProperties": False,
            }
            for key, form in (("value", quantity("V")), ("waveform", WAVEFORM_SCHEMA))
        ]
        schema = dataclass_schema(
            cls,
            {
                "name": text,
                "face": {"enum": list(FACES)},
                "object": text,
                "voltage": {"anyOf": [*QUANTITY["anyOf"], *forms], "x-unit": "V"},
                "circuit": Circuit.json_schema(),
            },
        )
        for name in schema["properties"]:
            schema["properties"][name].pop("default", None)  # None is "not given"
        schema["title"] = cls.__name__
        schema["required"] = ["name", "voltage"]
        schema["oneOf"] = [{"required": ["face"]}, {"required": ["object"]}]
        return schema
