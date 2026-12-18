"""The value of a boundary condition: a number, an expression of x, y, z and t, or a table.

A condition stores its value in one of three forms:

* a ``float``, in the unit of the condition (V for `Dirichlet`, V/m for `Neumann`); a Quantity
  or a string such as ``"5 kV"`` is converted to it;
* a `SymbolicSpaceFunction`, an expression such as ``"450 * sin(2 * pi * 13.56e6 * t)"``;
* a `FaceProfile`, values tabulated along one coordinate of the face, which a run may update.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import astropy.units as u
import numpy as np

from plasma_params._types import Array, ConfigDict, ConfigValue
from plasma_params.units import parse_quantity, to_unit, with_unit

AXES = ("x", "y", "z")
SIDES = ("min", "max")


class SymbolicSpaceFunction:
    """Evaluate an expression of space, and optionally time, in SI units.

    The expression may use ``x``, ``y``, ``z`` (in ``length_unit``) and ``t`` [s]; its value is in
    ``unit``. A ``t`` makes the value time dependent, for example an RF-driven electrode
    ``"450 * sin(2 * pi * 13.56e6 * t)"``. Two functions are equal when their expression, unit and
    length unit are.
    """

    def __init__(
        self, expression: str, unit: str | None = None, length_unit: str = "m"
    ) -> None:
        """Parse the expression (sympy is imported here only, it takes 0.2 s)."""
        import sympy as sp

        self.expression = str(expression)
        self.unit = unit
        self.length_unit = length_unit
        self._factor = 1.0 if unit is None else u.Quantity(1.0, unit).si.value
        self._length_factor = 1.0 / u.Quantity(1.0, length_unit).si.value
        expr = sp.sympify(self.expression)
        symbols = sp.symbols("x y z t")
        self._uses = {str(s) for s in expr.free_symbols} & {"x", "y", "z", "t"}
        unknown = {str(s) for s in expr.free_symbols} - {"x", "y", "z", "t"}
        if unknown:
            raise ValueError(
                f"the expression {self.expression!r} uses {sorted(unknown)}; it may use "
                "x, y, z and t only"
            )
        self._f = sp.lambdify(symbols, expr, modules=["numpy"])

    @property
    def is_time_dependent(self) -> bool:
        """Return whether the expression uses ``t``."""
        return "t" in self._uses

    def evaluate(
        self,
        x: Array | None = None,
        y: Array | None = None,
        z: Array | None = None,
        t: Array | float | None = None,
    ) -> Any:
        """Return the value [SI] at the points ``x``, ``y``, ``z`` [m] and the time ``t`` [s].

        A coordinate the expression uses must be given; ``t`` defaults to 0.
        """
        given = {"x": x, "y": y, "z": z}
        missing = sorted(
            name for name, v in given.items() if v is None and name in self._uses
        )
        if missing:
            raise ValueError(
                f"the expression {self.expression!r} needs the coordinate(s) {missing}"
            )
        coords = [
            0.0 if v is None else np.asarray(v) * self._length_factor
            for v in given.values()
        ]
        return self._f(*coords, 0.0 if t is None else t) * self._factor

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form, ``{"func": {expression, unit[, length_unit]}}``."""
        func: ConfigDict = {"expression": self.expression, "unit": self.unit}
        if self.length_unit != "m":
            func["length_unit"] = self.length_unit
        return {"func": func}

    @classmethod
    def from_dict(
        cls, params: ConfigDict, unit: str | None = None
    ) -> SymbolicSpaceFunction:
        """Read ``{expression, unit, length_unit}``; ``unit`` is the default unit."""
        unknown = set(params) - {"expression", "unit", "length_unit"}
        if unknown or "expression" not in params:
            raise ValueError(
                f"a func has an expression and optionally unit and length_unit, got "
                f"{sorted(params)}"
            )
        return cls(
            params["expression"],
            unit=params.get("unit", unit),
            length_unit=params.get("length_unit", "m"),
        )

    def __eq__(self, other: object) -> bool:
        """Compare the expression, unit and length unit."""
        if not isinstance(other, SymbolicSpaceFunction):
            return NotImplemented
        return (self.expression, self.unit, self.length_unit) == (
            other.expression,
            other.unit,
            other.length_unit,
        )

    def __hash__(self) -> int:
        """Hash like the tuple that defines equality."""
        return hash((self.expression, self.unit, self.length_unit))

    def __repr__(self) -> str:
        """Return the constructor call."""
        return (
            f"SymbolicSpaceFunction({self.expression!r}, unit={self.unit!r}, "
            f"length_unit={self.length_unit!r})"
        )


@dataclass(eq=False)
class FaceProfile:
    """A face value tabulated along one coordinate, linear between the points.

    ``coordinate`` is the axis the value varies along on the face (``"x"``, ``"y"`` or ``"z"``),
    ``points`` [m] the increasing positions on it and ``values`` the values there in ``unit``;
    beyond the ends the value of the nearer end. The table can change during a run (`update`),
    e.g. the potential a beam-optics code returns for the face, so it counts as time dependent
    and the field solvers read it again before every solve. It is mutable on purpose; a frozen
    condition may still hold one.
    """

    coordinate: str
    points: Array
    values: Array
    unit: str | None = "V"

    def __post_init__(self) -> None:
        """Check and store the table."""
        if self.coordinate not in AXES:
            raise ValueError(
                f"a profile varies along x, y or z, got {self.coordinate!r}"
            )
        self.points = np.asarray(self.points, dtype=float).ravel()
        if self.points.size < 2 or np.any(np.diff(self.points) <= 0.0):
            raise ValueError("a profile needs two or more increasing points")
        values = self.values
        self.values = np.zeros_like(self.points)
        self.update(values)

    @property
    def _factor(self) -> float:
        return 1.0 if not self.unit else u.Quantity(1.0, self.unit).si.value

    def update(self, values: Array) -> None:
        """Replace the values (in `unit`, one per point)."""
        values = np.asarray(values, dtype=float).ravel()
        if values.shape != self.points.shape:
            raise ValueError(
                f"a profile of {self.points.size} points needs as many values, "
                f"got {values.size}"
            )
        self.values = values

    def evaluate(
        self,
        x: Array | None = None,
        y: Array | None = None,
        z: Array | None = None,
        t: Array | float | None = None,
    ) -> Array:
        """Return the value [SI] at the points, interpolated along `coordinate`."""
        position = {"x": x, "y": y, "z": z}[self.coordinate]
        if position is None:
            raise ValueError(f"the profile needs the {self.coordinate} coordinate")
        position = np.asarray(position, dtype=float)
        return np.interp(position, self.points, self.values) * self._factor

    @property
    def is_time_dependent(self) -> bool:
        """Return ``True``: `update` may change the values at any step."""
        return True

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form, ``{"profile": {...}}``."""
        return {
            "profile": {
                "coordinate": self.coordinate,
                "points": self.points.tolist(),
                "values": self.values.tolist(),
                "unit": self.unit,
            }
        }

    @classmethod
    def from_dict(cls, params: ConfigDict, unit: str | None = "V") -> FaceProfile:
        """Create the profile from ``{coordinate, points [m], values, unit}``."""
        names = {entry.name for entry in dataclasses.fields(cls)}
        unknown = set(params) - names
        if unknown:
            raise ValueError(f"unknown profile setting(s) {sorted(unknown)}")
        return cls(**{"unit": unit, **params})

    def __eq__(self, other: object) -> bool:
        """Compare the coordinate, the unit and the table."""
        if not isinstance(other, FaceProfile):
            return NotImplemented
        return (
            self.coordinate == other.coordinate
            and self.unit == other.unit
            and np.array_equal(self.points, other.points)
            and np.array_equal(self.values, other.values)
        )

    __hash__ = None  # type: ignore[assignment]  # mutable


BoundaryValue = float | SymbolicSpaceFunction | FaceProfile

#: the schema of ``{"func": {...}}``, an expression of x, y, z and t
FUNC_SCHEMA: ConfigDict = {
    "type": "object",
    "properties": {
        "expression": {"type": "string"},
        "unit": {"type": ["string", "null"]},
        "length_unit": {"type": "string"},
    },
    "required": ["expression"],
    "additionalProperties": False,
}
#: the schema of ``{"profile": {...}}``, a tabulated value
PROFILE_SCHEMA: ConfigDict = {
    "type": "object",
    "properties": {
        "coordinate": {"type": "string"},
        "points": {"type": "array", "items": {"type": "number"}},
        "values": {"type": "array", "items": {"type": "number"}},
        "unit": {"type": ["string", "null"]},
    },
    "additionalProperties": False,
}


def value_schema(unit: str, *, side_types: tuple[str, ...] = ()) -> ConfigDict:
    """Return the schema of one face's value in its file form.

    ``{value: ...}``, ``{func: ...}`` or ``{profile: ...}``; with ``side_types`` also a bare
    value and a ``type`` key, as the faces of `FieldBCs` are written.
    """
    from plasma_params.schema import quantity

    properties: ConfigDict = {}
    if side_types:
        properties["type"] = {"enum": list(side_types)}
    one_of = [
        {
            "type": "object",
            "properties": {**properties, key: schema},
            "required": [key],
            "additionalProperties": False,
        }
        for key, schema in (
            ("value", quantity(unit)),
            ("func", FUNC_SCHEMA),
            ("profile", PROFILE_SCHEMA),
        )
    ]
    if side_types:
        one_of.insert(0, quantity(unit))
    return {"oneOf": one_of}


def _is_number(value: ConfigValue) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def boundary_value(
    value: ConfigValue, unit: str, length_unit: str = "m", name: str = "value"
) -> BoundaryValue:
    """Return ``value`` in its stored form (see the module docstring).

    A plain number is in ``unit``; a Quantity or a string with a unit (``"5 kV"``) is converted
    to it; any other string is an expression in ``unit`` with ``x``, ``y``, ``z`` in
    ``length_unit``; a mapping is the file form (``{"value": ...}``, ``{"func": ...}``,
    ``{"profile": ...}``).
    """
    if isinstance(value, (SymbolicSpaceFunction, FaceProfile)):
        return value
    if isinstance(value, dict):
        return _value_from_dict(value, unit, name)
    if isinstance(value, str):
        try:
            quantity = parse_quantity(value)
        except (TypeError, ValueError):
            return SymbolicSpaceFunction(value, unit=unit, length_unit=length_unit)
        if quantity.unit == u.dimensionless_unscaled:
            return float(quantity.value)
        return float(to_unit(quantity, unit, name))
    if isinstance(value, u.Quantity):
        return float(to_unit(value, unit, name))
    if isinstance(value, bool) or not _is_number(value):
        raise TypeError(
            f"{name}: a boundary value is a number, a quantity, an expression or a "
            f"FaceProfile, got {value!r}"
        )
    return float(value)


def _value_from_dict(params: ConfigDict, unit: str, name: str) -> BoundaryValue:
    if len(params) != 1 or next(iter(params)) not in {"value", "func", "profile"}:
        raise ValueError(
            f"{name}: give one of value, func or profile, got {sorted(params)}"
        )
    ((key, item),) = params.items()
    if key == "profile":
        return FaceProfile.from_dict(item, unit)
    if key == "func":
        return SymbolicSpaceFunction.from_dict(item, unit)
    return boundary_value(item, unit, name=name)


def value_to_dict(value: BoundaryValue, unit: str) -> ConfigValue:
    """Return the file form of a stored value: ``"5000 V"`` or a ``func``/``profile`` mapping."""
    if isinstance(value, (SymbolicSpaceFunction, FaceProfile)):
        return value.to_dict()
    return with_unit(value, unit)


def evaluate_value(
    value: BoundaryValue,
    x: Array | None = None,
    y: Array | None = None,
    z: Array | None = None,
    t: Array | float | None = None,
) -> Any:
    """Return a stored value [SI] at the points and the time ``t``; a number is constant."""
    if isinstance(value, (SymbolicSpaceFunction, FaceProfile)):
        return value.evaluate(x=x, y=y, z=z, t=t)
    return value
