"""Boundary condition params helpers for simulation parameter parsing and generation."""

from __future__ import annotations

from enum import Enum
from typing import Any, ClassVar, Literal

import astropy.units as u
import numpy as np

from plasma_params._types import Array, ConfigDict, ConfigValue
from plasma_params.units import parse_quantity, to_unit, with_unit

BCTypeField = Literal["dirichlet", "neumann", "periodic"]
AXES = ("x", "y", "z")
SIDES = ("min", "max")


def _is_number(value: ConfigValue) -> bool:
    """Return whether ``value`` is a plain number (not an expression)."""
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


class SymbolicSpaceFunction:
    """Evaluate a symbolic expression of space, and optionally time, in SI units.

    The expression may use ``x``, ``y``, ``z`` (in ``length_unit``) and ``t``.  A ``t`` dependence
    makes the value time dependent, for example an RF-driven electrode
    ``"450 * sin(2 * pi * 13.56e6 * t)"``; ``t`` is always in seconds.

    ``expression`` may also be an astropy Quantity, e.g. ``5 * u.kV``: a
    constant, converted to ``unit`` (or kept in its own unit without one).
    """

    def __init__(
        self,
        expression: ConfigValue,
        unit: str | None = None,
        length_unit: str = "m",
    ) -> None:
        """Initialize the symbolic space function instance.

        ``length_unit`` is the unit of ``x``, ``y`` and ``z`` in the expression.
        """
        if isinstance(expression, u.Quantity):
            if unit is None:
                unit = str(expression.unit)
            expression = to_unit(expression, unit, "value")
        self._expression = expression
        self._unit = unit
        self._length_unit = length_unit
        if unit is None:
            self._expr_factor = 1.0
        else:
            self._expr_factor = u.Quantity(1.0, unit).si.value

        self._length_factor = 1.0 / u.Quantity(1.0, length_unit).si.value
        # sympy only for a condition given as an expression: it takes 0.2 s to import
        import sympy as sp

        expr = sp.sympify(self._expression)
        x, y, z, t = sp.symbols("x y z t")
        self._is_time_dependent = t in expr.free_symbols
        self._f = sp.lambdify((x, y, z, t), expr, modules=["numpy"])

    def evaluate(
        self,
        x: Array | None = None,
        y: Array | None = None,
        z: Array | None = None,
        t: Array | None = None,
    ) -> ConfigValue:
        """Evaluate the configured expression or boundary condition."""
        return (
            self._f(
                x * self._length_factor if x is not None else None,
                y * self._length_factor if y is not None else None,
                z * self._length_factor if z is not None else None,
                t if t is not None else 0.0,
            )
            * self._expr_factor
        )

    @property
    def is_time_dependent(self) -> bool:
        """Return whether the expression depends on time."""
        return self._is_time_dependent

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form (``value`` or ``func``)."""
        if _is_number(self._expression):
            return {"value": with_unit(float(self._expression), self._unit or "")}
        func: ConfigDict = {"expression": str(self._expression), "unit": self._unit}
        if self._length_unit != "m":
            func["length_unit"] = self._length_unit
        return {"func": func}


class FaceProfile:
    """A face value tabulated along one coordinate, linear between the points.

    ``coordinate`` is the axis the value varies along on the face (``"x"``, ``"y"`` or
    ``"z"``), ``points`` [m] the increasing positions on it and ``values`` the values
    there in ``unit``; beyond the ends the value of the nearer end. The table can
    change during a run (`update`), e.g. the potential a beam-optics code returns for
    the face (a beam-optics code); it counts as time
    dependent, so the field solvers read it again before every solve.
    """

    def __init__(
        self,
        coordinate: str,
        points: Array,
        values: Array,
        unit: str | None = "V",
    ) -> None:
        """Check and store the table."""
        if coordinate not in AXES:
            raise ValueError(f"a profile varies along x, y or z, got {coordinate!r}")
        points = np.asarray(points, dtype=float).ravel()
        if points.size < 2 or np.any(np.diff(points) <= 0.0):
            raise ValueError("a profile needs two or more increasing points")
        self.coordinate = coordinate
        self.points = points
        self.unit = unit
        self._factor = 1.0 if not unit else u.Quantity(1.0, unit).si.value
        self.values = np.zeros_like(points)
        self.update(values)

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
        t: Array | None = None,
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
    def from_dict(cls, params: ConfigDict, unit: str = "V") -> FaceProfile:
        """Create the profile from ``{coordinate, points [m], values, unit}``."""
        return cls(
            params["coordinate"],
            params["points"],
            params["values"],
            params.get("unit", unit),
        )


FieldValue = float | str | u.Quantity | FaceProfile


def _quantity_or_expression(value: str) -> str | u.Quantity:
    """Return a number with a unit such as ``"5 kV"`` as a Quantity, else ``value``."""
    try:
        quantity = parse_quantity(value)
    except (TypeError, ValueError):
        return value
    return value if quantity.unit == u.dimensionless_unscaled else quantity


class FieldBoundaryCondition:
    """A condition on the potential at one face: `Dirichlet`, `Neumann` or `Periodic`."""

    bc_type: ClassVar[BCTypeField]
    #: the unit of a plain number given as the value
    default_unit: ClassVar[str | None] = None

    def __init__(
        self,
        value: FieldValue = 0.0,
        unit: str | None = None,
        length_unit: str = "m",
    ) -> None:
        """Store ``value``: a number in ``unit``, a Quantity, an expression or a table.

        An expression of ``x``, ``y``, ``z`` (in ``length_unit``) and ``t`` [s] is in
        ``unit``, e.g. ``Dirichlet("450 * sin(2 * pi * 13.56e6 * t)")``; a Quantity
        such as ``5 * u.kV`` keeps its own unit; a `FaceProfile` tabulates the value
        along the face.
        """
        if isinstance(value, FaceProfile):
            self._value: SymbolicSpaceFunction | FaceProfile | None = value
            return
        if isinstance(value, str):
            value = _quantity_or_expression(value)
        if unit is None:
            unit = self.default_unit
        self._value = SymbolicSpaceFunction(value, unit=unit, length_unit=length_unit)

    def evaluate(
        self,
        x: Array | None = None,
        y: Array | None = None,
        z: Array | None = None,
        t: Array | None = None,
    ) -> Any:
        """Return the value [SI] at the points and time ``t``."""
        return self.value.evaluate(x=x, y=y, z=z, t=t)

    @property
    def is_time_dependent(self) -> bool:
        """Return whether this boundary value depends on time."""
        return self._value is not None and self._value.is_time_dependent

    @property
    def value(self) -> SymbolicSpaceFunction | FaceProfile:
        """Return the boundary value (a periodic face has none)."""
        if self._value is None:
            raise ValueError("a periodic boundary condition has no value")
        return self._value

    def __repr__(self) -> str:
        """Return the type and the value."""
        if self._value is None:
            return f"{type(self).__name__}()"
        return f"{type(self).__name__}({self._value.to_dict()})"


class Dirichlet(FieldBoundaryCondition):
    """A fixed potential: a number in V, a Quantity, an expression or a `FaceProfile`."""

    bc_type = "dirichlet"
    default_unit = "V"


class Neumann(FieldBoundaryCondition):
    """A fixed normal derivative of the potential, a number in V/m by default."""

    bc_type = "neumann"
    default_unit = "V/m"


class Periodic(FieldBoundaryCondition):
    """A periodic axis: the face wraps to the opposite one."""

    bc_type = "periodic"

    def __init__(self) -> None:
        """A periodic face carries no value."""
        self._value = None


_FIELD_TYPES: dict[str, type[FieldBoundaryCondition]] = {
    "dirichlet": Dirichlet,
    "neumann": Neumann,
    "periodic": Periodic,
}


class ParticleBC(str, Enum):
    """What happens to a marker that reaches a face of the domain."""

    #: the marker is removed (and counted as a wall hit)
    KILL = "kill"
    #: the marker is mirrored back into the domain
    REFLECT = "reflect"
    #: the marker re-enters at the opposite face
    PERIODIC = "periodic"
    #: the marker is removed and a new one loaded in the domain
    REINJECT = "reinject"

    @property
    def bc_type(self) -> str:
        """Return the name, as simgeometry's ``SimulationDomain`` reads a condition."""
        return self.value


def _faces(axis: str, faces: object) -> tuple[object, object]:
    """Return (lower, upper) from one condition for both faces or a pair."""
    if isinstance(faces, tuple):
        if len(faces) != 2:
            raise ValueError(
                f"axis {axis} takes one condition or a (lower, upper) pair"
            )
        return faces
    return faces, faces


class _AxisConditions:
    """Conditions on the lower and upper face of each axis, x, then y, then z."""

    def __init__(self, x: object, y: object = None, z: object = None) -> None:
        if z is not None and y is None:
            raise ValueError("a z condition needs a y condition")
        self._faces: dict[str, tuple[Any, Any]] = {}
        for axis, faces in zip(AXES, (x, y, z), strict=True):
            if faces is not None:
                self._faces[axis] = _faces(axis, faces)

    @property
    def ndim(self) -> int:
        """Return the number of axes with conditions."""
        return len(self._faces)

    @property
    def axes(self) -> tuple[str, ...]:
        """Return the axes with conditions."""
        return tuple(self._faces)

    def get_bc(self, dir: str, side: str) -> Any:
        """Return the condition at the ``side`` (``"min"`` or ``"max"``) of ``dir``."""
        if dir not in self._faces:
            raise ValueError(f"no boundary conditions along {dir!r}")
        if side not in SIDES:
            raise ValueError(f"a face is 'min' or 'max', got {side!r}")
        return self._faces[dir][SIDES.index(side)]

    def with_face(self, dir: str, side: str, condition: object) -> _AxisConditions:
        """Return a copy with ``condition`` at the ``side`` of ``dir``."""
        faces = {axis: list(pair) for axis, pair in self._faces.items()}
        self.get_bc(dir, side)
        faces[dir][SIDES.index(side)] = condition
        return type(self)(**{axis: tuple(pair) for axis, pair in faces.items()})

    def __repr__(self) -> str:
        """Return the conditions per axis."""
        axes = ", ".join(f"{axis}={pair!r}" for axis, pair in self._faces.items())
        return f"{type(self).__name__}({axes})"


FieldFaces = (
    FieldBoundaryCondition | tuple[FieldBoundaryCondition, FieldBoundaryCondition]
)
ParticleFaces = ParticleBC | tuple[ParticleBC, ParticleBC]


def _field_side_from_dict(
    direction: str, key: str, bc_type: str, bc_def: ConfigValue
) -> FieldBoundaryCondition:
    """Read one Dirichlet or Neumann side of the configuration-file form."""
    if not isinstance(bc_def, dict):
        # a bare value, e.g. ``min: 5 kV``
        bc_def = {"value": bc_def}
    side_type = bc_def.get("type", bc_type)
    if side_type not in {"dirichlet", "neumann"}:
        raise ValueError(
            f"field boundary '{direction}/{key}': a side of a "
            f"{bc_type} axis must be dirichlet or neumann, got {side_type!r}"
        )
    cls = _FIELD_TYPES[side_type]
    if "profile" in bc_def:
        return cls(FaceProfile.from_dict(bc_def["profile"], cls.default_unit or ""))
    if "value" in bc_def:
        if "unit" in bc_def:
            raise ValueError(
                f"field boundary '{direction}/{key}': write the "
                "value with its unit, e.g. value: 5 kV"
            )
        # A number is in V (V/m for Neumann); a string such as
        # "5 kV" keeps its own unit, which scales the value.
        return cls(bc_def["value"])
    if "func" in bc_def:
        func = bc_def["func"]
        return cls(
            func["expression"],
            unit=func["unit"],
            length_unit=func.get("length_unit", "m"),
        )
    raise ValueError("Dirichlet BC must define value or func")


class FieldBCs(_AxisConditions):
    """The field condition on each face, per axis one condition or a (lower, upper) pair.

    ::

        FieldBCs(x=(Dirichlet(0.0), Dirichlet(5 * u.kV)), y=Periodic())
    """

    def __init__(
        self,
        x: FieldFaces,
        y: FieldFaces | None = None,
        z: FieldFaces | None = None,
    ) -> None:
        """Check that every face has a condition and periodic faces come in pairs."""
        super().__init__(x, y, z)
        for axis, (lower, upper) in self._faces.items():
            for bc in (lower, upper):
                if not isinstance(bc, FieldBoundaryCondition):
                    raise TypeError(
                        f"a field condition at {axis} is Dirichlet, Neumann or "
                        f"Periodic, got {bc!r}"
                    )
            if (lower.bc_type == "periodic") != (upper.bc_type == "periodic"):
                raise ValueError(f"axis {axis} is periodic on both faces or neither")

    @staticmethod
    def uniform(
        ndim: int,
        lower: FieldBoundaryCondition,
        upper: FieldBoundaryCondition | None = None,
    ) -> FieldBCs:
        """Return ``lower`` on every lower face and ``upper`` (default: ``lower``)."""
        upper = lower if upper is None else upper
        return FieldBCs(*[(lower, upper)] * ndim)

    @staticmethod
    def grounded(ndim: int) -> FieldBCs:
        """Return 0 V on every face."""
        return FieldBCs.uniform(ndim, Dirichlet(0.0))

    @staticmethod
    def periodic(ndim: int) -> FieldBCs:
        """Return periodic conditions on every axis."""
        return FieldBCs.uniform(ndim, Periodic())

    def get_bc(self, dir: str, side: str) -> FieldBoundaryCondition:
        """Return the condition at the ``side`` (``"min"`` or ``"max"``) of ``dir``."""
        return super().get_bc(dir, side)

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form, the inverse of :meth:`from_dict`."""
        params: ConfigDict = {}
        for axis, (lower, upper) in self._faces.items():
            if lower.bc_type == "periodic":
                params[axis] = {"type": "periodic"}
                continue
            entry: ConfigDict = {"type": lower.bc_type}
            for key, bc in zip(SIDES, (lower, upper), strict=True):
                side = bc.value.to_dict()
                if bc.bc_type != lower.bc_type:
                    side["type"] = bc.bc_type
                entry[key] = side["value"] if list(side) == ["value"] else side
            params[axis] = entry
        return params

    @staticmethod
    def from_dict(bcs_dict: ConfigDict) -> FieldBCs:
        """Read the conditions from their configuration-file form.

        Per axis a ``type`` and the ``min`` and ``max`` sides, each a value
        (``5 kV``, or a number in V, V/m for Neumann), ``{value: ..., type:
        ...}`` for a side of another type, ``{func: {expression, unit,
        length_unit}}`` for an expression of x, y, z and t, or ``{profile:
        {coordinate, points, values, unit}}`` for a tabulated value (`FaceProfile`)::

            x: {type: dirichlet, min: 0 V, max: 5 kV}
            y: {type: periodic}
        """
        axes: dict[str, tuple[FieldBoundaryCondition, FieldBoundaryCondition]] = {}
        for direction, item in bcs_dict.items():
            # The axis ``type`` applies to both sides unless a side carries
            # its own ``type`` (e.g. a Neumann plasma face opposite a
            # Dirichlet extraction face).
            bc_type = item.get("type")
            if bc_type is None:
                bc_type = next(
                    (
                        item[key]["type"]
                        for key in SIDES
                        if isinstance(item.get(key), dict) and "type" in item[key]
                    ),
                    None,
                )
            if bc_type is None:
                raise ValueError(f"field boundary '{direction}' needs a type")
            if bc_type == "periodic":
                axes[direction] = (Periodic(), Periodic())
                continue
            if bc_type not in {"dirichlet", "neumann"}:
                raise NotImplementedError(
                    "Only dirichlet, neumann and periodic BCs are supported",
                )
            assert "min" in item and "max" in item
            lower, upper = (
                _field_side_from_dict(direction, key, bc_type, item[key])
                for key in SIDES
            )
            axes[direction] = (lower, upper)
        return FieldBCs(**axes)


class ParticleBCs(_AxisConditions):
    """What markers do at each face, per axis one `ParticleBC` or a (lower, upper) pair.

    ::

        ParticleBCs(x=(ParticleBC.REFLECT, ParticleBC.KILL), y=ParticleBC.PERIODIC)
    """

    def __init__(
        self,
        x: ParticleFaces,
        y: ParticleFaces | None = None,
        z: ParticleFaces | None = None,
    ) -> None:
        """Check every face's condition."""
        super().__init__(x, y, z)
        for axis, pair in self._faces.items():
            try:
                lower, upper = (ParticleBC(bc) for bc in pair)
                self._faces[axis] = (lower, upper)
            except ValueError as error:
                raise ValueError(
                    f"unknown particle boundary at {axis}: {pair}; one of "
                    f"{[bc.value for bc in ParticleBC]}"
                ) from error

    @staticmethod
    def uniform(
        ndim: int,
        lower: ParticleBC = ParticleBC.KILL,
        upper: ParticleBC | None = None,
    ) -> ParticleBCs:
        """Return ``lower`` on every lower face and ``upper`` (default: ``lower``)."""
        upper = lower if upper is None else upper
        return ParticleBCs(*[(lower, upper)] * ndim)

    @staticmethod
    def absorbing(ndim: int) -> ParticleBCs:
        """Return walls that remove the markers reaching them, on every face."""
        return ParticleBCs.uniform(ndim, ParticleBC.KILL)

    @staticmethod
    def periodic(ndim: int) -> ParticleBCs:
        """Return periodic conditions on every axis."""
        return ParticleBCs.uniform(ndim, ParticleBC.PERIODIC)

    def get_bc(self, dir: str, side: str) -> ParticleBC:
        """Return the condition at the ``side`` (``"min"`` or ``"max"``) of ``dir``."""
        return super().get_bc(dir, side)

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form, the inverse of :meth:`from_dict`."""
        return {
            axis: {side: bc.value for side, bc in zip(SIDES, pair, strict=True)}
            for axis, pair in self._faces.items()
        }

    @staticmethod
    def from_dict(bcs_dict: ConfigDict) -> ParticleBCs:
        """Read the conditions from ``{x: {min: kill, max: reflect}, ...}``."""
        return ParticleBCs(
            **{axis: (item["min"], item["max"]) for axis, item in bcs_dict.items()}
        )
