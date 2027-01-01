"""Conditions on the field at the faces of the box.

`Dirichlet` and `Neumann` give the potential, `Periodic` and `Axis` say what the face is, and
`Absorbing` lets the light waves of a run with Maxwell's equations out. There, a face at a
constant potential (``Dirichlet(0.0)``) is a perfect conductor, which reflects them.
"""

from __future__ import annotations

from dataclasses import InitVar, dataclass
from typing import Any, ClassVar, Literal

from plasma_params._types import Array, ConfigDict, ConfigValue
from plasma_params.base import Params
from plasma_params.boundary.axes import AxisConditions
from plasma_params.boundary.values import (
    AXES,
    SIDES,
    BoundaryValue,
    FaceProfile,
    SpaceFunction,
    Waveform,
    boundary_value,
    evaluate_value,
    value_schema,
    value_to_dict,
)

BCTypeField = Literal["dirichlet", "neumann", "periodic", "axis", "absorbing"]

#: the schema of a Dirichlet face that takes its voltage from an electrode
_NO_VALUE_SCHEMA: ConfigDict = {
    "type": "object",
    "properties": {"type": {"const": "dirichlet"}},
    "required": ["type"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class FieldBoundaryCondition(Params):
    """A condition on the potential at one face, with a value (see `boundary_value`).

    Parameters
    ----------
    value : float, Quantity, str, function, SpaceFunction, Waveform or FaceProfile, optional
        The value: a number in the unit of the class, a Quantity or a string such as
        ``"5 kV"`` (stored in the class unit), a typed Python function ``def f(x, y, z,
        t) -> float`` with its constants inside, an expression of ``x``, ``y``, ``z``
        and ``t`` [s], a `SpaceFunction`, a `Waveform` (`DC`, `RF`, `DCRF`,
        `MultiFrequency`, `Pulse`, `Ramp`) or a `FaceProfile`. The default is 0.
    unit : str, optional
        The unit of a plain number or an expression; by default the class unit.
    length_unit : str, optional
        The unit of ``x``, ``y``, ``z`` in an expression; default m.
    """

    bc_type: ClassVar[BCTypeField]
    #: the unit of the value
    default_unit: ClassVar[str] = ""

    value: BoundaryValue | None = 0.0
    unit: InitVar[str | None] = None
    length_unit: InitVar[str] = "m"

    def _read_value(self, value: Any, unit: str | None, length_unit: str) -> Any:
        """Return ``value`` in its stored form."""
        return boundary_value(
            value,
            unit or self.default_unit,
            length_unit=length_unit,
            name=f"{self.bc_type} value",
        )

    def __post_init__(  # type: ignore[override]
        self, unit: str | None = None, length_unit: str = "m"
    ) -> None:
        """Convert the value, then normalize and validate."""
        self._set("value", self._read_value(self.value, unit, length_unit))
        super().__post_init__()

    def evaluate(
        self,
        x: Array | None = None,
        y: Array | None = None,
        z: Array | None = None,
        t: Array | float | None = None,
    ) -> Any:
        """Return the value [SI] at the points and the time ``t`` [s].

        Parameters
        ----------
        x : float or array, optional
            The positions along x [m].
        y : float or array, optional
            The positions along y [m].
        z : float or array, optional
            The positions along z [m].
        t : float or array, optional
            The time [s]; ``None`` is 0 s.

        Returns
        -------
        float or array
            The value.

        Raises
        ------
        ValueError
            If the face has no value of its own, or a coordinate the value uses is
            missing.
        """
        if self.value is None:
            raise ValueError(
                "this face has no value of its own, its voltage is that of the electrode on it"
            )
        return evaluate_value(self.value, x=x, y=y, z=z, t=t)

    @property
    def is_time_dependent(self) -> bool:
        """Return whether the value depends on time."""
        value = self.value
        return (
            isinstance(value, (SpaceFunction, FaceProfile, Waveform))
            and value.is_time_dependent
        )

    def to_dict(self) -> ConfigDict:
        """Return a face value: ``{"value": ...}`` or a func, profile or waveform mapping."""
        if self.value is None:
            return {"type": self.bc_type}
        side = value_to_dict(self.value, self.default_unit)
        return side if isinstance(side, dict) else {"value": side}

    @classmethod
    def from_dict(cls, params: ConfigDict) -> Any:
        """Read the form of :meth:`to_dict`.

        Parameters
        ----------
        params : dict
            The configuration-file form of one face.

        Returns
        -------
        FieldBoundaryCondition
            The condition, of the class it is called on.

        Raises
        ------
        ValueError
            If the mapping is not one of value, func, profile or waveform.
        """
        if params == {"type": cls.bc_type}:
            return cls(None)
        return cls(params)  # type: ignore[arg-type]

    @classmethod
    def json_schema(cls) -> ConfigDict:
        """Return the schema of a face value: value, func, profile or waveform."""
        return {
            "title": cls.__name__,
            "description": f"A condition on the potential, in {cls.default_unit}.",
            **value_schema(cls.default_unit),
        }

    def __repr__(self) -> str:
        """Return the type and the value."""
        return f"{type(self).__name__}({self.value!r})"


@dataclass(frozen=True, repr=False)
class Dirichlet(FieldBoundaryCondition):
    """A fixed potential [V].

    Parameters
    ----------
    value : float, Quantity, str, function, SpaceFunction, Waveform or FaceProfile, optional
        The potential, in one of the forms of `FieldBoundaryCondition`. Without a value
        the face is an electrode of the case (`Electrode`), which gives its voltage.
    unit : str, optional
        The unit of a plain number or an expression; default V.
    length_unit : str, optional
        The unit of ``x``, ``y``, ``z`` in an expression; default m.
    """

    bc_type = "dirichlet"
    default_unit = "V"

    value: BoundaryValue | None = None

    def _read_value(self, value: Any, unit: str | None, length_unit: str) -> Any:
        """Return ``value`` in its stored form, ``None`` for the voltage of an electrode."""
        if value is None:
            return None
        return super()._read_value(value, unit, length_unit)

    @classmethod
    def json_schema(cls) -> ConfigDict:
        """Return the schema of a face value, or of a face without one."""
        schema = super().json_schema()
        return {**schema, "oneOf": [*schema["oneOf"], _NO_VALUE_SCHEMA]}


@dataclass(frozen=True, repr=False)
class Neumann(FieldBoundaryCondition):
    """A fixed normal derivative of the potential [V/m].

    Parameters
    ----------
    value : float, Quantity, str, function, SpaceFunction, Waveform or FaceProfile, optional
        The derivative, in one of the forms of `FieldBoundaryCondition`; default 0.
    unit : str, optional
        The unit of a plain number or an expression; default V/m.
    length_unit : str, optional
        The unit of ``x``, ``y``, ``z`` in an expression; default m.
    """

    bc_type = "neumann"
    default_unit = "V/m"


@dataclass(frozen=True)
class Periodic(Params):
    """A periodic axis: the face wraps to the opposite one. It has no value."""

    bc_type: ClassVar[BCTypeField] = "periodic"

    @property
    def is_time_dependent(self) -> bool:
        """Return ``False``."""
        return False

    def evaluate(self, **_: Any) -> Any:
        """Raise: a periodic face has no value."""
        raise ValueError("a periodic boundary condition has no value")


@dataclass(frozen=True)
class Axis(Params):
    """The symmetry axis r = 0 on the lower face of a cylindrical domain. It has no value."""

    bc_type: ClassVar[BCTypeField] = "axis"

    @property
    def is_time_dependent(self) -> bool:
        """Return ``False``."""
        return False

    def evaluate(self, **_: Any) -> Any:
        """Raise: an axis face has no value."""
        raise ValueError("an axis boundary condition has no value")


@dataclass(frozen=True)
class Absorbing(Params):
    """A face that light waves leave through, as if free space went on behind it.

    Only for Maxwell's equations (``equations: maxwell`` in a case). A code has an approximate
    condition for it, such as the first-order one of Silver and Mueller, which absorbs waves at
    normal incidence and reflects a part of the oblique ones. It has no value.
    """

    bc_type: ClassVar[BCTypeField] = "absorbing"

    @property
    def is_time_dependent(self) -> bool:
        """Return ``False``."""
        return False

    def evaluate(self, **_: Any) -> Any:
        """Raise: an absorbing face has no value."""
        raise ValueError("an absorbing boundary condition has no value")


FieldCondition = Dirichlet | Neumann | Periodic | Axis | Absorbing
#: an absorbing face in a configuration file
_ABSORBING: ConfigDict = {"type": "absorbing"}
_SIDE_TYPES: dict[str, type[FieldBoundaryCondition]] = {
    "dirichlet": Dirichlet,
    "neumann": Neumann,
}


def _side_from_dict(axis: str, side: str, axis_type: str, item: ConfigValue) -> Any:
    """Read one Dirichlet or Neumann face of the configuration-file form."""
    if not isinstance(item, dict):
        item = {"value": item}  # a bare value, e.g. ``min: 5 kV``
    item = dict(item)
    if item == {"type": "dirichlet"}:
        return Dirichlet()  # the voltage of an electrode
    side_type = item.pop("type", axis_type)
    if side_type == "axis":
        if side != "min":
            raise ValueError(
                f"field boundary '{axis}/{side}': an axis face is only on the lower face"
            )
        if item:
            raise ValueError(
                f"field boundary '{axis}/{side}': an axis face has no value"
            )
        return Axis()
    if side_type == "absorbing":
        if item:
            raise ValueError(
                f"field boundary '{axis}/{side}': an absorbing face has no value"
            )
        return Absorbing()
    if side_type not in _SIDE_TYPES:
        raise ValueError(
            f"field boundary '{axis}/{side}': a face of a {axis_type} axis is "
            f"dirichlet, neumann, absorbing or axis, got {side_type!r}"
        )
    if "unit" in item:
        raise ValueError(
            f"field boundary '{axis}/{side}': write the value with its unit, e.g. "
            "value: 5 kV"
        )
    if not item:
        raise ValueError(
            f"field boundary '{axis}/{side}': give one of value, func, profile or waveform"
        )
    return _SIDE_TYPES[side_type](item)


#: the conditions without a value, which their name says completely
_BY_NAME: dict[str, type[Params]] = {
    "periodic": Periodic,
    "absorbing": Absorbing,
    "axis": Axis,
}


@dataclass(frozen=True, repr=False)
class FieldBCs(AxisConditions):
    """The field condition on each face, per axis one condition or a (lower, upper) pair.

    ::

        FieldBCs(x=(Dirichlet(0.0), Dirichlet(5 * u.kV)), y=Periodic())

    Parameters
    ----------
    x : condition or pair
        The condition along x: a `Dirichlet`, `Neumann`, `Periodic`, `Axis` or `Absorbing`
        for both faces, or a ``(lower, upper)`` pair of them. Those without a value may be
        given by name, ``"periodic"``.
    y : condition or pair, optional
        The condition along y.
    z : condition or pair, optional
        The condition along z, which needs one along y.
    """

    def _condition(self, axis: str, condition: Any) -> Any:
        if isinstance(condition, str):
            if condition not in _BY_NAME:
                raise ValueError(
                    f"unknown field boundary at {axis}: {condition!r}; by name one of "
                    f"{list(_BY_NAME)}, or a Dirichlet or Neumann with its value"
                )
            return _BY_NAME[condition]()
        known = (FieldBoundaryCondition, Periodic, Axis, Absorbing)
        if not isinstance(condition, known):
            raise TypeError(
                f"a field condition at {axis} is Dirichlet, Neumann, Periodic, Axis or "
                f"Absorbing, got {condition!r}"
            )
        return condition

    def validate(self) -> None:
        """Check periodic faces come in pairs and an axis face is one lower face."""
        axis_faces: list[str] = []
        for axis in self.axes:
            lower, upper = self.pair(axis)
            if isinstance(lower, Periodic) != isinstance(upper, Periodic):
                raise ValueError(f"axis {axis} is periodic on both faces or neither")
            if isinstance(upper, Axis):
                raise ValueError(
                    f"field boundary {axis}/max: an axis face is only on the lower face"
                )
            if isinstance(lower, Axis):
                axis_faces.append(f"{axis}/min")
        if len(axis_faces) > 1:
            raise ValueError(
                f"field boundary: only one axis face is allowed, got {axis_faces}"
            )

    def get_bc(self, dir: str, side: str) -> FieldCondition:
        """Return the condition at the ``side`` (``"min"`` or ``"max"``) of ``dir``.

        Parameters
        ----------
        dir : str
            The axis: ``"x"``, ``"y"`` or ``"z"``.
        side : str
            ``"min"`` or ``"max"``.

        Returns
        -------
        Dirichlet, Neumann, Periodic, Axis or Absorbing
            The condition.

        Raises
        ------
        ValueError
            If `dir` has no conditions or `side` is not a side.
        """
        return super().get_bc(dir, side)

    @property
    def periodic_axes(self) -> tuple[bool, ...]:
        """Return whether each axis is periodic (periodic faces come in pairs)."""
        return tuple(isinstance(self.pair(axis)[0], Periodic) for axis in self.axes)

    @property
    def radial_axis(self) -> int | None:
        """Return the index of the axis with an `Axis` face, or ``None``."""
        for axis in self.axes:
            if isinstance(self.pair(axis)[0], Axis):
                return AXES.index(axis)
        return None

    @classmethod
    def grounded(cls, ndim: int) -> FieldBCs:
        """Return 0 V on every face.

        Parameters
        ----------
        ndim : int
            The number of axes.

        Returns
        -------
        FieldBCs
            The conditions.
        """
        return cls.uniform(ndim, Dirichlet(0.0))

    @classmethod
    def periodic(cls, ndim: int) -> FieldBCs:
        """Return periodic conditions on every axis.

        Parameters
        ----------
        ndim : int
            The number of axes.

        Returns
        -------
        FieldBCs
            The conditions.
        """
        return cls.uniform(ndim, Periodic())

    @property
    def is_time_dependent(self) -> bool:
        """Return whether any face changes in time."""
        return any(bc.is_time_dependent for axis in self.axes for bc in self.pair(axis))

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form, the inverse of :meth:`from_dict`."""
        params: ConfigDict = {}
        for axis in self.axes:
            lower, upper = self.pair(axis)
            if isinstance(lower, Periodic):
                params[axis] = {"type": "periodic"}
                continue
            # the type of the axis is that of its first face with a value
            base = next(
                (bc for bc in (lower, upper) if isinstance(bc, FieldBoundaryCondition)),
                lower,
            )
            if isinstance(base, Absorbing):
                params[axis] = dict(_ABSORBING)
                continue
            entry: ConfigDict = {"type": base.bc_type}
            for key, bc in zip(SIDES, (lower, upper), strict=True):
                if isinstance(bc, Axis):
                    entry[key] = {"type": "axis"}
                    continue
                if isinstance(bc, Absorbing):
                    entry[key] = dict(_ABSORBING)
                    continue
                side = bc.to_dict()
                if bc.bc_type != base.bc_type:
                    side["type"] = bc.bc_type
                entry[key] = side["value"] if list(side) == ["value"] else side
            params[axis] = entry
        return params

    @classmethod
    def json_schema(cls) -> ConfigDict:
        """Return the schema of ``{x: {type, min, max}, ...}``, including an axis face.

        The lower face may be ``{type: axis}``; the upper face never is, and the top-level
        ``type: axis`` form names the axis on the lower face and the upper face's own type.
        """
        axis_face = {
            "type": "object",
            "properties": {"type": {"const": "axis"}},
            "required": ["type"],
            "additionalProperties": False,
        }
        absorbing_face = {
            **axis_face,
            "properties": {"type": {"const": "absorbing"}},
        }

        def face(allow_axis: bool) -> ConfigDict:
            options = [
                value_schema("V", side_types=("dirichlet", "neumann")),
                value_schema("V/m", side_types=("dirichlet", "neumann")),
                _NO_VALUE_SCHEMA,
                absorbing_face,
            ]
            if allow_axis:
                options.append(axis_face)
            return {"anyOf": options}

        upper_of_axis = {
            "anyOf": [
                value_schema(
                    "V", side_types=("dirichlet", "neumann"), require_type=True
                ),
                value_schema(
                    "V/m", side_types=("dirichlet", "neumann"), require_type=True
                ),
                _NO_VALUE_SCHEMA,
                absorbing_face,
            ]
        }
        axis = {
            "oneOf": [
                {
                    "type": "object",
                    "properties": {"type": {"enum": ["periodic", "absorbing"]}},
                    "required": ["type"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "type": {"enum": ["dirichlet", "neumann"]},
                        "min": face(True),
                        "max": face(False),
                    },
                    "required": ["type", "min", "max"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "type": {"const": "axis"},
                        "min": axis_face,
                        "max": upper_of_axis,
                    },
                    "required": ["type", "max"],
                    "additionalProperties": False,
                },
            ]
        }
        return {
            "type": "object",
            "title": "FieldBCs",
            "description": "The condition on the field at each face, per axis.",
            "properties": {name: axis for name in AXES},
            "additionalProperties": False,
        }

    @classmethod
    def box_schema(cls) -> ConfigDict:
        """Return the schema of a case: per axis, or one name for every face."""
        return {"anyOf": [{"enum": ["periodic", "absorbing"]}, cls.json_schema()]}

    @classmethod
    def from_dict(cls, params: ConfigDict) -> FieldBCs:
        """Read the conditions from their configuration-file form.

        Per axis a ``type`` and the ``min`` and ``max`` faces, each a value (``5 kV``, or a number
        in V, V/m for Neumann), ``{value: ..., type: ...}`` for a face of another type,
        ``{type: dirichlet}`` for the voltage of an electrode of the case,
        ``{type: absorbing}`` for a face that light leaves through,
        ``{func: {source, unit, length_unit}}`` for a typed function of x, y, z and t, or
        ``{profile: {coordinate, points, values, unit}}`` for a tabulated value::

            x: {type: dirichlet, min: 0 V, max: 5 kV}
            y: {type: periodic}

        An axis with two absorbing faces is ``{type: absorbing}``.

        Parameters
        ----------
        params : dict
            The configuration-file form, one mapping per axis.

        Returns
        -------
        FieldBCs
            The conditions.

        Raises
        ------
        ValueError
            If an axis, a key or a type is unknown, or a face is missing or invalid.
        """
        if not isinstance(params, dict):
            raise ValueError(
                f"field boundaries need a mapping per axis, got {params!r}"
            )
        unknown = set(params) - {"x", "y", "z"}
        if unknown:
            raise ValueError(
                f"field boundaries are along x, y and z, got {sorted(unknown)}"
            )
        axes: dict[str, tuple[Any, Any]] = {}
        for axis, item in params.items():
            if not isinstance(item, dict):
                raise ValueError(
                    f"field boundary '{axis}' needs a mapping with type, min and max, "
                    f"got {item!r}"
                )
            unknown = sorted(set(item) - {"type", "min", "max"})
            if unknown:
                raise ValueError(
                    f"field boundary '{axis}': unknown key(s) {unknown}; "
                    "known: ['max', 'min', 'type']"
                )
            # The axis ``type`` applies to both faces unless a face carries its own (e.g. a
            # Neumann plasma face opposite a Dirichlet extraction face).
            axis_type = item.get("type")
            if axis_type is None:
                types = [
                    item[key]["type"]
                    for key in SIDES
                    if isinstance(item.get(key), dict) and "type" in item[key]
                ]
                # an absorbing face says nothing about the opposite one
                types.sort(key=lambda kind: kind == "absorbing")
                axis_type = types[0] if types else None
            if axis_type is None:
                raise ValueError(f"field boundary '{axis}' needs a type")
            if axis_type == "periodic":
                axes[axis] = (Periodic(), Periodic())
                continue
            if axis_type == "absorbing":
                if any(item.get(key, _ABSORBING) != _ABSORBING for key in SIDES):
                    raise ValueError(
                        f"field boundary '{axis}': the faces of an absorbing axis have no "
                        "value; for one absorbing face give the axis the type of the other"
                    )
                axes[axis] = (Absorbing(), Absorbing())
                continue
            if axis_type == "axis":
                if "max" not in item:
                    raise ValueError(f"field boundary '{axis}' needs ['max']")
                if "min" in item:
                    lower = _side_from_dict(axis, "min", "axis", item["min"])
                    if not isinstance(lower, Axis):
                        raise ValueError(
                            f"field boundary '{axis}/min': an axis face is Axis"
                        )
                upper_item = item["max"]
                if not isinstance(upper_item, dict) or "type" not in upper_item:
                    raise ValueError(
                        f"field boundary '{axis}/max': the upper face of an axis "
                        "needs its type (dirichlet, neumann or absorbing)"
                    )
                upper = _side_from_dict(axis, "max", upper_item["type"], upper_item)
                if isinstance(upper, Axis):
                    raise ValueError(
                        f"field boundary '{axis}/max': an axis face is only on the lower face"
                    )
                axes[axis] = (Axis(), upper)
                continue
            if axis_type not in _SIDE_TYPES:
                raise ValueError(
                    f"field boundary '{axis}': the type is dirichlet, neumann, "
                    f"periodic, absorbing or axis, got {axis_type!r}"
                )
            missing = [key for key in SIDES if key not in item]
            if missing:
                raise ValueError(f"field boundary '{axis}' needs {missing}")
            pair = tuple(  # type: ignore[assignment]
                _side_from_dict(axis, key, axis_type, item[key]) for key in SIDES
            )
            if isinstance(pair[1], Axis):
                raise ValueError(
                    f"field boundary '{axis}/max': an axis face is only on the lower face"
                )
            if isinstance(pair[0], Axis) and isinstance(pair[1], Axis):
                raise ValueError(
                    f"field boundary '{axis}': an axis face is only on the lower face"
                )
            axes[axis] = pair
        return cls(**axes)
