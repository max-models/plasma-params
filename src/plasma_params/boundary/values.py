"""The value of a boundary condition: a number, a function, a waveform or a table.

A condition stores its value in one of four forms:

* a ``float``, in the unit of the condition (V for `Dirichlet`, V/m for `Neumann`); a Quantity
  or a string such as ``"5 kV"`` is converted to it;
* a `SpaceFunction`, made from a Python function such as ``def f(x, y, z)`` (or from a
  one-line expression string such as ``"450 * sin(2 * pi * 13.56e6 * t)"``);
* a `Waveform` (`DC`, `RF`, `DCRF`, `MultiFrequency`, `Pulse`, `Ramp`), typed parameters of a
  time-dependent drive in the unit of the condition;
* a `FaceProfile`, values tabulated along one coordinate of the face, which a run may update.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from plasma_params._types import Array, ConfigDict, ConfigValue
from plasma_params.boundary.waveforms import WAVEFORM_SCHEMA, Waveform
from plasma_params.units import (
    _astropy_units,
    is_quantity,
    parse_quantity,
    to_unit,
    with_unit,
)

AXES = ("x", "y", "z")
SIDES = ("min", "max")
#: Units of boundary values that are SI already, so that they need no astropy.
_SI_UNITS = frozenset({"m", "V", "V/m", "V / m"})


def _namespace() -> dict[str, Any]:
    """Return the names a boundary function may use: math and numpy functions and constants."""
    import builtins
    import math

    namespace: dict[str, Any] = {
        name: getattr(math, name) for name in dir(math) if not name.startswith("_")
    }
    import numpy as np

    builtin_names = set(dir(builtins))
    for name in dir(np):
        if not name.startswith("_") and name not in builtin_names:
            namespace[name] = getattr(np, name)
    namespace.update({"math": math, "np": np, "numpy": np})
    namespace["__builtins__"] = dict(vars(builtins))
    return namespace


def _allowed_names() -> set[str]:
    """Return the names a boundary function may read from outside its body."""
    import builtins

    return set(_namespace()) | set(dir(builtins)) | {"__builtins__"}


def _allowed_objects_by_name() -> dict[str, set[int]]:
    """Return, per name, the ids of the objects a boundary function may use.

    Matching is by name: importing ``sin`` from math or numpy is allowed, while a module
    variable ``sin = math.cos`` that silently changes the function is refused.
    """
    import builtins
    import math

    allowed: dict[str, set[int]] = {}
    for key, value in _namespace().items():
        if key != "__builtins__":
            allowed.setdefault(key, set()).add(id(value))
    for name in dir(math):
        if not name.startswith("_"):
            allowed.setdefault(name, set()).add(id(getattr(math, name)))
    for name in dir(builtins):
        if not name.startswith("_"):
            allowed.setdefault(name, set()).add(id(getattr(builtins, name)))
    return allowed


def _normalize_source(source: str) -> str:
    """Return ``source`` dedented and without surrounding blank lines."""
    import textwrap

    return textwrap.dedent(source).strip()


def _function_parts(
    source: str, name: str = "a boundary function"
) -> tuple[Any, set[str], set[str]]:
    """Validate the source of a function of x, y, z, t; return its AST, uses, outside names.

    The annotations are removed from the AST: they are free, and may name what the function
    cannot see when it is rebuilt from a file.
    """
    import ast

    source = _normalize_source(source)
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise ValueError(f"{name}: invalid Python function source: {error}") from error
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError(f"{name}: the source is one function definition")
    node = tree.body[0]
    if node.decorator_list:
        raise ValueError(f"{name}: a boundary function is not decorated")
    arguments = node.args
    parameters = [parameter.arg for parameter in arguments.args]
    if (
        not parameters
        or not set(parameters) <= {"x", "y", "z", "t"}
        or arguments.posonlyargs
        or arguments.vararg is not None
        or arguments.kwarg is not None
        or arguments.kwonlyargs
        or arguments.defaults
    ):
        raise ValueError(
            f"{name}: the parameters are some of x, y, z and t, without defaults, as in "
            f"def f(x, y, z), got def {node.name}({ast.unparse(arguments)})"
        )
    node.returns = None
    for parameter in arguments.args:
        parameter.annotation = None
    # names bound inside the body are local; everything else must be in the allowed namespace
    local = set(parameters)
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
            local.add(child.id)
        elif isinstance(child, ast.arg):
            local.add(child.arg)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if child is not node:
                local.add(child.name)
        elif isinstance(child, (ast.Import, ast.ImportFrom)):
            for alias in child.names:
                local.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(child, (ast.Global, ast.Nonlocal)):
            raise ValueError(
                f"{name}: a boundary function has no global or nonlocal names"
            )
    allowed = _allowed_names()
    used = {
        child.id
        for child in ast.walk(node)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
    }
    uses = used & set(parameters)
    outside_names = used - local
    outside = sorted(outside_names - allowed)
    if outside:
        raise ValueError(
            f"{name}: the function uses outside name(s) {outside}; put constants inside the "
            "function (math and numpy functions are available)"
        )
    return tree, uses, outside_names


def _compiled(tree: Any) -> Callable[..., Any]:
    """Return the function of a validated AST, called with its own parameters."""
    namespace = _namespace()
    exec(compile(tree, "<boundary function>", "exec"), namespace)
    return cast("Callable[..., Any]", namespace[tree.body[0].name])


def _unit_factor(unit: str | None) -> float:
    """Return the factor from ``unit`` to SI units."""
    if not unit or unit in _SI_UNITS:
        return 1.0
    return float(_astropy_units().Quantity(1.0, unit).si.value)


def _parameters(tree: Any) -> tuple[int, ...]:
    """Return the places in (x, y, z, t) of the function's parameters, in their order."""
    return tuple("xyzt".index(item.arg) for item in tree.body[0].args.args)


class SpaceFunction:
    """A value given as a Python function, or an expression, of x, y, z and t.

    A setting takes the function or the string itself and makes this class from it, in the
    unit of the setting. Write it out only for another unit:
    ``SpaceFunction(f, unit="mT", length_unit="mm")``.

    A function is self-contained: its constants are defined inside, or are math or numpy
    functions and constants; reading a module variable is refused. Its source
    (`inspect.getsource`) is kept, compared and written to the configuration file, so a
    file rebuilds the same function.

    An expression string such as ``"450 * sin(2 * pi * 13.56e6 * t)"`` is wrapped into
    a function too. Two functions are equal when their source, unit and
    length unit are.

    Parameters
    ----------
    expression : function, str or float
        A function such as ``def f(x, y, z)``, whose parameters are some of ``x``,
        ``y``, ``z`` and ``t`` [s]; an expression of them, or a number.
    unit : str, optional
        The unit of the returned value; ``None`` for SI units.
    length_unit : str, optional
        The unit in which the function takes ``x``, ``y`` and ``z``; default m.

    Raises
    ------
    ValueError
        If the function or the expression does not have this form, or uses a name from
        outside.
    TypeError
        If `expression` is not a function, a string or a number.
    """

    def __init__(
        self,
        expression: str | int | float | Callable[..., float],
        unit: str | None = None,
        length_unit: str = "m",
    ) -> None:
        """Build a function from a Python def, an expression string or a number."""
        if callable(expression):
            import inspect

            if not inspect.isfunction(expression) or expression.__name__ == "<lambda>":
                raise ValueError(
                    "a boundary function is a named function such as def f(x, y, z), not "
                    "a lambda or another callable, because its source is written to the "
                    'configuration file; a short one can be a string, "0.02 * x"'
                )
            try:
                source = inspect.getsource(expression)
            except (OSError, TypeError) as error:
                raise ValueError(
                    "a boundary function needs source: define it at module level in a file"
                ) from error
            source = _normalize_source(source)
            tree, uses, outside_names = _function_parts(source)
            closure = inspect.getclosurevars(expression)
            if closure.nonlocals:
                raise ValueError(
                    f"the function uses outside name(s) {sorted(closure.nonlocals)}; put "
                    "constants inside the function (math and numpy functions are available)"
                )
            module_globals = getattr(expression, "__globals__", {})
            allowed_objects = _allowed_objects_by_name()
            rebinding = sorted(
                used_name
                for used_name in outside_names
                if used_name in module_globals
                and id(module_globals[used_name])
                not in allowed_objects.get(used_name, set())
            )
            if rebinding:
                raise ValueError(
                    f"the function uses outside name(s) {rebinding}; put constants inside the "
                    "function (math and numpy functions are available)"
                )
        else:
            if isinstance(expression, str):
                text = expression
            elif isinstance(expression, bool) or not isinstance(
                expression, (int, float)
            ):
                raise TypeError(
                    f"a boundary expression is a string or a number, got {expression!r}"
                )
            else:
                text = repr(float(expression))
            import ast

            try:
                expression_ast = ast.parse(text, mode="eval")
            except SyntaxError as error:
                raise ValueError(
                    f"invalid boundary expression {text!r}: {error}"
                ) from error
            if isinstance(
                expression_ast.body,
                (
                    ast.Lambda,
                    ast.List,
                    ast.Tuple,
                    ast.Set,
                    ast.Dict,
                    ast.ListComp,
                    ast.SetComp,
                    ast.DictComp,
                    ast.GeneratorExp,
                ),
            ) or (
                isinstance(expression_ast.body, ast.Constant)
                and not isinstance(expression_ast.body.value, (int, float))
                or isinstance(expression_ast.body, ast.Constant)
                and isinstance(expression_ast.body.value, bool)
            ):
                raise ValueError(
                    f"the boundary expression {text!r} is not a numeric expression of "
                    "x, y, z and t"
                )
            body = ast.unparse(expression_ast)
            source = (
                "def f(x: float, y: float, z: float, t: float) -> float:\n"
                f"    return {body}"
            )
            tree, uses, _ = _function_parts(source)
        self.source = source
        self.unit = unit
        self.length_unit = length_unit
        self._factor = _unit_factor(unit)
        self._length_factor = 1.0 / _unit_factor(length_unit)
        self._uses = uses
        self._function = _compiled(tree)
        self._parameters = _parameters(tree)

    @classmethod
    def _from_parts(
        cls, source: str, unit: str | None, length_unit: str
    ) -> SpaceFunction:
        """Build from source without re-reading a Python object."""
        instance = cls.__new__(cls)
        source = _normalize_source(source)
        tree, uses, _ = _function_parts(source)
        instance.source = source
        instance.unit = unit
        instance.length_unit = length_unit
        instance._factor = _unit_factor(unit)
        instance._length_factor = 1.0 / _unit_factor(length_unit)
        instance._uses = uses
        instance._function = _compiled(tree)
        instance._parameters = _parameters(tree)
        return instance

    @property
    def coordinates(self) -> tuple[str, ...]:
        """Return the coordinates among x, y and z the function uses."""
        return tuple(name for name in AXES if name in self._uses)

    @property
    def is_time_dependent(self) -> bool:
        """Return whether the function uses ``t``."""
        return "t" in self._uses

    def evaluate(
        self,
        x: Array | float | None = None,
        y: Array | float | None = None,
        z: Array | float | None = None,
        t: Array | float | None = None,
    ) -> Any:
        """Return the value [SI] at the given points and time.

        Arrays are evaluated elementwise.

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
            The value, an array when a coordinate is one.

        Raises
        ------
        ValueError
            If a coordinate the function uses is not given.
        """
        given = {"x": x, "y": y, "z": z}
        missing = sorted(
            name
            for name in ("x", "y", "z")
            if name in self._uses and given[name] is None
        )
        if missing:
            raise ValueError(f"the function needs the coordinate(s) {missing}")
        args = [
            np.asarray(0.0 if value is None else value, dtype=float)
            for value in (x, y, z)
        ]
        args = [arg * self._length_factor for arg in args]
        args.append(np.asarray(0.0 if t is None else t, dtype=float))
        shape = np.broadcast_shapes(*(arg.shape for arg in args))
        if shape == ():
            return (
                float(self._function(*(float(args[i]) for i in self._parameters)))
                * self._factor
            )
        broadcast = [np.broadcast_to(args[i], shape) for i in self._parameters]
        try:
            result = np.asarray(self._function(*broadcast), dtype=float)
            if result.shape in ((), shape):
                return np.broadcast_to(result, shape) * self._factor
        except (TypeError, ValueError):
            pass
        flat = [arg.ravel() for arg in broadcast]
        values = np.fromiter(
            (self._function(*values) for values in zip(*flat, strict=True)),
            dtype=float,
            count=broadcast[0].size,
        )
        return values.reshape(shape) * self._factor

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form, ``{"func": {source, unit[, length_unit]}}``."""
        func: ConfigDict = {"source": self.source, "unit": self.unit}
        if self.length_unit != "m":
            func["length_unit"] = self.length_unit
        return {"func": func}

    @classmethod
    def from_dict(cls, params: ConfigDict, unit: str | None = None) -> SpaceFunction:
        """Read ``{source, unit, length_unit}``.

        Parameters
        ----------
        params : dict
            The mapping, with at least a ``source``.
        unit : str, optional
            The unit of a mapping without one.

        Returns
        -------
        SpaceFunction
            The function.

        Raises
        ------
        ValueError
            If a key is unknown or the source is missing or invalid.
        """
        unknown = set(params) - {"source", "unit", "length_unit"}
        if unknown or "source" not in params:
            raise ValueError(
                f"a func has a source and optionally unit and length_unit, got "
                f"{sorted(params)}"
            )
        if not isinstance(params["source"], str):
            raise ValueError(f"a func source is a string, got {params['source']!r}")
        return cls._from_parts(
            params["source"],
            params.get("unit", unit),
            params.get("length_unit", "m"),
        )

    def __eq__(self, other: object) -> bool:
        """Compare the source, unit and length unit."""
        if not isinstance(other, SpaceFunction):
            return NotImplemented
        return (self.source, self.unit, self.length_unit) == (
            other.source,
            other.unit,
            other.length_unit,
        )

    def __hash__(self) -> int:
        """Hash like the tuple that defines equality."""
        return hash((self.source, self.unit, self.length_unit))

    def __repr__(self) -> str:
        """Return the constructor call."""
        return (
            f"SpaceFunction({self.source!r}, unit={self.unit!r}, "
            f"length_unit={self.length_unit!r})"
        )


@dataclass(eq=False)
class FaceProfile:
    """A face value tabulated along one coordinate, linear between the points.

    Beyond the ends it has the value of the nearer end. The table can change during a
    run (`update`), e.g. the potential a beam-optics code returns for the face, so it
    counts as time dependent and the field solvers read it again before every solve. It
    is mutable on purpose; a frozen condition may still hold one.

    Parameters
    ----------
    coordinate : str
        The axis the value varies along on the face: ``"x"``, ``"y"`` or ``"z"``.
    points : array of float
        The positions on it [m], two or more, increasing.
    values : array of float
        The values at the points, in `unit`.
    unit : str, optional
        The unit of the values; default V.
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
        return _unit_factor(self.unit)

    def update(self, values: Array) -> None:
        """Replace the values (in `unit`, one per point).

        Parameters
        ----------
        values : array of float
            The new values.

        Raises
        ------
        ValueError
            If there are not as many values as points.
        """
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
        """Return the value [SI] at the points, interpolated along `coordinate`.

        Parameters
        ----------
        x : array, optional
            The positions along x [m].
        y : array, optional
            The positions along y [m].
        z : array, optional
            The positions along z [m].
        t : float or array, optional
            Not used, the table has the values of now.

        Returns
        -------
        array
            The value at each point.

        Raises
        ------
        ValueError
            If the coordinate of the profile is not given.
        """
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
        """Create the profile from ``{coordinate, points [m], values, unit}``.

        Parameters
        ----------
        params : dict
            The mapping.
        unit : str, optional
            The unit of a mapping without one; default V.

        Returns
        -------
        FaceProfile
            The profile.

        Raises
        ------
        ValueError
            If a key is unknown or the table is invalid.
        """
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


BoundaryValue = float | SpaceFunction | FaceProfile | Waveform

#: the schema of ``{"func": {...}}``, a function of x, y, z and t
FUNC_SCHEMA: ConfigDict = {
    "type": "object",
    "properties": {
        "source": {"type": "string"},
        "unit": {"type": ["string", "null"]},
        "length_unit": {"type": "string"},
    },
    "required": ["source"],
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


def value_schema(
    unit: str, *, side_types: tuple[str, ...] = (), require_type: bool = False
) -> ConfigDict:
    """Return the schema of one face's value in its file form.

    The value is ``{value: ...}``, ``{func: ...}``, ``{profile: ...}`` or ``{waveform:
    ...}``.

    Parameters
    ----------
    unit : str
        The unit of a plain number.
    side_types : tuple of str, optional
        The allowed values of a ``type`` key, as the faces of `FieldBCs` are written;
        with them a bare value is allowed too.
    require_type : bool, optional
        Require the ``type`` key and refuse a bare value.

    Returns
    -------
    dict
        The JSON Schema.
    """
    from plasma_params.schema import quantity

    properties: ConfigDict = {}
    if side_types:
        properties["type"] = {"enum": list(side_types)}
    one_of = [
        {
            "type": "object",
            "properties": {**properties, key: schema},
            "required": ["type", key] if require_type else [key],
            "additionalProperties": False,
        }
        for key, schema in (
            ("value", quantity(unit)),
            ("func", FUNC_SCHEMA),
            ("profile", PROFILE_SCHEMA),
            ("waveform", WAVEFORM_SCHEMA),
        )
    ]
    if side_types and not require_type:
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

    A plain number is in ``unit``; a Quantity or a string with a unit (``"5 kV"``) is
    converted to it; a Python function is stored by its source; any other string is an
    expression, wrapped into a `SpaceFunction`; a mapping is the file form (``{"value":
    ...}``, ``{"func": ...}``, ``{"profile": ...}`` or ``{"waveform": ...}``); a
    `Waveform` has its levels in ``unit``, converted to SI.

    Parameters
    ----------
    value : float, Quantity, str, function, dict, SpaceFunction, FaceProfile or Waveform
        The value as it is given.
    unit : str
        The unit of the value.
    length_unit : str, optional
        The unit of ``x``, ``y``, ``z`` in an expression; default m.
    name : str, optional
        What the errors call the value.

    Returns
    -------
    float, SpaceFunction, FaceProfile or Waveform
        The stored form.

    Raises
    ------
    TypeError
        If `value` is none of these forms.
    ValueError
        If the value has another dimension or its form is invalid.
    """
    if isinstance(value, (SpaceFunction, FaceProfile)):
        return value
    if isinstance(value, Waveform):
        return value.scaled(_unit_factor(unit))
    if callable(value):
        function = cast("Callable[..., float]", value)
        return SpaceFunction(function, unit=unit, length_unit=length_unit)
    if isinstance(value, dict):
        return _value_from_dict(value, unit, name)
    if isinstance(value, str):
        try:
            quantity = parse_quantity(value)
        except (TypeError, ValueError):
            return SpaceFunction(value, unit=unit, length_unit=length_unit)
        if quantity.unit == _astropy_units().dimensionless_unscaled:
            return float(quantity.value)
        return float(to_unit(quantity, unit, name))
    if is_quantity(value):
        return float(to_unit(value, unit, name))
    if isinstance(value, bool) or not _is_number(value):
        raise TypeError(
            f"{name}: a boundary value is a number, a quantity, a Python function, an "
            f"expression, a waveform or a FaceProfile, got {value!r}"
        )
    return float(value)


def _value_from_dict(params: ConfigDict, unit: str, name: str) -> BoundaryValue:
    if len(params) != 1 or next(iter(params)) not in {
        "value",
        "func",
        "profile",
        "waveform",
    }:
        raise ValueError(
            f"{name}: give one of value, func, profile or waveform, got {sorted(params)}"
        )
    ((key, item),) = params.items()
    if key == "profile":
        return FaceProfile.from_dict(item, unit)
    if key == "func":
        return SpaceFunction.from_dict(item, unit)
    if key == "waveform":
        return Waveform.from_dict(item).scaled(_unit_factor(unit))
    return boundary_value(item, unit, name=name)


def _is_unit(unit: Any, reference: str) -> bool:
    """Return whether ``unit`` is a unit of the kind of ``reference``."""
    try:
        return _astropy_units().Unit(unit).is_equivalent(reference)
    except (TypeError, ValueError):
        return False


def number_or_function(value: Any, unit: str, name: str) -> float | SpaceFunction:
    """Return ``value`` as a finite number or as a `SpaceFunction`.

    It takes what `boundary_value` takes except tables and waveforms.

    Parameters
    ----------
    value : float, Quantity, str, function, dict or SpaceFunction
        The value as it is given.
    unit : str
        The unit of the value, ``""`` for a dimensionless one.
    name : str
        What the value is called; every message starts with it.

    Returns
    -------
    float or SpaceFunction
        The number in `unit`, or the function of that unit.

    Raises
    ------
    ValueError
        If the value is refused, whatever the reason.
    """
    if isinstance(value, Mapping) and set(value) != {"func"}:
        raise ValueError(
            f"{name}: the value is a number, a quantity or an expression, in a file "
            f"also {{func: ...}}, got a mapping with {[str(key) for key in value]}"
        )
    if isinstance(value, np.bool_):
        value = bool(value)
    try:
        stored = boundary_value(value, unit, name=name)
    except (OverflowError, TypeError, ValueError) as error:
        text = str(error)
        raise ValueError(
            text if text.startswith(name) else f"{name}: {text}"
        ) from error
    if isinstance(stored, SpaceFunction):
        if stored.unit is not None and not _is_unit(stored.unit, unit):
            raise ValueError(
                f"{name}: the expression must be "
                f"{f'in units of {unit}' if unit else 'dimensionless'}, got {stored.unit!r}"
            )
        if not _is_unit(stored.length_unit, "m"):
            raise ValueError(
                f"{name}: length_unit must be a length, got {stored.length_unit!r}"
            )
        return stored
    if not isinstance(stored, float):
        raise ValueError(
            f"{name}: the value is a number, a quantity or an expression, got {value!r}"
        )
    if not math.isfinite(stored):
        raise ValueError(f"{name}: the value must be finite, got {value!r}")
    return stored


def value_to_dict(value: BoundaryValue, unit: str) -> ConfigValue:
    """Return the file form of a stored value: a quantity string or a mapping.

    Parameters
    ----------
    value : float, SpaceFunction, FaceProfile or Waveform
        The stored value.
    unit : str
        The unit of a number.

    Returns
    -------
    str or dict
        The file form, read back by `boundary_value`.
    """
    if isinstance(value, Waveform):
        return {"waveform": value.to_dict()}
    if isinstance(value, (SpaceFunction, FaceProfile)):
        return value.to_dict()
    return with_unit(value, unit)


def evaluate_value(
    value: BoundaryValue,
    x: Array | None = None,
    y: Array | None = None,
    z: Array | None = None,
    t: Array | float | None = None,
) -> Any:
    """Return a stored value [SI] at the points and the time ``t``; a number is constant.

    Parameters
    ----------
    value : float, SpaceFunction, FaceProfile or Waveform
        The stored value.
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
        If a coordinate the value uses is not given.
    """
    if isinstance(value, Waveform):
        return value.evaluate(t=t)
    if isinstance(value, (SpaceFunction, FaceProfile)):
        return value.evaluate(x=x, y=y, z=z, t=t)
    return value
