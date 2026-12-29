"""Physical quantities in the setup of a model: astropy Quantities in, plain numbers out.

Every physical setting declares the unit the code keeps it in (SI, and eV for
energies and temperatures as kT). It may be given as

- an astropy Quantity, ``0.1 * u.ns`` (also an array, or a list of them);
- a string an astropy Quantity parses, ``"0.1 ns"``, as in a configuration file;
- a bare number, which is already in the declared unit.

and is stored as a float (or a tuple of floats) in the declared unit, so the
models and their arrays never see a Quantity. A value of the wrong dimension
raises. Temperatures and energies convert between K, eV and J.

astropy is imported only when a Quantity or a string is given: a bare number
needs no astropy. Install it with ``uv pip install plasma-params``.

A dataclass declares the unit of a field with :func:`unit_field` and calls
:func:`convert_units` in its ``__post_init__``; a function converts an argument
with :func:`to_unit` (or :func:`to_array` for arrays); a configuration file
writes a value back with :func:`with_unit`, e.g. ``dt: 1e-10 s``.
"""

from __future__ import annotations

import ast
import dataclasses
import enum
import functools
import math
import re
import sys
from collections.abc import Mapping
from typing import Any

import numpy as np

__all__ = [
    "convert_units",
    "dataclass_to_dict",
    "describe",
    "is_quantity",
    "parse_quantity",
    "rate_to_si",
    "to_array",
    "to_unit",
    "unit_field",
    "unit_metadata",
    "with_unit",
]


def _astropy_units() -> Any:
    """Return ``astropy.units``, importing it on first use, with the Townsend enabled."""
    try:
        import astropy.units as u  # noqa: PLC0415
    except ImportError as error:  # pragma: no cover - astropy is a test dependency
        raise ImportError(
            "quantities need astropy: uv pip install plasma-params"
        ) from error
    # astropy's "Td" is a tera-day, so the Townsend is "townsend" there; the
    # strings this module reads take "Td" as the Townsend (see parse_quantity)
    if "townsend" not in u.get_current_unit_registry().registry:
        townsend = u.def_unit(
            "townsend",
            1e-21 * u.V * u.m**2,
            doc="Townsend: the unit of a reduced electric field E/N",
        )
        u.add_enabled_units([townsend])
    return u


def __getattr__(name: str) -> Any:
    """Return ``Td``, the Townsend (1e-21 V m^2) as an astropy unit, on first use."""
    if name == "Td":
        return _astropy_units().Unit("townsend")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def is_quantity(value: Any) -> bool:
    """Return whether ``value`` is an astropy Quantity (without importing astropy).

    Parameters
    ----------
    value : object
        Any value.

    Returns
    -------
    bool
        ``True`` for an astropy Quantity.
    """
    units = sys.modules.get("astropy.units")
    return units is not None and isinstance(value, units.Quantity)


def unit_metadata(unit: str, *, array: bool = False) -> dict[str, Any]:
    """Return the field metadata that declares ``unit``, for ``dataclasses.field``.

    The form for a field without a default, which type checkers read as a
    required field (they read any other call as a default)::

    ``array=True`` keeps arrays as arrays (:func:`to_array`) instead of
    turning them into tuples (:func:`to_unit`).

    Parameters
    ----------
    unit : str
        The unit the field is kept in.
    array : bool, optional
        Keep arrays as arrays (:func:`to_array`) instead of turning them into tuples
        (:func:`to_unit`).

    Returns
    -------
    dict
        The metadata, read by :func:`convert_units`.
    """
    return {"unit": unit, "array": array}


def unit_field(
    unit: str, default: Any = dataclasses.MISSING, *, array: bool = False, **kwargs: Any
) -> Any:
    """Return a dataclass field kept in ``unit``, with a default.

    :func:`convert_units` turns a Quantity or a string given for it into numbers in
    ``unit``. A field without a default is better declared with
    ``dataclasses.field(metadata=unit_metadata(unit))``, which type checkers read as
    required.

    Parameters
    ----------
    unit : str
        The unit the field is kept in.
    default : object, optional
        The default value, in `unit`.
    array : bool, optional
        Keep arrays as arrays.
    **kwargs : object
        Further arguments of ``dataclasses.field``.

    Returns
    -------
    dataclasses.Field
        The field.
    """
    return dataclasses.field(
        default=default, metadata=unit_metadata(unit, array=array), **kwargs
    )


def parse_quantity(value: str) -> Any:
    """Return the Quantity of a string such as ``"0.1 ns"`` or ``"[[0, 1], [2, 3]] mm"``.

    ``Td`` is the Townsend (in astropy it would be a tera-day).

    Parameters
    ----------
    value : str
        A number or a (nested) list of numbers, with a unit.

    Returns
    -------
    astropy.units.Quantity
        The quantity.

    Raises
    ------
    ValueError
        If `value` cannot be read as a quantity.
    """
    u = _astropy_units()
    value = re.sub(r"\bTd\b", "townsend", value)
    try:
        return u.Quantity(value)
    except (TypeError, ValueError):
        pass
    # astropy reads flat lists only; a nested one is read as a literal
    match = re.fullmatch(r"\s*(\[.*\])\s*(.*?)\s*", value)
    try:
        if match is None:
            raise ValueError
        return np.array(ast.literal_eval(match[1]), dtype=float) * u.Unit(match[2])
    except (TypeError, ValueError, SyntaxError) as error:
        raise ValueError(f"cannot read {value!r} as a quantity") from error


def _magnitude(value: Any, unit: str, name: str) -> Any:
    """Return the numbers of a Quantity in ``unit`` (a dimensionless one as it is)."""
    u = _astropy_units()
    if value.unit == u.dimensionless_unscaled:
        return value.value
    try:
        return value.to_value(unit, equivalencies=u.temperature_energy())
    except u.UnitConversionError as error:
        wanted = f"in units of {unit}" if unit else "a plain number"
        raise ValueError(f"{name} must be {wanted}, got {value}") from error


def _check_not_a_unit_mapping(value: Mapping, name: str) -> None:
    """Reject the old ``{value: ..., unit: ...}`` form of a quantity."""
    if "unit" in value:
        raise ValueError(
            f"{name}: write a quantity as a string such as '2.5 mm', not {dict(value)}"
        )


def _unit_as_quantity(value: Any) -> Any:
    """Return a bare astropy unit (``u.keV``) as one of it; anything else as it is."""
    units = sys.modules.get("astropy.units")
    if units is not None and isinstance(value, units.UnitBase):
        return 1.0 * value
    return value


def to_unit(value: Any, unit: str, name: str = "value") -> Any:
    """Return ``value`` as plain numbers in ``unit``.

    A Quantity, or a string that parses as one, is converted (a dimensionless
    one is a number in ``unit``, as YAML reads ``1e-10`` as a string); a number
    is taken as already in ``unit``. Sequences and arrays become tuples, and
    mappings keep their keys. ``None`` stays ``None``.

    Parameters
    ----------
    value : float, Quantity, str, sequence, mapping or None
        The value to convert.
    unit : str
        The unit of the result.
    name : str, optional
        What the errors call the value.

    Returns
    -------
    float, complex, tuple, dict or None
        The numbers in `unit`.

    Raises
    ------
    ValueError
        If the value has another dimension, cannot be read or is a bool.
    TypeError
        If the value is not a number or a quantity.

    Examples
    --------
    >>> to_unit("2.5 km", "m"), to_unit([1, 2], "m")
    (2500.0, (1.0, 2.0))
    """
    if type(value) is float or value is None:
        return value
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number or a quantity, got {value!r}")
    if isinstance(value, str):
        value = parse_quantity(value)
    value = _unit_as_quantity(value)
    if is_quantity(value):
        value = _magnitude(value, unit, name)
    if isinstance(value, Mapping):
        _check_not_a_unit_mapping(value, name)
        return {
            key: to_unit(item, unit, f"{name}[{key!r}]") for key, item in value.items()
        }
    if not isinstance(value, np.ndarray) and hasattr(value, "__cuda_array_interface__"):
        value = value.get()  # a CuPy array: its values on the host
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return to_unit(value[()], unit, name)
        return tuple(to_unit(item, unit, name) for item in value)
    if isinstance(value, (list, tuple)):
        return tuple(to_unit(item, unit, name) for item in value)
    if isinstance(value, (complex, np.complexfloating)):
        return complex(value)
    if isinstance(value, (int, float, np.number)):
        try:
            return float(value)
        except OverflowError as error:  # an integer beyond the floats
            raise ValueError(f"{name} is out of range: {error}") from error
    raise TypeError(f"{name} must be a number or a quantity, got {value!r}")


def _has_quantities(value: Any) -> bool:
    """Return whether a (nested) list holds a string or a Quantity anywhere."""
    if isinstance(value, str) or is_quantity(value):
        return True
    return isinstance(value, (list, tuple)) and any(_has_quantities(v) for v in value)


def to_array(value: Any, unit: str, name: str = "value") -> Any:
    """Return ``value`` in ``unit``, keeping arrays as arrays.

    For arguments that may be arrays (a profile, a field): a Quantity or a
    string is converted to a float or a NumPy array, a (nested) list with
    quantities or strings in it to a NumPy array, a mapping value by value,
    and anything else, a number or an array of any backend (NumPy, CuPy), is
    returned unchanged.

    Parameters
    ----------
    value : float, array, Quantity, str, sequence or mapping
        The value to convert.
    unit : str
        The unit of the result.
    name : str, optional
        What the errors call the value.

    Returns
    -------
    float, array or dict
        The value in `unit`.

    Raises
    ------
    ValueError
        If a quantity has another dimension or cannot be read.
    """
    if isinstance(value, str):
        value = parse_quantity(value)
    value = _unit_as_quantity(value)
    if is_quantity(value):
        magnitude = _magnitude(value, unit, name)
        if np.ndim(magnitude) == 0:
            return (
                complex(magnitude) if np.iscomplexobj(magnitude) else float(magnitude)
            )
        return np.asarray(magnitude)
    if isinstance(value, Mapping):
        _check_not_a_unit_mapping(value, name)
        return {
            key: to_array(item, unit, f"{name}[{key!r}]") for key, item in value.items()
        }
    if isinstance(value, (list, tuple)) and _has_quantities(value):
        return np.asarray(to_unit(value, unit, name), dtype=float)
    return value


def rate_to_si(value: Any, name: str = "rate") -> float | None:
    """Return a particle rate in SI units.

    A rate of particles per second per metre of every axis a source does not
    span has the unit ``1/s``, ``1/(m s)`` or ``1/(m2 s)``, depending on the
    grid; a Quantity or a string of any of them is converted to SI.

    Parameters
    ----------
    value : float, Quantity, str or None
        The rate; a number is already in SI units.
    name : str, optional
        What the errors call the value.

    Returns
    -------
    float or None
        The rate in SI units, ``None`` for ``None``.

    Raises
    ------
    ValueError
        If `value` is not a rate of particles.
    """
    if value is None:
        return None
    if isinstance(value, str):
        value = parse_quantity(value)
    if is_quantity(value):
        u = _astropy_units()
        per_second = (value * u.s).si
        if per_second.unit not in (u.one, u.m**-1, u.m**-2):
            raise ValueError(
                f"{name} must be particles per second (per m or m^2), got {value}"
            )
        return float(per_second.value)
    return float(value)


@functools.cache
def _unit_fields(cls: Any) -> tuple[tuple[str, str, Any], ...]:
    """Return the name, unit and converter of each field of ``cls`` with a unit."""
    return tuple(
        (
            entry.name,
            entry.metadata["unit"],
            to_array if entry.metadata.get("array") else to_unit,
        )
        for entry in dataclasses.fields(cls)
        if "unit" in entry.metadata
    )


def convert_units(obj: Any) -> None:
    """Convert every field of the dataclass ``obj`` that declares a unit.

    The fields declared with :func:`unit_field` or :func:`unit_metadata`; an
    array field (``array=True``) goes through :func:`to_array`, the others
    through :func:`to_unit`. Works on frozen dataclasses too.

    Parameters
    ----------
    obj : dataclass instance
        The object, changed in place.

    Raises
    ------
    ValueError
        If a value has another dimension than its field.
    TypeError
        If a value is not a number or a quantity.
    """
    for name, unit, convert in _unit_fields(type(obj)):
        value = getattr(obj, name)
        # the common case, a number already in its unit, costs one type check
        if type(value) is not float:
            object.__setattr__(obj, name, convert(value, unit, name))


def _number(value: float) -> str:
    """Return the shortest text that reads back as exactly ``value``."""
    value = float(value)
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    short = format(value, ".15g")
    return short if float(short) == value else repr(value)


def with_unit(value: Any, unit: str) -> Any:
    """Return the configuration-file form of ``value`` in ``unit``.

    A number becomes a string such as ``"1e-10 s"``; a sequence a list of them
    (YAML reads ``[5 mm, 3 mm]``, not ``[5, 3] mm``). ``None`` stays ``None``.

    Parameters
    ----------
    value : float, sequence, mapping or None
        The numbers, already in `unit`.
    unit : str
        The unit to write.

    Returns
    -------
    str, list, dict or None
        The text of each number with its unit.

    Examples
    --------
    >>> with_unit(1e-10, "s"), with_unit((0.5, 1.0), "m")
    ('1e-10 s', ['0.5 m', '1 m'])
    """
    if value is None:
        return None
    if isinstance(value, Mapping):
        return {key: with_unit(item, unit) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [with_unit(item, unit) for item in value]
    return f"{_number(value)} {unit}".rstrip()


def with_unit_exact(value: Any, unit: str, stored_unit: str) -> Any:
    """Return ``value`` (in ``stored_unit``) written in ``unit``, reading back exactly.

    A temperature stored in J and written in eV goes through a division and, when read, a
    multiplication, which can move it by an ulp; this writes the nearest number in ``unit``
    that reads back as ``value`` (the shortest of those near it), or ``value`` in
    ``stored_unit`` when there is none. A
    sequence gives a list, ``None`` stays ``None``.

    Parameters
    ----------
    value : float, sequence or None
        The numbers, in `stored_unit`.
    unit : str
        The unit to write.
    stored_unit : str
        The unit the value is kept in.

    Returns
    -------
    str, list or None
        The text of each number with its unit.
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return [with_unit_exact(item, unit, stored_unit) for item in value]
    value = float(value)
    if value == 0.0 or not math.isfinite(value):
        return with_unit(value, unit)
    guess = value / float(to_unit(f"1 {unit}", stored_unit))
    candidates = [guess]
    for direction in (math.inf, -math.inf):
        step = guess
        for _ in range(4):
            step = math.nextafter(step, direction)
            candidates.append(step)
    exact = [
        text
        for text in (with_unit(candidate, unit) for candidate in candidates)
        if to_unit(text, stored_unit) == value
    ]
    if exact:
        return min(exact, key=len)  # "0.03 eV", not "0.029999999999999995 eV"
    return with_unit(value, stored_unit)  # no number in unit reads back exactly


def describe(value: Any, unit: str) -> str:
    """Return ``value`` in ``unit`` for printing, e.g. ``1e-10 s``.

    Parameters
    ----------
    value : float, sequence or None
        The numbers, already in `unit`.
    unit : str
        The unit to print.

    Returns
    -------
    str
        The text, ``"None"`` for ``None``.
    """
    if value is None:
        return "None"
    if isinstance(value, (list, tuple, np.ndarray)):
        return "[" + ", ".join(_number(v) for v in np.ravel(value)) + f"] {unit}"
    return f"{_number(value)} {unit}"


def _plain(value: Any) -> Any:
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    return value


def dataclass_to_dict(obj: Any) -> dict[str, Any]:
    """Return the configuration-file form of a flat dataclass.

    Fields with a unit are written with :func:`with_unit`, tuples as lists;
    the class reads it back with ``cls(**params)``.

    Parameters
    ----------
    obj : dataclass instance
        The object to write.

    Returns
    -------
    dict
        One entry per field.
    """
    params = {}
    for entry in dataclasses.fields(obj):
        value = getattr(obj, entry.name)
        unit = entry.metadata.get("unit")
        params[entry.name] = _plain(value) if unit is None else with_unit(value, unit)
    return params
