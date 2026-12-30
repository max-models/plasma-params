"""Parameter scans: many cases from one, varying parameters in a product or a zip.

::

    scan = Scan(
        case,
        {
            "species.e.temperature": ["2 eV", "4 eV"],
            "species.e.number_density": ["1e15 m^-3", "2e15 m^-3"],
        },
    )
    len(scan)  # 4 cases, the product in parameter order

``Scan`` takes named parameters, each a path as in `Case.replace` and a sequence of values.
By default the cases are the product over the parameters in their order. ``zipped`` groups
parameters whose values advance together (they need equal-length value lists)::

    Scan(
        case,
        {"species.e.temperature": ["2 eV", "4 eV"], "species.e.number_density": [n1, n2]},
        zipped=[["species.e.temperature", "species.e.number_density"]],
    )

The cases are the product of the zipped group with every other parameter; the base case is
not changed and every expanded case is validated like a case read from a file.

``points`` has the values of each case by their paths, and ``sizes`` and ``coords`` the shape of
a result over the scan, in the form that ``xarray.Dataset(coords=scan.coords)`` takes::

    scan.points[1]  # {"species.e.temperature": "2 eV", "species.e.number_density": "2e15 m^-3"}
    scan.sizes  # {"species.e.temperature": 2, "species.e.number_density": 2}
    scan.coords["species.e.temperature"]
    # ("species.e.temperature", array([2., 4.]), {"units": "eV"})
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from typing import Any

import numpy as np

from plasma_params.case import Case, _assign_path, _leave_out_third
from plasma_params.units import is_quantity, parse_quantity, to_unit


def _quantity(value: Any) -> Any:
    """Return a text with a number as a quantity, and any other value as it is."""
    if isinstance(value, str):
        try:
            return parse_quantity(value)
        except ValueError:
            return value
    return value


def _is_number(value: Any) -> bool:
    """Return whether a value is one real number without a unit."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    )


def _label(value: Any) -> str:
    """Return the text of a value that is not a number."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return str(value)
    name = getattr(value, "__name__", None)
    return str(value) if name is None else str(name)


def _coordinate(path: str, values: Sequence[Any]) -> tuple[np.ndarray, dict[str, str]]:
    """Return the values of a parameter as an array, and its attributes.

    Numbers with units are in the unit of the first one. Values that are not all single numbers
    are texts.
    """
    read = [_quantity(value) for value in values]
    with_unit = [value for value in read if is_quantity(value) and value.unit != ""]
    if any(not (_is_number(v) or (is_quantity(v) and v.isscalar)) for v in read):
        return np.array([_label(value) for value in values]), {}
    if not with_unit:
        numbers = [v.value if is_quantity(v) else v for v in read]
        return np.array(numbers), {}
    if len(with_unit) < len(read):
        raise ValueError(
            f"scan parameter {path!r} has values with and without a unit: {list(values)}"
        )
    unit = with_unit[0].unit.to_string()
    numbers = [
        v.value if v.unit == with_unit[0].unit else to_unit(v, unit, path) for v in read
    ]
    return np.array(numbers, dtype=float), {"units": unit}


class Scan(Sequence[Case]):
    """The cases of a parameter scan, a sequence of `Case`.

    The cases are the product over the parameters in their order, with each zipped group
    as one factor. The base case is not changed, and every expanded case is validated. The
    timing follows the rule of `Case.replace`: another time step keeps the end of the run.

    Parameters
    ----------
    case : Case
        The base case.
    parameters : mapping or iterable of (str, sequence), optional
        The values of each parameter, by its path as in `Case.replace`: a mapping or
        ``(path, values)`` pairs (so repeated paths can be refused).
    zipped : iterable of iterable of str, optional
        Groups of parameters whose values are paired, not multiplied; they need
        equal-length value lists.

    Raises
    ------
    ValueError
        If a path is repeated, a value list is empty, the lists of a zipped group differ
        in length, or an expanded case is invalid.
    TypeError
        If the parameters or the groups do not have the form above.
    KeyError
        If a zipped group names an unknown parameter, or a path is not in the case.
    """

    def __init__(
        self,
        case: Case,
        parameters: (
            Mapping[str, Sequence[Any]] | Iterable[tuple[str, Sequence[Any]]]
        ) = (),
        *,
        zipped: Iterable[Iterable[str]] = (),
    ) -> None:
        """Expand the case over the parameters."""
        items: list[tuple[Any, Any]]
        if isinstance(parameters, Mapping):
            items = list(parameters.items())
        else:
            items = []
            for entry in parameters:
                if isinstance(entry, (str, bytes)) or not isinstance(entry, Iterable):
                    raise TypeError(
                        f"scan parameters are (path, values) pairs, got {entry!r}"
                    )
                pair = tuple(entry)
                if len(pair) != 2:
                    raise TypeError(
                        f"scan parameters are (path, values) pairs, got {entry!r}"
                    )
                items.append((pair[0], pair[1]))
        name_values: dict[str, tuple[Any, ...]] = {}
        order: list[str] = []
        for name, values in items:
            if not isinstance(name, str) or not name:
                raise ValueError(
                    f"a scan parameter is a non-empty dotted path, got {name!r}"
                )
            if name in name_values:
                raise ValueError(f"duplicate scan parameter {name!r}")
            if isinstance(values, (str, bytes)):
                raise TypeError(
                    f"scan parameter {name!r} takes a list of values, got {values!r}"
                )
            try:
                expanded_values = tuple(values)
            except TypeError as error:
                raise TypeError(
                    f"scan parameter {name!r} takes a list of values, got {values!r}"
                ) from error
            if not expanded_values:
                raise ValueError(
                    f"scan parameter {name!r} has no values: a scan gives at least one case"
                )
            name_values[name] = expanded_values
            order.append(name)

        zip_groups: list[tuple[str, ...]] = []
        zip_index: dict[str, int] = {}
        for group in zipped:
            if isinstance(group, (str, bytes)) or not isinstance(group, Iterable):
                raise TypeError(
                    "a zip group is a list of parameter names, got "
                    f"{group!r}; pass [['a', 'b']] to zip 'a' and 'b'"
                )
            names = tuple(group)
            if not names:
                raise ValueError("a zip group needs at least one parameter")
            for name in names:
                if not isinstance(name, str):
                    raise TypeError(f"a zip group names scan parameters, got {name!r}")
                if name not in name_values:
                    raise KeyError(
                        f"zip group names unknown scan parameter {name!r}; "
                        f"known: {order}"
                    )
                if name in zip_index:
                    raise ValueError(
                        f"scan parameter {name!r} is in more than one zip group"
                    )
                zip_index[name] = len(zip_groups)
            lengths = {len(name_values[name]) for name in names}
            if len(lengths) > 1:
                detail = ", ".join(
                    f"{name}: {len(name_values[name])}" for name in names
                )
                raise ValueError(f"zipped parameters need equal lengths: {detail}")
            zip_groups.append(names)

        factors: list[tuple[str, ...]] = []
        used: set[str] = set()
        emitted: set[int] = set()
        for name in order:
            if name in used:
                continue
            if name in zip_index:
                group_index = zip_index[name]
                if group_index in emitted:
                    continue
                emitted.add(group_index)
                group = zip_groups[group_index]
                factors.append(group)
                used.update(group)
            else:
                factors.append((name,))
                used.add(name)

        base = case.to_dict()
        cases: list[Case] = []
        points: list[dict[str, Any]] = []
        lengths = [len(name_values[names[0]]) for names in factors]
        for picks in itertools.product(*(range(length) for length in lengths)):
            data = deepcopy(base)
            chosen: dict[str, Any] = {}
            for names, index in zip(factors, picks, strict=True):
                for name in names:
                    value = name_values[name][index]
                    chosen[name] = value
                    _assign_path(data, name, value)
            _leave_out_third(data, chosen)
            try:
                expanded = type(case).from_dict(data)
            except ValueError as error:
                detail = ", ".join(
                    f"{name}={value!r}" for name, value in chosen.items()
                )
                raise ValueError(
                    f"invalid case of the scan ({detail}): {error}"
                ) from error
            except TypeError as error:
                detail = ", ".join(
                    f"{name}={value!r}" for name, value in chosen.items()
                )
                raise TypeError(
                    f"invalid case of the scan ({detail}): {error}"
                ) from error
            cases.append(expanded)
            points.append({name: chosen[name] for name in order})
        self._cases = tuple(cases)
        self._points = tuple(points)
        self._values = name_values
        self._factors = tuple(factors)

    @property
    def cases(self) -> tuple[Case, ...]:
        """Return the expanded cases, in product order."""
        return self._cases

    @property
    def points(self) -> tuple[dict[str, Any], ...]:
        """Return the values of each case by their paths, as they were given."""
        return tuple(dict(point) for point in self._points)

    @property
    def sizes(self) -> dict[str, int]:
        """Return the dimensions of the scan and their lengths; the last one varies fastest.

        A parameter is a dimension with its path as the name. A zipped group is one dimension,
        named as the first of its parameters.
        """
        return {names[0]: len(self._values[names[0]]) for names in self._factors}

    @property
    def coords(self) -> dict[str, tuple[str, np.ndarray, dict[str, str]]]:
        """Return the values of each parameter as ``(dimension, values, attributes)``.

        It is what ``xarray.Dataset(coords=...)`` takes. Values with units are numbers in the unit
        of the first one, which is in the attributes as ``units``. Values that are not all single
        numbers (names, lists, functions) are texts; `points` has them as they were given.

        Raises
        ------
        ValueError
            If only some of the values of a parameter have a unit.
        """
        return {
            name: (names[0], *_coordinate(name, self._values[name]))
            for names in self._factors
            for name in names
        }

    def __getitem__(self, index: int | slice) -> Any:
        """Return the case at ``index``, or a slice of the cases."""
        return self._cases[index]

    def __iter__(self) -> Iterator[Case]:
        """Iterate over the expanded cases in product order."""
        return iter(self._cases)

    def __len__(self) -> int:
        """Return the number of expanded cases."""
        return len(self._cases)
