"""The base class of a parameter group, and the contract every group follows.

A parameter group is a frozen-or-plain dataclass that

* declares physical fields with :func:`plasma_params.units.unit_field` (or ``unit_metadata``), which
  are converted from Quantities and strings such as ``"0.1 ns"`` when the object is built,
* brings the other fields to their stored form in :meth:`Params.normalize` (a scalar to one
  value per axis, a mapping to its class),
* checks itself in :meth:`Params.validate`,
* round-trips through a plain dictionary (:meth:`Params.to_dict`, :meth:`Params.from_dict`), the form
  of a configuration file.

Subclass it with ``@dataclass`` (``frozen=True`` works)::

    @dataclass(frozen=True)
    class Tree(Params):
        level: int = 3
        size: float = unit_field("m", 1.0)

        def validate(self) -> None:
            if self.level < 0:
                raise ValueError("level must not be negative")
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar, TypeVar

from plasma_params.units import convert_units, dataclass_to_dict

_P = TypeVar("_P", bound="Params")


class Params:
    """Base of a parameter group; subclasses are dataclasses.

    ``__post_init__`` converts the unit fields, then calls :meth:`normalize` and :meth:`validate`; a
    subclass that needs its own ``__post_init__`` calls ``super().__post_init__()``.
    """

    #: the name the group has in a configuration file; defaults to the class name
    group: ClassVar[str | None] = None

    def __post_init__(self) -> None:
        """Convert the unit fields, then validate."""
        convert_units(self)
        self.normalize()
        self.validate()

    def normalize(self) -> None:
        """Bring the fields to their stored form; the default keeps them as given.

        Set fields with :meth:`_set`, which works on frozen dataclasses too.
        """

    def _set(self, name: str, value: Any) -> None:
        """Set the field ``name``, also on a frozen dataclass (for :meth:`normalize`)."""
        object.__setattr__(self, name, value)

    def validate(self) -> None:
        """Raise ``ValueError`` when the values do not make sense; the default accepts all."""

    @classmethod
    def group_name(cls) -> str:
        """Return the name of the group in a configuration file."""
        return cls.group or cls.__name__

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration-file form: unit fields as strings such as ``"1e-10 s"``."""
        if not dataclasses.is_dataclass(self):
            raise TypeError(f"{type(self).__name__} must be a dataclass")
        return dataclass_to_dict(self)

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the JSON Schema of the configuration-file form (`plasma_params.schema`)."""
        from plasma_params.schema import dataclass_schema

        return dataclass_schema(cls)

    @classmethod
    def from_value(cls: type[_P], value: Any) -> _P | None:
        """Return ``value`` as the group, or ``None`` for ``None``.

        A mapping is read with :meth:`from_dict`, an instance is returned as it is.

        Parameters
        ----------
        value : Params, dict or None
            An instance of the group, its mapping, or ``None``.

        Returns
        -------
        Params or None
            The group, or ``None`` for ``None``.

        Raises
        ------
        TypeError
            If `value` is neither an instance nor a mapping.
        ValueError
            If the mapping has an unknown key or a value the group refuses.
        """
        if value is None or isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls.from_dict(value)
        raise TypeError(
            f"{cls.group_name()} is a {cls.__name__} or its mapping, got {value!r}"
        )

    @classmethod
    def from_dict(cls: type[_P], params: dict[str, Any]) -> _P:
        """Build the group from :meth:`to_dict` output; unknown keys raise ``ValueError``.

        Parameters
        ----------
        params : dict
            The configuration-file form, one entry per field.

        Returns
        -------
        Params
            The group, with its units converted and its values checked.

        Raises
        ------
        ValueError
            If `params` has an unknown key or a value the group refuses.
        """
        names = {
            entry.name
            for entry in dataclasses.fields(cls)  # type: ignore[arg-type]
            if entry.init and not entry.name.startswith("_")
        }
        unknown = sorted(set(params) - names)
        if unknown:
            raise ValueError(
                f"{cls.group_name()}: unknown parameter(s) {unknown}; known: {sorted(names)}"
            )
        return cls(**params)
