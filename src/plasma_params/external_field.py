"""The external fields of a run: a magnetic and an electric field it does not solve for.

::

    ExternalField(magnetic={"z": "20 mT"})                          # uniform
    ExternalField(magnetic={"x": "0.01 * exp(-(y**2) / 1e-4)"})     # an expression, in T and m
    ExternalField(magnetic=MagneticField(z=f))                      # def f(x, y, z), in T and m
    ExternalField(magnetic={"file": "magnets.nc"})                  # a field map
    ExternalField(magnetic={"z": "20 mT"}, electric={"x": "1 kV/m"})

Each field is given either by its components ``x``, ``y``, ``z`` or by ``file``, the path of a
field map in the layout of ``plasma_data.field_map``. The path is held as it is written: this
package neither opens nor evaluates a map, the code that runs the case does.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from plasma_params.base import Params
from plasma_params.boundary.values import (
    FUNC_SCHEMA,
    SpaceFunction,
    evaluate_value,
    number_or_function,
    value_to_dict,
)

if TYPE_CHECKING:
    from plasma_params.boundary import FieldBCs
    from plasma_params.domain import UniformGrid

COMPONENTS = ("x", "y", "z")
#: how a field may be given: numbers only, at least one expression, or the path of a map
EXTERNAL_FIELD_KINDS = ("uniform", "expression", "file")
#: the nodes on which `VectorField.max_magnitude` evaluates an expression at a time
_BLOCK_NODES = 2**20


@dataclass(frozen=True)
class VectorField(Params):
    """A field given by its components ``x``, ``y``, ``z`` or by the ``file`` of a field map.

    Parameters
    ----------
    x : float, quantity, str, function or SpaceFunction, optional
        The component along x: a number in `unit`, a quantity such as ``"20 mT"``, an
        expression of x, y, z [m] and t [s], or a function such as ``def f(x, y, z)``.
        An omitted component is zero.
    y : float, quantity, str, function or SpaceFunction, optional
        The component along y.
    z : float, quantity, str, function or SpaceFunction, optional
        The component along z.
    file : str or Path, optional
        The path of a field map, in place of the components.
    """

    #: the unit of the components
    unit: ClassVar[str] = ""

    x: Any = None
    y: Any = None
    z: Any = None
    file: str | None = None

    def normalize(self) -> None:
        """Store the components as numbers or functions, the omitted ones as zero."""
        who = self.group_name()
        given = [name for name in COMPONENTS if getattr(self, name) is not None]
        if self.file is not None:
            if given:
                raise ValueError(
                    f"{who}: give the components or file, not both, got {given} and file"
                )
            if not isinstance(self.file, (str, Path)) or not str(self.file):
                raise ValueError(
                    f"{who}.file is the path of a field map, got {self.file!r}"
                )
            self._set("file", str(self.file))
            return
        if not given:
            raise ValueError(f"{who}: give at least one of x, y, z, or file")
        for name in COMPONENTS:
            value = getattr(self, name)
            self._set(
                name,
                0.0
                if value is None
                else number_or_function(value, self.unit, f"{who}.{name}"),
            )

    @property
    def components(self) -> tuple[Any, Any, Any]:
        """Return the components x, y, z: numbers in `unit` or functions (`None` for a file)."""
        return (self.x, self.y, self.z)

    @property
    def functions(self) -> dict[str, SpaceFunction]:
        """Return the components given as expressions, by name."""
        return {
            name: value
            for name, value in zip(COMPONENTS, self.components, strict=True)
            if isinstance(value, SpaceFunction)
        }

    @property
    def kind(self) -> str:
        """Return how the field is given: ``uniform``, ``expression`` or ``file``."""
        if self.file is not None:
            return "file"
        return "expression" if self.functions else "uniform"

    @property
    def is_time_dependent(self) -> bool:
        """Return whether a component uses ``t`` (a map, which is not read, counts as static)."""
        return any(f.is_time_dependent for f in self.functions.values())

    def _max_on_nodes(self, grid: UniformGrid, field_bcs: FieldBCs | None) -> float:
        """Return the largest magnitude on the nodes of ``grid``, nan if one is not finite."""
        used = {name for f in self.functions.values() for name in f.coordinates}
        nodes = [
            positions
            for name, positions in zip(
                grid.axes, grid.node_positions(field_bcs), strict=True
            )
            if name in used
        ]
        names = [name for name in grid.axes if name in used]
        # blocks along the first axis, so that a large 3D grid does not fill the memory
        rest = math.prod(len(positions) for positions in nodes[1:])
        step = max(1, _BLOCK_NODES // rest)
        largest = 0.0
        for start in range(0, len(nodes[0]) if nodes else 1, step):
            block = [nodes[0][start : start + step], *nodes[1:]] if nodes else []
            mesh = np.meshgrid(*block, indexing="ij", sparse=True)
            points = dict(zip(names, mesh, strict=True))
            try:
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    # a complex value would lose its imaginary part with only a warning
                    warnings.simplefilter("error", np.exceptions.ComplexWarning)
                    bx, by, bz = (
                        evaluate_value(value, **points) for value in self.components
                    )
                    magnitude = float(np.max(np.hypot(np.hypot(bx, by), bz)))
            except Exception:  # whatever the user's function raises, |B| is not known
                return math.nan
            if not math.isfinite(magnitude):
                return math.nan
            largest = max(largest, magnitude)
        return largest

    def max_magnitude(
        self, domain: Any = None, field_bcs: FieldBCs | None = None
    ) -> float:
        """Return the largest magnitude of the field [`unit`], or nan when it is not known here.

        A uniform field has one magnitude. A static expression is evaluated on the nodes
        of the grid.

        Parameters
        ----------
        domain : Domain, optional
            The domain; an expression needs a `UniformGrid`.
        field_bcs : FieldBCs, optional
            The field conditions, whose periodic axes are periodic axes of the grid.

        Returns
        -------
        float
            The magnitude; nan for a file, a time-dependent expression, an expression
            without a grid, and one that raises or is not a finite real number on a
            node.
        """
        from plasma_params.domain import UniformGrid

        if self.kind == "uniform":
            magnitude = math.hypot(*self.components)
            return magnitude if math.isfinite(magnitude) else math.nan
        if (
            self.kind == "file"
            or self.is_time_dependent
            or not isinstance(domain, UniformGrid)
        ):
            return math.nan
        return self._max_on_nodes(domain, field_bcs)

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration-file form: the file, or all three components."""
        if self.file is not None:
            return {"file": self.file}
        return {
            name: value_to_dict(value, self.unit)
            for name, value in zip(COMPONENTS, self.components, strict=True)
        }

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form: components, or a file."""
        from plasma_params.schema import QUANTITY

        component = {
            "anyOf": [
                *QUANTITY["anyOf"],
                {
                    "type": "object",
                    "properties": {"func": FUNC_SCHEMA},
                    "required": ["func"],
                    "additionalProperties": False,
                },
            ],
            "x-unit": cls.unit,
        }
        return {
            "title": cls.__name__,
            "description": f"Components x, y, z [{cls.unit}] or the file of a field map.",
            "oneOf": [
                {
                    "type": "object",
                    "properties": dict.fromkeys(COMPONENTS, component),
                    "minProperties": 1,
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {"file": {"type": "string", "minLength": 1}},
                    "required": ["file"],
                    "additionalProperties": False,
                },
            ],
        }


@dataclass(frozen=True)
class MagneticField(VectorField):
    """An external magnetic field [T]: components ``x``, ``y``, ``z``, or a ``file``.

    Parameters
    ----------
    x : float, quantity, str, function or SpaceFunction, optional
        The component along x: a number in `unit`, a quantity such as ``"20 mT"``, an
        expression of x, y, z [m] and t [s], or a function such as ``def f(x, y, z)``.
        An omitted component is zero.
    y : float, quantity, str, function or SpaceFunction, optional
        The component along y.
    z : float, quantity, str, function or SpaceFunction, optional
        The component along z.
    file : str or Path, optional
        The path of a field map, in place of the components.
    """

    group: ClassVar[str | None] = "external_field.magnetic"
    unit: ClassVar[str] = "T"


@dataclass(frozen=True)
class ElectricField(VectorField):
    """An external electric field [V/m]: components ``x``, ``y``, ``z``, or a ``file``.

    Parameters
    ----------
    x : float, quantity, str, function or SpaceFunction, optional
        The component along x: a number in `unit`, a quantity such as ``"20 mT"``, an
        expression of x, y, z [m] and t [s], or a function such as ``def f(x, y, z)``.
        An omitted component is zero.
    y : float, quantity, str, function or SpaceFunction, optional
        The component along y.
    z : float, quantity, str, function or SpaceFunction, optional
        The component along z.
    file : str or Path, optional
        The path of a field map, in place of the components.
    """

    group: ClassVar[str | None] = "external_field.electric"
    unit: ClassVar[str] = "V/m"


@dataclass(frozen=True)
class ExternalField(Params):
    """The fields imposed on a run from outside: ``magnetic`` [T] and ``electric`` [V/m].

    Parameters
    ----------
    magnetic : MagneticField or dict, optional
        The magnetic field [T]: its components ``x``, ``y``, ``z`` or the ``file`` of a
        field map.
    electric : ElectricField or dict, optional
        The electric field [V/m], given in the same way. At least one of the two is
        needed.
    """

    group: ClassVar[str | None] = "external_field"

    magnetic: MagneticField | None = None
    electric: ElectricField | None = None

    def normalize(self) -> None:
        """Read each field from its mapping."""
        for name, cls in (("magnetic", MagneticField), ("electric", ElectricField)):
            value = getattr(self, name)
            if value is not None and not isinstance(value, (dict, cls)):
                raise ValueError(
                    f"external_field.{name} is a mapping of x, y, z or file, got {value!r}"
                )
            self._set(name, cls.from_value(value))

    def validate(self) -> None:
        """Check that a field is given."""
        if not self.fields:
            raise ValueError("external_field: give magnetic, electric or both")

    @property
    def fields(self) -> dict[str, VectorField]:
        """Return the given fields by name, ``magnetic`` first."""
        fields = {"magnetic": self.magnetic, "electric": self.electric}
        return {name: value for name, value in fields.items() if value is not None}

    def problems(self, axes: tuple[str, ...]) -> list[str]:
        """Return each expression that uses a coordinate the domain ``axes`` do not have.

        Parameters
        ----------
        axes : tuple of str
            The names of the axes of the domain.

        Returns
        -------
        list of str
            One sentence per expression with a missing coordinate.
        """
        return [
            f"external_field.{field_name}.{name} uses {missing}, the domain has {list(axes)}"
            for field_name, value in self.fields.items()
            for name, function in value.functions.items()
            if (missing := [c for c in function.coordinates if c not in axes])
        ]

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration-file form of the given fields."""
        return {name: value.to_dict() for name, value in self.fields.items()}

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form."""
        return {
            "type": "object",
            "title": "ExternalField",
            "description": "The magnetic and electric fields imposed on a run from outside.",
            "properties": {
                "magnetic": MagneticField.json_schema(),
                "electric": ElectricField.json_schema(),
            },
            "minProperties": 1,
            "additionalProperties": False,
        }
