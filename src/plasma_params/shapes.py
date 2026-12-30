"""The geometry of the objects inside the domain, in the coordinates of the domain.

::

    Circle(midpoint=["5 mm", "5 mm"], radius="1 mm")
    Rectangle(midpoint=["5 mm", "9 mm"], side_lengths=["4 mm", "1 mm"])

A mapping names its shape by ``type``::

    type: circle
    midpoint: [5 mm, 5 mm]
    radius: 1 mm

The parameters are those of the shapes of simgeometry. Nothing is built here: the code that runs
the case makes the solid.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from plasma_params.base import Params
from plasma_params.units import convert_units, unit_metadata, with_unit


def _length() -> Any:
    """Return a required field in metres."""
    return field(metadata=unit_metadata("m"))


def _angle() -> Any:
    """Return a required field in degrees."""
    return field(metadata=unit_metadata("deg"))


class Shape(Params):
    """Base of the shapes; ``type`` selects one in a mapping.

    Attributes
    ----------
    kind : str
        The ``type`` of the shape in the file form.
    """

    kind: ClassVar[str] = ""
    _axes: ClassVar[int] = 0

    @property
    def ndim(self) -> int:
        """Return the number of axes of the domain the shape fits in."""
        return self._axes

    def __post_init__(self) -> None:
        """Convert the lengths, with the shape named in an error, then check it."""
        try:
            convert_units(self)
            super().__post_init__()
        except (TypeError, ValueError) as error:
            raise ValueError(f"{self.kind}: {error}") from error

    def _check_point(self, name: str, size: int) -> None:
        """Raise unless the field ``name`` is a point of ``size`` finite numbers."""
        value = getattr(self, name)
        if (
            not isinstance(value, tuple)
            or len(value) != size
            or not all(isinstance(v, float) and math.isfinite(v) for v in value)
        ):
            raise ValueError(f"{name} has {size} finite number(s), got {value!r}")

    def _check_sides(self, name: str, size: int) -> None:
        """Raise unless the field ``name`` has ``size`` lengths > 0."""
        self._check_point(name, size)
        if min(getattr(self, name)) <= 0.0:
            raise ValueError(f"{name} must be > 0, got {getattr(self, name)!r}")

    def _check_number(self, name: str, *, positive: bool = False) -> None:
        """Raise unless the field ``name`` is one finite number, > 0 with ``positive``."""
        value = getattr(self, name)
        if not isinstance(value, float) or not math.isfinite(value):
            raise ValueError(f"{name} is one finite number, got {value!r}")
        if positive and value <= 0.0:
            raise ValueError(f"{name} must be > 0, got {value!r}")

    def _check_vertices(self, count: int, *, exactly: bool = False) -> None:
        """Raise unless the ``vertices`` are at least (or exactly) ``count`` points in 2D."""
        value: Any = getattr(self, "vertices")  # noqa: B009 - not every shape has them
        pairs = isinstance(value, tuple) and all(
            isinstance(point, tuple)
            and len(point) == 2
            and all(isinstance(v, float) and math.isfinite(v) for v in point)
            for point in value
        )
        if not pairs or len(value) < count or (exactly and len(value) != count):
            raise ValueError(
                f"vertices are {'' if exactly else 'at least '}{count} points of 2 finite "
                f"numbers, got {value!r}"
            )

    def _check_axis(self, known: str) -> None:
        """Raise unless ``axis`` is the name of one of the axes ``known``."""
        axis = getattr(self, "axis", None)
        if not isinstance(axis, str) or len(axis) != 1 or axis not in known:
            raise ValueError(f"axis is one of {list(known)}, got {axis!r}")

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration-file form: the ``type``, then the parameters."""
        params: dict[str, Any] = {"type": self.kind}
        for entry in dataclasses.fields(self):  # type: ignore[arg-type]
            value = getattr(self, entry.name)
            if value is None or value is False:
                continue
            unit = entry.metadata.get("unit")
            params[entry.name] = value if unit is None else with_unit(value, unit)
        return params

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> Shape:
        """Read the form of :meth:`to_dict`; ``type`` selects the shape.

        Parameters
        ----------
        params : dict
            The configuration-file form.

        Returns
        -------
        Shape
            One of the shapes.

        Raises
        ------
        ValueError
            If the type or a key is unknown, a parameter is missing or a value is refused.
        """
        data = dict(params)
        kind = data.pop("type", cls.kind or None)
        if not isinstance(kind, str) or kind not in SHAPES:
            raise ValueError(
                f"a shape has a type, one of {list(SHAPE_TYPES)}, got {kind!r}"
            )
        shape: Any = SHAPES[kind]
        if cls is not Shape and shape is not cls:
            raise ValueError(f"a {cls.kind} has type {cls.kind!r}, got {kind!r}")
        entries = dataclasses.fields(shape)
        names = [entry.name for entry in entries]
        unknown = sorted(str(key) for key in set(data) - set(names))
        if unknown:
            raise ValueError(f"{kind}: unknown parameter(s) {unknown}; known: {names}")
        missing = [
            entry.name
            for entry in entries
            if entry.default is dataclasses.MISSING and entry.name not in data
        ]
        if missing:
            raise ValueError(f"{kind}: missing parameter(s) {missing}")
        return shape(**data)

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form, of any shape for `Shape` itself."""
        from plasma_params.schema import QUANTITY, dataclass_schema

        if cls is Shape:
            # the type picks the schema, so that a mistake is reported for that shape only
            return {
                "type": "object",
                "properties": {"type": {"enum": list(SHAPE_TYPES)}},
                "required": ["type"],
                "allOf": [
                    {
                        "if": {
                            "properties": {"type": {"const": kind}},
                            "required": ["type"],
                        },
                        "then": shape.json_schema(),
                    }
                    for kind, shape in SHAPES.items()
                ],
            }
        point = {"type": "array", "items": QUANTITY}
        values = {"anyOf": [*QUANTITY["anyOf"], point], "x-unit": "m"}
        vertices = {
            "anyOf": [{"type": "string"}, {"type": "array", "items": point}],
            "x-unit": "m",
        }
        points = (
            "midpoint",
            "side_lengths",
            "center_coords",
            "lower_bound",
            "upper_bound",
        )
        overrides = dict.fromkeys(points, values) | {"vertices": vertices}
        if cls is EmitterTip:
            overrides |= {
                "base": values,
                "apex": values,
                "axis": {"enum": ["x", "y"]},
            }
        elif "axis" in {entry.name for entry in dataclasses.fields(cls)}:  # type: ignore[arg-type]
            overrides["axis"] = {
                "enum": list("xy" if cls is Aperture2D else "xyz"),
            }
        schema = dataclass_schema(cls, overrides)
        for entry in schema["properties"].values():
            if entry.get("default", 0) is None:
                del entry["default"]  # None is "not given"
        schema["properties"] = {"type": {"const": cls.kind}, **schema["properties"]}
        schema["required"] = ["type", *schema.get("required", [])]
        return schema


@dataclass(frozen=True)
class Line(Shape):
    """An interval of a 1D domain.

    Parameters
    ----------
    midpoint : quantity or sequence
        Its middle [m].
    side_lengths : quantity or sequence
        Its length [m].
    """

    kind: ClassVar[str] = "line"
    _axes: ClassVar[int] = 1

    midpoint: Any = _length()
    side_lengths: Any = _length()

    def normalize(self) -> None:
        """Store a single number as one value per axis."""
        for name in ("midpoint", "side_lengths"):
            if isinstance(getattr(self, name), float):
                self._set(name, (getattr(self, name),))

    def validate(self) -> None:
        """Check the numbers."""
        self._check_point("midpoint", 1)
        self._check_sides("side_lengths", 1)


@dataclass(frozen=True)
class Rectangle(Shape):
    """A rectangle along the axes of a 2D domain.

    Parameters
    ----------
    midpoint : sequence
        Its middle [m].
    side_lengths : sequence
        Its length along each axis [m].
    """

    kind: ClassVar[str] = "rectangle"
    _axes: ClassVar[int] = 2

    midpoint: tuple[float, ...] = _length()
    side_lengths: tuple[float, ...] = _length()

    def validate(self) -> None:
        """Check the numbers."""
        self._check_point("midpoint", 2)
        self._check_sides("side_lengths", 2)


@dataclass(frozen=True)
class Circle(Shape):
    """A disc in a 2D domain; in a cylindrical one a ring, or a sphere on the axis.

    Parameters
    ----------
    midpoint : sequence
        Its middle [m].
    radius : float or quantity
        Its radius [m].
    """

    kind: ClassVar[str] = "circle"
    _axes: ClassVar[int] = 2

    midpoint: tuple[float, ...] = _length()
    radius: float = _length()

    def validate(self) -> None:
        """Check the numbers."""
        self._check_point("midpoint", 2)
        self._check_number("radius", positive=True)


def _area(vertices: Sequence[Sequence[float]]) -> float:
    """Return the area inside a loop of points, relative to that of the box around it."""
    (x0, y0), xs, ys = vertices[0], *zip(*vertices, strict=True)
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    if width == 0.0 or height == 0.0:
        return 0.0
    u = [(x - x0) / width for x in xs]
    v = [(y - y0) / height for y in ys]
    return abs(sum(u[i - 1] * v[i] - u[i] * v[i - 1] for i in range(len(u)))) / 2


@dataclass(frozen=True)
class Triangle(Shape):
    """A triangle in a 2D domain.

    Parameters
    ----------
    vertices : sequence of points
        Its three corners [m], in either order.
    """

    kind: ClassVar[str] = "triangle"
    _axes: ClassVar[int] = 2

    vertices: tuple[tuple[float, ...], ...] = _length()

    def validate(self) -> None:
        """Check the corners, which must not be on one line."""
        self._check_vertices(3, exactly=True)
        if _area(self.vertices) < 1e-12:
            raise ValueError(f"the vertices are on one line, got {self.vertices!r}")


@dataclass(frozen=True)
class Polygon(Shape):
    """A polygon in a 2D domain.

    Parameters
    ----------
    vertices : sequence of points
        Its corners [m], in order around it, the first one not repeated.
    """

    kind: ClassVar[str] = "polygon"
    _axes: ClassVar[int] = 2

    vertices: tuple[tuple[float, ...], ...] = _length()

    def validate(self) -> None:
        """Check the corners, which must enclose an area."""
        self._check_vertices(3)
        if self.vertices[0] == self.vertices[-1]:
            raise ValueError("the first vertex is repeated at the end, leave it out")
        if _area(self.vertices) < 1e-12:
            raise ValueError(f"the vertices enclose no area, got {self.vertices!r}")


def _check_flag(name: str, value: Any) -> None:
    """Raise unless ``value`` is a bool."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} is true or false, got {value!r}")


@dataclass(frozen=True)
class Cuboid(Shape):
    """A box along the axes of a 3D domain.

    Parameters
    ----------
    midpoint : sequence
        Its middle [m].
    side_lengths : sequence
        Its length along each axis [m].
    inverted : bool, optional
        The solid is all that is outside the box. Default: inside.
    """

    kind: ClassVar[str] = "cuboid"
    _axes: ClassVar[int] = 3

    midpoint: tuple[float, ...] = _length()
    side_lengths: tuple[float, ...] = _length()
    inverted: bool = False

    def validate(self) -> None:
        """Check the numbers."""
        self._check_point("midpoint", 3)
        self._check_sides("side_lengths", 3)
        _check_flag("inverted", self.inverted)


@dataclass(frozen=True)
class Sphere(Shape):
    """A ball in a 3D domain.

    Parameters
    ----------
    midpoint : sequence
        Its middle [m].
    radius : float or quantity
        Its radius [m].
    inverted : bool, optional
        The solid is all that is outside the ball. Default: inside.
    """

    kind: ClassVar[str] = "sphere"
    _axes: ClassVar[int] = 3

    midpoint: tuple[float, ...] = _length()
    radius: float = _length()
    inverted: bool = False

    def validate(self) -> None:
        """Check the numbers."""
        self._check_point("midpoint", 3)
        self._check_number("radius", positive=True)
        _check_flag("inverted", self.inverted)


@dataclass(frozen=True)
class Aperture2D(Shape):
    """Two plates with an opening between them, mirror images about a centre line, in 2D.

    Parameters
    ----------
    axis : str
        The axis through the opening, ``"x"`` or ``"y"``.
    position : float or quantity
        The centre line: the coordinate across `axis` [m].
    vertices : sequence of points
        The section of one plate [m], in order around it: the coordinate along `axis` and
        the distance from the centre line.
    """

    kind: ClassVar[str] = "aperture2d"
    _axes: ClassVar[int] = 2

    axis: str
    position: float = _length()
    vertices: tuple[tuple[float, ...], ...] = _length()

    def validate(self) -> None:
        """Check the axis and the numbers."""
        self._check_axis("xy")
        self._check_number("position")
        self._check_vertices(3)
        if _area(self.vertices) < 1e-12:
            raise ValueError(f"the vertices enclose no area, got {self.vertices!r}")


@dataclass(frozen=True)
class Aperture3D(Shape):
    """A plate with a round opening in a 3D domain.

    Parameters
    ----------
    axis : str
        The axis through the opening, ``"x"``, ``"y"`` or ``"z"``.
    center_coords : sequence
        The middle of the opening: the two coordinates across `axis` [m].
    vertices : sequence of points
        The opening [m]: coordinates along `axis`, rising, each with the radius there.
    lower_bound : sequence
        The lower corner of the plate [m].
    upper_bound : sequence
        The upper corner of the plate [m].
    """

    kind: ClassVar[str] = "aperture3d"
    _axes: ClassVar[int] = 3

    axis: str
    center_coords: tuple[float, ...] = _length()
    vertices: tuple[tuple[float, ...], ...] = _length()
    lower_bound: tuple[float, ...] = _length()
    upper_bound: tuple[float, ...] = _length()

    def validate(self) -> None:
        """Check the axis and the numbers."""
        self._check_axis("xyz")
        self._check_point("center_coords", 2)
        self._check_vertices(2)
        along = [point[0] for point in self.vertices]
        if along != sorted(along) or min(point[1] for point in self.vertices) < 0.0:
            raise ValueError(
                "vertices have rising coordinates along the axis and radii >= 0, got "
                f"{self.vertices!r}"
            )
        for name in ("lower_bound", "upper_bound"):
            self._check_point(name, 3)
        if any(
            high <= low
            for low, high in zip(self.lower_bound, self.upper_bound, strict=True)
        ):
            raise ValueError(
                f"upper_bound {self.upper_bound} must be above lower_bound "
                f"{self.lower_bound}"
            )


@dataclass(frozen=True)
class EmitterTip(Shape):
    """A cone with a rounded (hyperbolic) apex, in 2D or 3D.

    In 2D `base` and `apex` are coordinates along `axis`; in 3D they are points, and there is
    no `axis` or `position`.

    Parameters
    ----------
    base : float, quantity or sequence
        The middle of the base [m].
    apex : float, quantity or sequence
        The tip [m].
    apex_radius : float or quantity
        The radius of curvature at the tip [m].
    half_angle : float or quantity
        The half-angle of the cone [deg], between 0 and 90.
    axis : str, optional
        In 2D, the axis of the cone, ``"x"`` or ``"y"``.
    position : float or quantity, optional
        In 2D, the coordinate across `axis` [m].
    """

    kind: ClassVar[str] = "emitter_tip"

    base: Any = _length()
    apex: Any = _length()
    apex_radius: float = _length()
    half_angle: float = _angle()
    axis: str | None = None
    position: float | None = field(default=None, metadata=unit_metadata("m"))

    @property
    def ndim(self) -> int:
        """Return the number of axes: 2 with an ``axis``, else 3."""
        return 3 if self.axis is None else 2

    def validate(self) -> None:
        """Check that the 2D or the 3D parameters are given, and the numbers."""
        if (self.axis is None) != (self.position is None):
            raise ValueError("give both axis and position in 2D, neither in 3D")
        for name in ("base", "apex"):
            if self.axis is None:
                self._check_point(name, 3)
            else:
                self._check_number(name)
        if self.axis is not None:
            self._check_axis("xy")
            self._check_number("position")
        if self.base == self.apex:
            raise ValueError(f"base and apex must differ, got {self.base!r}")
        self._check_number("apex_radius", positive=True)
        self._check_number("half_angle", positive=True)
        if self.half_angle >= 90.0:
            raise ValueError(f"half_angle must be < 90 deg, got {self.half_angle}")


#: the shapes by their ``type`` in the file form
SHAPES: dict[str, type[Shape]] = {
    shape.kind: shape
    for shape in (
        Line,
        Rectangle,
        Circle,
        Triangle,
        Polygon,
        Aperture2D,
        Cuboid,
        Sphere,
        Aperture3D,
        EmitterTip,
    )
}

#: the types of the shapes
SHAPE_TYPES = tuple(SHAPES)
