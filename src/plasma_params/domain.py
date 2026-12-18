"""The simulation box: number of axes, bounds and coordinates.

The resolution (grid points, cells, tree levels) belongs to each code, which extends `Domain`::

    @dataclass
    class Grid(Domain):
        num_gridpoints: int = 64
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from plasma_params.base import Params
from plasma_params.units import unit_field

AXIS_NAMES = ("x", "y", "z")
COORDINATES = ("cartesian", "cylindrical")


def per_axis(value: Any, ndim: int, name: str) -> tuple[Any, ...]:
    """Return ``value`` as one entry per axis; a scalar applies to every axis."""
    if isinstance(value, (str, bytes, dict)) or not isinstance(value, Iterable):
        return (value,) * ndim
    values = tuple(value)
    if len(values) != ndim:
        raise ValueError(f"{name} needs {ndim} values, one per axis, got {len(values)}")
    return values


@dataclass
class Domain(Params):
    """A box of ``ndim`` (1, 2 or 3) axes from ``lower_bound`` to ``upper_bound`` [m].

    A scalar bound applies to every axis; bounds are lengths (metres, a Quantity or a string
    such as ``"5 mm"``) and are stored as one float per axis. ``coordinates`` is
    ``"cartesian"`` (x, y, z) or ``"cylindrical"`` (the first axis is r)::

        Domain(ndim=2, upper_bound=["5 cm", "2 cm"])
    """

    ndim: int = 1
    lower_bound: Any = unit_field("m", 0.0)
    upper_bound: Any = unit_field("m", 1.0)
    coordinates: str = "cartesian"

    def normalize(self) -> None:
        """Store the bounds as one float per axis."""
        if isinstance(self.ndim, bool) or int(self.ndim) != self.ndim:
            raise ValueError(f"ndim must be an integer, got {self.ndim!r}")
        self._set("ndim", int(self.ndim))
        if self.ndim not in (1, 2, 3):
            raise ValueError(f"ndim must be 1, 2 or 3, got {self.ndim}")
        for name in ("lower_bound", "upper_bound"):
            bounds = per_axis(getattr(self, name), self.ndim, name)
            self._set(name, tuple(float(b) for b in bounds))

    def validate(self) -> None:
        """Check the bounds and the coordinates."""
        if any(
            hi <= lo for lo, hi in zip(self.lower_bound, self.upper_bound, strict=True)
        ):
            raise ValueError(
                f"upper_bound {self.upper_bound} must exceed lower_bound "
                f"{self.lower_bound} on every axis"
            )
        if self.coordinates not in COORDINATES:
            raise ValueError(
                f"coordinates are one of {COORDINATES}, got {self.coordinates!r}"
            )
        if self.coordinates == "cylindrical" and self.lower_bound[0] < 0.0:
            raise ValueError("the radius of a cylindrical domain starts at r >= 0")

    @property
    def axes(self) -> tuple[str, ...]:
        """Return the names of the axes, ``("x", "y")`` in 2D."""
        return AXIS_NAMES[: self.ndim]

    @property
    def lengths(self) -> tuple[float, ...]:
        """Return the length of the box along each axis [m]."""
        return tuple(
            hi - lo for lo, hi in zip(self.lower_bound, self.upper_bound, strict=True)
        )

    @property
    def volume(self) -> float:
        """Return the product of the lengths [m^ndim] (Cartesian measure)."""
        volume = 1.0
        for length in self.lengths:
            volume *= length
        return volume

    def contains(self, point: Iterable[float]) -> bool:
        """Return whether ``point`` [m] (one coordinate per axis) is inside, faces included."""
        coords = per_axis(point, self.ndim, "point")
        return all(
            lo <= c <= hi
            for lo, c, hi in zip(
                self.lower_bound, coords, self.upper_bound, strict=True
            )
        )
