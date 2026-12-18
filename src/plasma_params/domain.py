"""The simulation box: number of axes, bounds and coordinates.

The resolution (grid points, cells, tree levels) belongs to each code, which extends `Domain`::

    @dataclass
    class Grid(Domain):
        num_gridpoints: int = 64
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from plasma_params.base import Params
from plasma_params.units import unit_field

if TYPE_CHECKING:
    from plasma_params.loading import LoadingRegion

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
    ``"cartesian"`` (x, y, z) or ``"cylindrical"`` (which axis is r is the code's convention;
    picnic's is (z, r))::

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

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form, with the allowed ``ndim`` and coordinates."""
        from plasma_params.schema import dataclass_schema

        return dataclass_schema(
            cls,
            {
                "ndim": {"enum": [1, 2, 3], "default": 1},
                "coordinates": {"enum": list(COORDINATES), "default": "cartesian"},
            },
        )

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

    def volume(self, radial_axis: int | None = None) -> float:
        """Return the volume of the box [m^3 for 3D Cartesian, m^ndim otherwise].

        Cartesian: the product of the lengths. Cylindrical: the axis that is the radius is
        the code's convention, so the code gives it as ``radial_axis``; the volume is then
        ``pi (r_hi^2 - r_lo^2)`` times the lengths of the other axes (the full turn about the
        axis).
        """
        if self.coordinates == "cartesian":
            return math.prod(self.lengths)
        if radial_axis is None:
            raise ValueError(
                "the volume of a cylindrical domain needs radial_axis, the axis that is r"
            )
        if isinstance(radial_axis, bool) or radial_axis not in range(self.ndim):
            raise ValueError(
                f"radial_axis is one of 0..{self.ndim - 1}, got {radial_axis!r}"
            )
        r_lo, r_hi = self.lower_bound[radial_axis], self.upper_bound[radial_axis]
        if r_lo < 0.0:
            raise ValueError(
                f"a radius is >= 0, the lower bound of axis {radial_axis} is {r_lo}"
            )
        others = (
            length for axis, length in enumerate(self.lengths) if axis != radial_axis
        )
        return math.pi * (r_hi**2 - r_lo**2) * math.prod(others)

    def check_region(self, region: LoadingRegion) -> None:
        """Raise ``ValueError`` unless ``region`` lies in the box (faces included).

        A region with one bound applies it to every axis; the whole domain always fits.
        """
        if region.is_whole_domain:
            return
        lower = per_axis(
            region.lower_bound[0]
            if len(region.lower_bound) == 1
            else region.lower_bound,
            self.ndim,
            "the region's lower_bound",
        )
        upper = per_axis(
            region.upper_bound[0]
            if len(region.upper_bound) == 1
            else region.upper_bound,
            self.ndim,
            "the region's upper_bound",
        )
        if not (self.contains(lower) and self.contains(upper)):
            raise ValueError(
                f"the region from {lower} to {upper} m leaves the domain from "
                f"{self.lower_bound} to {self.upper_bound} m"
            )

    def contains(self, point: Iterable[float]) -> bool:
        """Return whether ``point`` [m] (one coordinate per axis) is inside, faces included."""
        coords = per_axis(point, self.ndim, "point")
        return all(
            lo <= c <= hi
            for lo, c, hi in zip(
                self.lower_bound, coords, self.upper_bound, strict=True
            )
        )
