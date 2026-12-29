"""The simulation box: number of axes, bounds and coordinates, and a uniform grid on it.

`UniformGrid` adds nodes evenly spaced along each axis. Other resolutions (octree levels,
graded axes) belong to each code, which extends `Domain` or `UniformGrid`::

    @dataclass
    class Tree(Domain):
        levels: int = 6
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from plasma_params.base import Params
from plasma_params.units import unit_field

if TYPE_CHECKING:
    from plasma_params.boundary import FieldBCs
    from plasma_params.loading import LoadingRegion

AXIS_NAMES = ("x", "y", "z")
COORDINATES = ("cartesian", "cylindrical")
#: how far a region may leave the domain by rounding, as a fraction of the length
REGION_TOLERANCE = 1e-9


def radial_axis_index(
    ndim: int, radial_axis: int | None, *, what: str = "volume"
) -> int:
    """Return the checked index of the radial axis of a cylindrical domain.

    Parameters
    ----------
    ndim : int
        The number of axes of the domain.
    radial_axis : int or None
        The index of the axis that is r.
    what : str, optional
        What needs the axis, for the message.

    Returns
    -------
    int
        The index.

    Raises
    ------
    ValueError
        If `radial_axis` is ``None`` or not an axis of the domain.
    """
    if radial_axis is None:
        raise ValueError(
            f"the {what} of a cylindrical domain needs radial_axis, the axis that is r"
        )
    if isinstance(radial_axis, bool) or radial_axis not in range(ndim):
        raise ValueError(f"radial_axis is one of 0..{ndim - 1}, got {radial_axis!r}")
    return int(radial_axis)


def per_axis(value: Any, ndim: int, name: str) -> tuple[Any, ...]:
    """Return ``value`` as one entry per axis; a scalar applies to every axis.

    Parameters
    ----------
    value : object
        One value for every axis, or a sequence with one per axis.
    ndim : int
        The number of axes.
    name : str
        What the error calls the value.

    Returns
    -------
    tuple
        The `ndim` entries.

    Raises
    ------
    ValueError
        If a sequence does not have `ndim` entries.
    """
    if isinstance(value, (str, bytes, dict)) or not isinstance(value, Iterable):
        return (value,) * ndim
    values = tuple(value)
    if len(values) != ndim:
        raise ValueError(f"{name} needs {ndim} values, one per axis, got {len(values)}")
    return values


@dataclass
class Domain(Params):
    """A box of ``ndim`` (1, 2 or 3) axes from ``lower_bound`` to ``upper_bound`` [m].

    Example::

        Domain(ndim=2, upper_bound=["5 cm", "2 cm"])

    Parameters
    ----------
    ndim : int, optional
        The number of axes: 1 (the default), 2 or 3.
    lower_bound : float, quantity or sequence, optional
        The lower corner [m], stored as one float per axis; a scalar applies to every
        axis. The default is 0.
    upper_bound : float, quantity or sequence, optional
        The upper corner [m], above `lower_bound` on every axis; a scalar applies to
        every axis. The default is 1.
    coordinates : str, optional
        ``"cartesian"`` (x, y, z; the default) or ``"cylindrical"``. Which axis is r is
        the code's convention; picnic's is (z, r).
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

    def _radii(self, radial_axis: int | None, what: str) -> tuple[int, float, float]:
        """Return the checked radial axis of a cylindrical domain and its two radii [m]."""
        index = radial_axis_index(self.ndim, radial_axis, what=what)
        if self.ndim > 2:
            raise ValueError(
                f"the {what} of a cylindrical domain includes the full turn, so its axes are "
                f"the radius and the length, got {self.ndim} axes"
            )
        r_lo, r_hi = self.lower_bound[index], self.upper_bound[index]
        if r_lo < 0.0:
            raise ValueError(
                f"a radius is >= 0, the lower bound of axis {radial_axis} is {r_lo}"
            )
        return index, r_lo, r_hi

    def volume(self, radial_axis: int | None = None) -> float:
        """Return the volume of the box [m^3 for 3D Cartesian, m^ndim otherwise].

        In a cylindrical domain this is ``pi (r_hi^2 - r_lo^2)`` times the length along
        the axis (the full turn about the axis).

        Parameters
        ----------
        radial_axis : int, optional
            The index of the axis that is the radius, which is the code's convention;
            needed in a cylindrical domain only.

        Returns
        -------
        float
            The volume.

        Raises
        ------
        ValueError
            If a cylindrical domain has no `radial_axis`, a negative radius or a third
            axis, the angle.
        """
        if self.coordinates == "cartesian":
            return math.prod(self.lengths)
        index, r_lo, r_hi = self._radii(radial_axis, "volume")
        others = (length for axis, length in enumerate(self.lengths) if axis != index)
        return math.pi * (r_hi**2 - r_lo**2) * math.prod(others)

    def face_area(self, axis: str, side: str, radial_axis: int | None = None) -> float:
        """Return the area of one face [m^2 for 3D Cartesian, m^(ndim - 1) otherwise].

        Cartesian: the product of the lengths of the other axes (1 in 1D). Cylindrical:
        ``2 pi r`` times the other lengths for a face at a radius, and ``pi (r_hi^2 -
        r_lo^2)`` times the remaining lengths for a face across the axis.

        Parameters
        ----------
        axis : str
            The axis normal to the face, a name of `axes`.
        side : str
            ``"min"`` or ``"max"``.
        radial_axis : int, optional
            The index of the axis that is the radius, as in `volume`.

        Returns
        -------
        float
            The area.

        Raises
        ------
        ValueError
            If the domain has no such face, the face is the axis r = 0, which has no
            area, or `radial_axis` is refused as in `volume`.
        """
        if axis not in self.axes or side not in ("min", "max"):
            raise ValueError(f"no face {axis}/{side}, the domain has {list(self.axes)}")
        normal = self.axes.index(axis)
        others = {i: length for i, length in enumerate(self.lengths) if i != normal}
        if self.coordinates == "cartesian":
            return math.prod(others.values())
        index, r_lo, r_hi = self._radii(radial_axis, "face area")
        if normal == index:
            radius = r_lo if side == "min" else r_hi
            if radius == 0.0:
                raise ValueError(
                    f"face {axis}/{side} is the axis r = 0, without an area"
                )
            return 2.0 * math.pi * radius * math.prod(others.values())
        del others[index]
        return math.pi * (r_hi**2 - r_lo**2) * math.prod(others.values())

    def region_bounds(
        self, region: LoadingRegion
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return the lower and upper corner [m] of ``region`` in the box.

        A region with one bound applies it to every axis; without bounds it is the whole
        domain. A bound outside by less than `REGION_TOLERANCE` of the length is on the
        face, as ``"7 mm"`` and ``"0.7 cm"`` differ in the last digit, and is moved
        there.

        Parameters
        ----------
        region : LoadingRegion
            The region.

        Returns
        -------
        tuple of tuple of float
            The lower and the upper corner, one value per axis.

        Raises
        ------
        ValueError
            If the region leaves the box; the message names the axes.
        """
        lower, upper = region.bounds(self.ndim, self.lower_bound, self.upper_bound)
        outside = []
        for axis, lo, a, b, hi in zip(
            self.axes, self.lower_bound, lower, upper, self.upper_bound, strict=True
        ):
            margin = REGION_TOLERANCE * (hi - lo) + 4 * math.ulp(max(abs(lo), abs(hi)))
            if not (
                lo - margin <= a <= hi + margin and lo - margin <= b <= hi + margin
            ):
                outside.append(axis)
        if outside:
            raise ValueError(
                f"the region from {lower} to {upper} m leaves the domain from "
                f"{self.lower_bound} to {self.upper_bound} m along {outside}"
            )

        def inside(corner: tuple[float, ...]) -> tuple[float, ...]:
            return tuple(
                min(max(value, lo), hi)
                for value, lo, hi in zip(
                    corner, self.lower_bound, self.upper_bound, strict=True
                )
            )

        return inside(lower), inside(upper)

    def check_region(self, region: LoadingRegion) -> None:
        """Raise ``ValueError`` unless ``region`` lies in the box (`region_bounds`).

        Parameters
        ----------
        region : LoadingRegion
            The region.

        Raises
        ------
        ValueError
            If the region leaves the box.
        """
        self.region_bounds(region)

    def contains(self, point: Iterable[float]) -> bool:
        """Return whether ``point`` [m] (one coordinate per axis) is inside, faces included.

        Parameters
        ----------
        point : iterable of float
            The point [m], one coordinate per axis.

        Returns
        -------
        bool
            Whether the point is in the box.
        """
        coords = per_axis(point, self.ndim, "point")
        return all(
            lo <= c <= hi
            for lo, c, hi in zip(
                self.lower_bound, coords, self.upper_bound, strict=True
            )
        )


@dataclass
class UniformGrid(Domain):
    """A `Domain` with ``num_gridpoints`` nodes evenly spaced along each axis.

    On a bounded axis the first and last node sit on the bounds, so there are ``n - 1``
    cells; on a periodic axis the last node is a neighbour of the first rather than a
    copy of it, so there are ``n`` cells over the length. Which axes are periodic comes
    from the field conditions (`FieldBCs.periodic_axes`)::

        grid = UniformGrid(ndim=2, upper_bound=["5 cm", "2 cm"], num_gridpoints=[101, 41])
        grid.node_spacing(FieldBCs(x=Dirichlet(0.0), y=Periodic()))  # (5e-4, 2e-2 / 41)

    Parameters
    ----------
    ndim : int, optional
        The number of axes, as in `Domain`.
    lower_bound : float, quantity or sequence, optional
        The lower corner [m], as in `Domain`.
    upper_bound : float, quantity or sequence, optional
        The upper corner [m], as in `Domain`.
    coordinates : str, optional
        ``"cartesian"`` or ``"cylindrical"``, as in `Domain`.
    num_gridpoints : int or sequence of int, optional
        The number of nodes along each axis, at least 2; a scalar applies to every axis.
        The default is 64.
    """

    num_gridpoints: Any = 64

    def normalize(self) -> None:
        """Store the bounds and the node counts as one entry per axis."""
        super().normalize()
        counts = per_axis(self.num_gridpoints, self.ndim, "num_gridpoints")
        for count in counts:
            if isinstance(count, bool) or int(count) != count:
                raise ValueError(f"num_gridpoints are integers, got {count!r}")
        self._set("num_gridpoints", tuple(int(count) for count in counts))

    def validate(self) -> None:
        """Check the bounds, the coordinates and that each axis has 2 nodes or more."""
        super().validate()
        if min(self.num_gridpoints) < 2:
            raise ValueError(
                f"num_gridpoints must be at least 2 on every axis, got {self.num_gridpoints}"
            )

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form, with the node counts per axis."""
        schema = super().json_schema()
        count = {"type": "integer", "minimum": 2}
        schema["properties"]["num_gridpoints"] = {
            "anyOf": [
                count,
                {"type": "array", "items": count, "minItems": 1, "maxItems": 3},
            ],
            "default": 64,
        }
        return schema

    def periodic_flags(
        self, periodic: Sequence[bool] | FieldBCs | None = None
    ) -> tuple[bool, ...]:
        """Return one periodic flag per axis from flags, `FieldBCs` or None (all bounded).

        Parameters
        ----------
        periodic : sequence of bool or FieldBCs, optional
            One flag per axis, or the field conditions; by default all axes are bounded.

        Returns
        -------
        tuple of bool
            One flag per axis.

        Raises
        ------
        ValueError
            If the number of flags is not the number of axes.
        """
        if periodic is None:
            return (False,) * self.ndim
        axes = getattr(periodic, "periodic_axes", None)
        source: Iterable[Any] = periodic if axes is None else axes  # type: ignore[assignment]
        flags = tuple(source)
        if len(flags) != self.ndim:
            raise ValueError(
                f"the grid has {self.ndim} axes, the periodic flags {len(flags)}"
            )
        return tuple(bool(flag) for flag in flags)

    def num_cells(
        self, periodic: Sequence[bool] | FieldBCs | None = None
    ) -> tuple[int, ...]:
        """Return the cells along each axis: ``n`` on a periodic axis, ``n - 1`` bounded.

        Parameters
        ----------
        periodic : sequence of bool or FieldBCs, optional
            One flag per axis, or the field conditions; by default all axes are bounded.

        Returns
        -------
        tuple of int
            The number of cells along each axis.
        """
        return tuple(
            n if is_periodic else n - 1
            for n, is_periodic in zip(
                self.num_gridpoints, self.periodic_flags(periodic), strict=True
            )
        )

    def node_spacing(
        self, periodic: Sequence[bool] | FieldBCs | None = None
    ) -> tuple[float, ...]:
        """Return the distance between neighbouring nodes along each axis [m].

        The spacing is ``(upper - lower) / n`` on a periodic axis and ``(upper - lower)
        / (n - 1)`` on a bounded one.

        Parameters
        ----------
        periodic : sequence of bool or FieldBCs, optional
            One flag per axis, or the field conditions; by default all axes are bounded.

        Returns
        -------
        tuple of float
            The spacing along each axis.
        """
        return tuple(
            length / cells
            for length, cells in zip(
                self.lengths, self.num_cells(periodic), strict=True
            )
        )

    def node_positions(
        self, periodic: Sequence[bool] | FieldBCs | None = None
    ) -> tuple[np.ndarray, ...]:
        """Return the positions of the nodes along each axis [m].

        A periodic axis leaves out its upper bound, which is the first node again.

        Parameters
        ----------
        periodic : sequence of bool or FieldBCs, optional
            One flag per axis, or the field conditions; by default all axes are bounded.

        Returns
        -------
        tuple of numpy.ndarray
            The positions, one array per axis.
        """
        return tuple(
            np.linspace(lo, hi, n, endpoint=not is_periodic)
            for lo, hi, n, is_periodic in zip(
                self.lower_bound,
                self.upper_bound,
                self.num_gridpoints,
                self.periodic_flags(periodic),
                strict=True,
            )
        )
