"""The conditions on the two faces of each axis, the common part of `FieldBCs` and `ParticleBCs`."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

from plasma_params._types import ConfigDict
from plasma_params.base import Params
from plasma_params.boundary.values import AXES, SIDES


def face_pair(axis: str, faces: object) -> tuple[Any, Any]:
    """Return (lower, upper) from one condition for both faces or a pair.

    Parameters
    ----------
    axis : str
        The name of the axis, for the message.
    faces : object
        One condition for both faces, or a ``(lower, upper)`` pair.

    Returns
    -------
    tuple
        The lower and the upper condition.

    Raises
    ------
    ValueError
        If a sequence does not have two entries.
    """
    if isinstance(faces, (tuple, list)):
        if len(faces) != 2:
            raise ValueError(
                f"axis {axis} takes one condition or a (lower, upper) pair"
            )
        return tuple(faces)  # type: ignore[return-value]
    return faces, faces


@dataclass(frozen=True)
class AxisConditions(Params):
    """A condition on the lower and the upper face of each axis, x, then y, then z.

    Each axis takes one condition for both faces or a ``(lower, upper)`` pair, and is
    stored as the pair.

    Parameters
    ----------
    x : object
        The conditions along x.
    y : object, optional
        The conditions along y; ``None`` for an axis without conditions.
    z : object, optional
        The conditions along z, which need those along y.
    """

    x: Any
    y: Any = None
    z: Any = None

    def _condition(self, axis: str, condition: Any) -> Any:
        """Return ``condition`` checked (and converted) for a face of ``axis``."""
        return condition

    def normalize(self) -> None:
        """Store every given axis as a ``(lower, upper)`` pair of checked conditions."""
        if self.z is not None and self.y is None:
            raise ValueError("a z condition needs a y condition")
        for axis in AXES:
            faces = getattr(self, axis)
            if faces is not None:
                lower, upper = face_pair(axis, faces)
                self._set(
                    axis, (self._condition(axis, lower), self._condition(axis, upper))
                )

    @property
    def axes(self) -> tuple[str, ...]:
        """Return the axes with conditions."""
        return tuple(axis for axis in AXES if getattr(self, axis) is not None)

    @property
    def ndim(self) -> int:
        """Return the number of axes with conditions."""
        return len(self.axes)

    def pair(self, dir: str) -> tuple[Any, Any]:
        """Return the (lower, upper) conditions of ``dir``.

        Parameters
        ----------
        dir : str
            The axis: ``"x"``, ``"y"`` or ``"z"``.

        Returns
        -------
        tuple
            The lower and the upper condition.

        Raises
        ------
        ValueError
            If there are no conditions along `dir`.
        """
        faces = getattr(self, dir, None) if dir in AXES else None
        if faces is None:
            raise ValueError(f"no boundary conditions along {dir!r}")
        return faces

    def get_bc(self, dir: str, side: str) -> Any:
        """Return the condition at the ``side`` (``"min"`` or ``"max"``) of ``dir``.

        Parameters
        ----------
        dir : str
            The axis: ``"x"``, ``"y"`` or ``"z"``.
        side : str
            ``"min"`` or ``"max"``.

        Returns
        -------
        object
            The condition.

        Raises
        ------
        ValueError
            If `dir` has no conditions or `side` is not a side.
        """
        faces = self.pair(dir)
        if side not in SIDES:
            raise ValueError(f"a face is 'min' or 'max', got {side!r}")
        return faces[SIDES.index(side)]

    def with_face(self, dir: str, side: str, condition: object) -> Any:
        """Return a copy with ``condition`` at the ``side`` of ``dir``.

        Parameters
        ----------
        dir : str
            The axis: ``"x"``, ``"y"`` or ``"z"``.
        side : str
            ``"min"`` or ``"max"``.
        condition : object
            The new condition.

        Returns
        -------
        AxisConditions
            The copy, of the same class.

        Raises
        ------
        ValueError
            If there are no conditions along `dir` or `side` is not a side.
        """
        self.get_bc(dir, side)
        faces = list(self.pair(dir))
        faces[SIDES.index(side)] = condition
        return dataclasses.replace(self, **{dir: tuple(faces)})

    @classmethod
    def uniform(cls, ndim: int, lower: Any, upper: Any = None) -> Any:
        """Return ``lower`` on every lower face and ``upper`` (default: ``lower``).

        Parameters
        ----------
        ndim : int
            The number of axes.
        lower : object
            The condition of every lower face.
        upper : object, optional
            The condition of every upper face; by default `lower`.

        Returns
        -------
        AxisConditions
            The conditions, of the class it is called on.
        """
        upper = lower if upper is None else upper
        return cls(*[(lower, upper)] * ndim)

    @classmethod
    def for_box(cls, value: Any, ndim: int) -> Any:
        """Return the conditions of a box with `ndim` axes, from whatever a user gives.

        Parameters
        ----------
        value : AxisConditions, condition, str, dict or None
            One condition, or its name, holds on every face. Conditions per axis and the
            mapping of a file are read as they are, ``None`` stays ``None``.
        ndim : int
            The number of axes of the box.

        Returns
        -------
        AxisConditions or None
            The conditions, of the class it is called on.

        Raises
        ------
        TypeError
            If `value` is a pair, which does not say its axis, or no condition.
        ValueError
            If the condition is unknown or cannot be on every face.
        """
        if value is None or isinstance(value, (cls, dict)):
            return cls.from_value(value)
        if isinstance(value, (tuple, list, AxisConditions)):
            raise TypeError(
                f"give one condition for every face or {cls.__name__}(x=(lower, upper), ...), "
                f"got {value!r}"
            )
        return cls(*[value] * ndim)

    @classmethod
    def box_schema(cls) -> ConfigDict:
        """Return the schema of a case: that per axis, or one name for every face."""
        return cls.json_schema()

    def __repr__(self) -> str:
        """Return the conditions per axis."""
        axes = ", ".join(f"{axis}={getattr(self, axis)!r}" for axis in self.axes)
        return f"{type(self).__name__}({axes})"
