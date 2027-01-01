"""What markers do at the faces of the box.

A face is `Kill`, `Reflect`, `Reinject`, or, as for the field, `Periodic` or `Axis`; `ParticleBCs`
has one for each face. It keeps them as `ParticleBC`, which the codes compare with.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar

from plasma_params._types import ConfigDict
from plasma_params.base import Params
from plasma_params.boundary.axes import AxisConditions
from plasma_params.boundary.field import Absorbing, Axis, Periodic
from plasma_params.boundary.values import AXES, SIDES


class ParticleBC(str, Enum):
    """What happens to a marker that reaches a face of the domain."""

    #: the marker is removed (and counted as a wall hit)
    KILL = "kill"
    #: the marker is mirrored back into the domain
    REFLECT = "reflect"
    #: the marker re-enters at the opposite face
    PERIODIC = "periodic"
    #: the marker is removed and a new one loaded in the domain
    REINJECT = "reinject"
    #: the symmetry axis r = 0 on the lower face of a cylindrical domain
    AXIS = "axis"

    @property
    def bc_type(self) -> str:
        """Return the name, as simgeometry's ``SimulationDomain`` reads a condition."""
        return self.value


@dataclass(frozen=True)
class ParticleCondition(Params):
    """What happens to a marker at a face: the base of `Kill`, `Reflect` and `Reinject`."""

    bc: ClassVar[ParticleBC]


@dataclass(frozen=True)
class Kill(ParticleCondition):
    """The marker is removed, and counted as a hit of the wall."""

    bc: ClassVar[ParticleBC] = ParticleBC.KILL


@dataclass(frozen=True)
class Reflect(ParticleCondition):
    """The marker is mirrored back into the domain."""

    bc: ClassVar[ParticleBC] = ParticleBC.REFLECT


@dataclass(frozen=True)
class Reinject(ParticleCondition):
    """The marker is removed and a new one loaded in the domain."""

    bc: ClassVar[ParticleBC] = ParticleBC.REINJECT


@dataclass(frozen=True, repr=False)
class ParticleBCs(AxisConditions):
    """What markers do at each face, per axis one condition (or its name) or a pair.

    ::

        ParticleBCs(x=(Reflect(), Kill()), y=Periodic())

    A face may be left unset (``None``): a species' conditions then name only the faces
    where it differs from the run's, and `over` fills in the rest::

        ParticleBCs(x=(None, Reflect())).over(ParticleBCs(x=Kill()))  # x = (kill, reflect)

    Parameters
    ----------
    x : condition, str, None or pair
        The condition along x, for both faces or a ``(lower, upper)`` pair: a `Kill`,
        `Reflect`, `Reinject`, `Periodic` or `Axis`, or its name.
    y : condition, str, None or pair, optional
        The condition along y.
    z : condition, str, None or pair, optional
        The condition along z, which needs one along y.
    """

    def _condition(self, axis: str, condition: Any) -> ParticleBC | None:
        if condition is None:
            return None
        if isinstance(condition, Axis):
            return ParticleBC.AXIS
        if isinstance(condition, Periodic):
            return ParticleBC.PERIODIC
        if isinstance(condition, ParticleCondition):
            return condition.bc
        if isinstance(condition, Absorbing):
            raise ValueError(
                f"particle boundary at {axis}: Absorbing() is for light waves; a wall that "
                "removes the markers is Kill()"
            )
        try:
            return ParticleBC(condition)
        except ValueError as error:
            raise ValueError(
                f"unknown particle boundary at {axis}: {condition!r}; one of "
                f"{[bc.value for bc in ParticleBC]}"
            ) from error

    def validate(self) -> None:
        """Check that an axis face is only on one lower face."""
        faces: list[str] = []
        for axis in self.axes:
            for side, bc in zip(SIDES, self.pair(axis), strict=True):
                if bc is ParticleBC.AXIS:
                    if side != "min":
                        raise ValueError(
                            f"particle boundary {axis}/max: an axis face is only on the lower face"
                        )
                    faces.append(f"{axis}/min")
        if len(faces) > 1:
            raise ValueError(
                f"particle boundary: only one axis face is allowed, got {faces}"
            )

    @property
    def radial_axis(self) -> int | None:
        """Return the index of the axis with an axis face, or ``None``."""
        for axis in self.axes:
            if self.pair(axis)[0] is ParticleBC.AXIS:
                return AXES.index(axis)
        return None

    def get_bc(self, dir: str, side: str) -> ParticleBC | None:
        """Return the condition at the ``side`` of ``dir``, None if unset.

        Parameters
        ----------
        dir : str
            The axis: ``"x"``, ``"y"`` or ``"z"``.
        side : str
            ``"min"`` or ``"max"``.

        Returns
        -------
        ParticleBC or None
            The condition.

        Raises
        ------
        ValueError
            If `dir` has no conditions or `side` is not a side.
        """
        return super().get_bc(dir, side)

    @property
    def unset_faces(self) -> list[str]:
        """Return the faces without a condition, as ``"x min"``."""
        return [
            f"{axis} {side}"
            for axis in self.axes
            for side, bc in zip(SIDES, self.pair(axis), strict=True)
            if bc is None
        ]

    @property
    def is_complete(self) -> bool:
        """Return whether every face of every axis has a condition."""
        return not self.unset_faces

    def check_complete(self) -> None:
        """Raise `ValueError` if a face has no condition (the run's conditions need all)."""
        if self.unset_faces:
            raise ValueError(
                f"particle boundaries have no condition at {', '.join(self.unset_faces)}"
            )

    def over(self, default: ParticleBCs) -> ParticleBCs:
        """Return these conditions with every unset face (or axis) taken from ``default``.

        Parameters
        ----------
        default : ParticleBCs
            The conditions of the run.

        Returns
        -------
        ParticleBCs
            The combined conditions, along the axes of `default`.

        Raises
        ------
        ValueError
            If these conditions name an axis that `default` does not have.
        """
        extra = set(self.axes) - set(default.axes)
        if extra:
            raise ValueError(
                f"particle boundaries along {sorted(extra)}, which the run's "
                f"({list(default.axes)}) do not have"
            )
        axes = {}
        for axis in default.axes:
            own = self.pair(axis) if axis in self.axes else (None, None)
            axes[axis] = tuple(
                base if mine is None else mine
                for mine, base in zip(own, default.pair(axis), strict=True)
            )
        return ParticleBCs(**axes)

    @classmethod
    def uniform(
        cls, ndim: int, lower: Any = ParticleBC.KILL, upper: Any = None
    ) -> ParticleBCs:
        """Return ``lower`` on every lower face and ``upper`` (default: ``lower``).

        Parameters
        ----------
        ndim : int
            The number of axes.
        lower : ParticleBC or str, optional
            The condition of every lower face; default ``kill``.
        upper : ParticleBC or str, optional
            The condition of every upper face; by default `lower`.

        Returns
        -------
        ParticleBCs
            The conditions.
        """
        return super().uniform(ndim, lower, upper)

    @classmethod
    def absorbing(cls, ndim: int) -> ParticleBCs:
        """Return walls that remove the markers reaching them, on every face.

        Parameters
        ----------
        ndim : int
            The number of axes.

        Returns
        -------
        ParticleBCs
            The conditions.
        """
        return cls.uniform(ndim, ParticleBC.KILL)

    @classmethod
    def periodic(cls, ndim: int) -> ParticleBCs:
        """Return periodic conditions on every axis.

        Parameters
        ----------
        ndim : int
            The number of axes.

        Returns
        -------
        ParticleBCs
            The conditions.
        """
        return cls.uniform(ndim, ParticleBC.PERIODIC)

    def to_dict(self) -> ConfigDict:
        """Return ``{x: {min: kill, max: reflect}, ...}``, without the unset faces.

        An axis with both faces unset (a species that sets only z) is written
        ``{min: null, max: null}``, so that it reads back.
        """
        params: ConfigDict = {}
        for axis in self.axes:
            pair = self.pair(axis)
            params[axis] = {
                side: None if bc is None else bc.value
                for side, bc in zip(SIDES, pair, strict=True)
                if bc is not None or pair == (None, None)
            }
        return params

    @classmethod
    def json_schema(cls) -> ConfigDict:
        """Return the schema of ``{x: {min: kill, max: reflect}, ...}`` or ``{x: kill}``.

        A face may be left out (``x: {max: reflect}``), but not both. ``axis`` is only on a
        lower face: a single condition (both faces) or an upper face cannot be ``axis``.
        """
        values = [bc.value for bc in ParticleBC]

        def condition(allow_axis: bool) -> ConfigDict:
            return {
                "enum": [value for value in values if allow_axis or value != "axis"]
            }

        unset_lower = {"anyOf": [condition(True), {"type": "null"}]}
        unset_upper = {"anyOf": [condition(False), {"type": "null"}]}
        axis = {
            "anyOf": [
                condition(False),
                {
                    "type": "object",
                    "properties": {"min": unset_lower, "max": unset_upper},
                    "minProperties": 1,
                    "additionalProperties": False,
                },
            ]
        }
        return {
            "type": "object",
            "title": "ParticleBCs",
            "description": "What markers do at each face, per axis.",
            "properties": {name: axis for name in ("x", "y", "z")},
            "additionalProperties": False,
        }

    @classmethod
    def box_schema(cls) -> ConfigDict:
        """Return the schema of a case: per axis, or one name for every face."""
        names = [bc.value for bc in ParticleBC if bc is not ParticleBC.AXIS]
        return {"anyOf": [{"enum": names}, cls.json_schema()]}

    @classmethod
    def from_dict(cls, params: ConfigDict) -> ParticleBCs:
        """Read ``{x: {min: kill, max: reflect}, ...}``; ``x: kill`` sets both faces.

        A face left out (``x: {max: reflect}``) is unset.

        Parameters
        ----------
        params : dict
            The configuration-file form, one entry per axis.

        Returns
        -------
        ParticleBCs
            The conditions.

        Raises
        ------
        ValueError
            If an axis, a side or a condition is unknown.
        """
        unknown = set(params) - {"x", "y", "z"}
        if unknown:
            raise ValueError(
                f"particle boundaries are along x, y and z, got {sorted(unknown)}"
            )
        axes = {}
        for axis, item in params.items():
            if isinstance(item, dict):
                if not item or set(item) - set(SIDES):
                    raise ValueError(
                        f"particle boundary '{axis}' has min and/or max, got {sorted(item)}"
                    )
                item = (item.get("min"), item.get("max"))
            axes[axis] = item
        return cls(**axes)
