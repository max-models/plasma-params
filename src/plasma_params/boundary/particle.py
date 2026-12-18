"""What markers do at the faces of the box: `ParticleBC` and `ParticleBCs`."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from plasma_params._types import ConfigDict
from plasma_params.boundary.axes import AxisConditions
from plasma_params.boundary.values import SIDES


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

    @property
    def bc_type(self) -> str:
        """Return the name, as simgeometry's ``SimulationDomain`` reads a condition."""
        return self.value


@dataclass(frozen=True, repr=False)
class ParticleBCs(AxisConditions):
    """What markers do at each face, per axis one `ParticleBC` (or its name) or a pair.

    ::

        ParticleBCs(x=(ParticleBC.REFLECT, "kill"), y=ParticleBC.PERIODIC)
    """

    def _condition(self, axis: str, condition: Any) -> ParticleBC:
        try:
            return ParticleBC(condition)
        except ValueError as error:
            raise ValueError(
                f"unknown particle boundary at {axis}: {condition!r}; one of "
                f"{[bc.value for bc in ParticleBC]}"
            ) from error

    def get_bc(self, dir: str, side: str) -> ParticleBC:
        """Return the condition at the ``side`` (``"min"`` or ``"max"``) of ``dir``."""
        return super().get_bc(dir, side)

    @classmethod
    def uniform(
        cls, ndim: int, lower: Any = ParticleBC.KILL, upper: Any = None
    ) -> ParticleBCs:
        """Return ``lower`` on every lower face and ``upper`` (default: ``lower``)."""
        return super().uniform(ndim, lower, upper)

    @classmethod
    def absorbing(cls, ndim: int) -> ParticleBCs:
        """Return walls that remove the markers reaching them, on every face."""
        return cls.uniform(ndim, ParticleBC.KILL)

    @classmethod
    def periodic(cls, ndim: int) -> ParticleBCs:
        """Return periodic conditions on every axis."""
        return cls.uniform(ndim, ParticleBC.PERIODIC)

    def to_dict(self) -> ConfigDict:
        """Return ``{x: {min: kill, max: reflect}, ...}``."""
        return {
            axis: {
                side: bc.value for side, bc in zip(SIDES, self.pair(axis), strict=True)
            }
            for axis in self.axes
        }

    @classmethod
    def json_schema(cls) -> ConfigDict:
        """Return the schema of ``{x: {min: kill, max: reflect}, ...}`` or ``{x: kill}``."""
        condition = {"enum": [bc.value for bc in ParticleBC]}
        axis = {
            "anyOf": [
                condition,
                {
                    "type": "object",
                    "properties": {side: condition for side in SIDES},
                    "required": list(SIDES),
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
    def from_dict(cls, params: ConfigDict) -> ParticleBCs:
        """Read ``{x: {min: kill, max: reflect}, ...}``; ``x: kill`` sets both faces."""
        unknown = set(params) - {"x", "y", "z"}
        if unknown:
            raise ValueError(
                f"particle boundaries are along x, y and z, got {sorted(unknown)}"
            )
        axes = {}
        for axis, item in params.items():
            if isinstance(item, dict):
                if set(item) != set(SIDES):
                    raise ValueError(
                        f"particle boundary '{axis}' has min and max, got {sorted(item)}"
                    )
                item = (item["min"], item["max"])
            axes[axis] = item
        return cls(**axes)
