"""The time axis of a run: two of the time step, the end time and the number of steps.

::

    Timing(dt="1 ps", t_end="10 ns")       # num_steps = 10000
    Timing(t_end="10 ns", num_steps=1000)  # dt = 10 ps
    Timing(dt="1 ps", num_steps=500)       # t_end = 0.5 ns
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from plasma_params.base import Params
from plasma_params.units import unit_field

#: relative tolerance of ``t_end / dt`` against a whole number of steps
STEP_TOLERANCE = 1e-9


def steps_to_reach(t_end: float, dt: float) -> int:
    """Return the number of steps of ``dt`` that reach ``t_end``, allowing for rounding."""
    ratio = t_end / dt
    nearest = round(ratio)
    if abs(ratio - nearest) <= STEP_TOLERANCE * max(1.0, ratio):
        return int(nearest)
    return math.ceil(ratio)


@dataclass
class Timing(Params):
    """The time step ``dt`` [s], the end time ``t_end`` [s] and the number of steps.

    Give any two, and the third is computed: ``num_steps = ceil(t_end / dt)`` (the last step
    reaches or passes ``t_end``), ``dt = t_end / num_steps`` or ``t_end = num_steps * dt``. All
    three are accepted when they agree. The run starts at ``t = 0``.
    """

    dt: float | None = unit_field("s", None)
    t_end: float | None = unit_field("s", None)
    num_steps: int | None = None

    def normalize(self) -> None:
        """Compute the missing one of the three."""
        if self.num_steps is not None:
            if (
                isinstance(self.num_steps, bool)
                or int(self.num_steps) != self.num_steps
            ):
                raise ValueError(
                    f"num_steps must be an integer, got {self.num_steps!r}"
                )
            self._set("num_steps", int(self.num_steps))
        given = [
            name
            for name in ("dt", "t_end", "num_steps")
            if getattr(self, name) is not None
        ]
        if len(given) < 2:
            raise ValueError(
                f"a Timing needs two of dt, t_end and num_steps, got {given or 'none'}"
            )
        if self.dt is not None and not self.dt > 0.0:
            raise ValueError(f"dt must be > 0, got {self.dt}")
        if self.t_end is not None and not self.t_end >= 0.0:
            raise ValueError(f"t_end must be >= 0, got {self.t_end}")
        if self.num_steps is not None and self.num_steps < 0:
            raise ValueError(f"num_steps must be >= 0, got {self.num_steps}")
        if self.num_steps is None:
            assert self.dt is not None and self.t_end is not None
            self._set("num_steps", steps_to_reach(self.t_end, self.dt))
        elif self.dt is None:
            assert self.t_end is not None
            if self.num_steps == 0:
                raise ValueError("dt cannot follow from zero steps; give dt")
            self._set("dt", self.t_end / self.num_steps)
        elif self.t_end is None:
            self._set("t_end", self.num_steps * self.dt)

    def validate(self) -> None:
        """Check that the three agree."""
        assert self.dt is not None and self.t_end is not None
        if self.num_steps != steps_to_reach(self.t_end, self.dt):
            raise ValueError(
                f"dt = {self.dt} s and t_end = {self.t_end} s take "
                f"{steps_to_reach(self.t_end, self.dt)} steps, not num_steps = "
                f"{self.num_steps}"
            )

    def times(self) -> list[float]:
        """Return the time after each step [s], ``dt, 2 dt, ..., num_steps dt``."""
        assert self.dt is not None and self.num_steps is not None
        return [(i + 1) * self.dt for i in range(self.num_steps)]
