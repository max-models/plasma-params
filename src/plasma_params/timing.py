"""The time axis of a run: two of the time step, the end time and the number of steps.

::

    Timing(dt="1 ps", t_end="10 ns")       # num_steps = 10000
    Timing(t_end="10 ns", num_steps=1000)  # dt = 10 ps
    Timing(dt="1 ps", num_steps=500)       # t_end = 0.5 ns
    Timing(dt="1 ps", t_start="5 ns", t_end="10 ns")  # a restart: num_steps = 5000
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from plasma_params.base import Params
from plasma_params.units import unit_field

#: relative tolerance of ``t_end / dt`` against a whole number of steps
STEP_TOLERANCE = 1e-9


def steps_to_reach(t_end: float, dt: float) -> int:
    """Return the number of steps of ``dt`` that reach ``t_end``, allowing for rounding.

    Parameters
    ----------
    t_end : float
        The time to reach [s].
    dt : float
        The time step [s].

    Returns
    -------
    int
        ``t_end / dt`` rounded up, or to the nearest integer when it is within
        `STEP_TOLERANCE` of it.

    Examples
    --------
    >>> steps_to_reach(1.0, 0.1), steps_to_reach(1.0, 0.3)
    (10, 4)
    """
    ratio = t_end / dt
    nearest = round(ratio)
    if abs(ratio - nearest) <= STEP_TOLERANCE * max(1.0, ratio):
        return int(nearest)
    return math.ceil(ratio)


@dataclass
class Timing(Params):
    """The time step, the end time and the number of steps of a run.

    Give any two of ``dt``, ``t_end`` and ``num_steps``; the third is computed over the
    duration ``t_end - t_start``. All three are accepted when they agree.

    Parameters
    ----------
    dt : float or quantity, optional
        The time step [s]; when not given, ``duration / num_steps``.
    t_end : float or quantity, optional
        The end time [s]; when not given,
        ``t_start + num_steps * dt``.
    num_steps : int, optional
        The number of steps; when not given, ``ceil(duration / dt)``, so the last step
        reaches or passes `t_end`.
    t_start : float or quantity, optional
        The start time [s]; default 0, later for a restart.

    Examples
    --------
    >>> Timing(dt="1 ps", t_end="10 ns").num_steps
    10000
    """

    dt: float | None = unit_field("s", None)
    t_end: float | None = unit_field("s", None)
    num_steps: int | None = None
    t_start: float = unit_field("s", 0.0)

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
        if not (math.isfinite(self.t_start) and self.t_start >= 0.0):
            raise ValueError(f"t_start must be finite and >= 0, got {self.t_start}")
        if self.t_end is not None and not self.t_end >= self.t_start:
            raise ValueError(
                f"t_end must be >= t_start = {self.t_start}, got {self.t_end}"
            )
        if self.num_steps is not None and self.num_steps < 0:
            raise ValueError(f"num_steps must be >= 0, got {self.num_steps}")
        if self.num_steps is None:
            assert self.dt is not None and self.t_end is not None
            self._set("num_steps", steps_to_reach(self.t_end - self.t_start, self.dt))
        elif self.dt is None:
            assert self.t_end is not None
            if self.num_steps == 0:
                raise ValueError("dt cannot follow from zero steps; give dt")
            self._set("dt", self.duration / self.num_steps)
        elif self.t_end is None:
            self._set("t_end", self.t_start + self.num_steps * self.dt)
            if steps_to_reach(self.duration, self.dt) != self.num_steps:
                raise ValueError(
                    f"{self.num_steps} steps of dt = {self.dt} s after t_start = "
                    f"{self.t_start} s are lost in floating point: give t_end"
                )

    def validate(self) -> None:
        """Check that the three agree."""
        assert self.dt is not None and self.t_end is not None
        steps = steps_to_reach(self.duration, self.dt)
        if self.num_steps != steps:
            raise ValueError(
                f"dt = {self.dt} s from t_start = {self.t_start} s to t_end = "
                f"{self.t_end} s takes {steps} steps, not num_steps = {self.num_steps}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration-file form, without ``t_start`` when the run starts at 0."""
        params = super().to_dict()
        if not self.t_start:
            params.pop("t_start")
        return params

    @property
    def duration(self) -> float:
        """Return ``t_end - t_start`` [s]."""
        assert self.t_end is not None
        return self.t_end - self.t_start

    def times(self) -> np.ndarray:
        """Return the time after each step [s], ``t_start + dt, ..., t_start + num_steps dt``."""
        assert self.dt is not None and self.num_steps is not None
        return self.t_start + self.dt * np.arange(1, self.num_steps + 1)
