"""Typed waveforms for time-dependent boundary values.

The kinds are `DC`, `RF`, `DCRF`, `MultiFrequency`, `Pulse` and `Ramp`.

Each waveform holds plain finite numbers, in the unit of the condition it belongs to
(amplitude and levels), in Hz (frequency), in radians (phase) and in seconds (times). It
evaluates at ``t`` [s], also through `Dirichlet` and `Neumann`, and is written to the
configuration file as its parameters::

    Dirichlet(RF(amplitude=450.0, frequency=13.56e6, phase=0.0))
    # {"waveform": {"kind": "rf", "amplitude": 450.0, "frequency": 13560000.0, "phase": 0.0}}
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, cast

import numpy as np

from plasma_params._types import Array, ConfigDict, ConfigValue

#: the waveform kinds `Capabilities` names and the file form carries
WAVEFORM_KINDS = ("dc", "rf", "dcrf", "multi_frequency", "pulse", "ramp")


def _number(value: Any, name: str) -> float:
    """Return ``value`` as a finite float; refuse bools, quantities, strings and containers."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"the {name} of a waveform is a plain number, got {value!r}")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"the {name} of a waveform must be finite, got {value!r}")
    return number


def _positive_frequency(value: Any) -> float:
    """Return a positive finite frequency [Hz]."""
    number = _number(value, "frequency")
    if number <= 0.0:
        raise ValueError(f"the frequency of a waveform must be > 0, got {value!r}")
    return number


def _as_time(t: Array | float | None) -> Array:
    """Return ``t`` [s] as an array; ``None`` is 0 s."""
    return np.asarray(0.0 if t is None else t, dtype=float)


def _result(values: Any, scalar: bool) -> Any:
    """Return a float for a scalar ``t`` and an array shaped like ``t`` otherwise."""
    if scalar:
        return float(values)
    return np.asarray(values, dtype=float)


class Waveform:
    """The base of a typed waveform of time: evaluates at ``t`` [s] and writes its parameters."""

    kind: ClassVar[str] = ""

    @property
    def is_time_dependent(self) -> bool:
        """Return whether the value depends on time (every waveform but `DC`)."""
        return True

    def evaluate(self, t: Array | float | None = None) -> Any:
        """Return the value [SI] at ``t`` [s]; ``None`` evaluates at 0 s.

        Parameters
        ----------
        t : float or array, optional
            The time [s]; ``None`` is 0 s.

        Returns
        -------
        float or array
            The value, shaped like `t`.
        """
        raise NotImplementedError

    def _scaled(self, factor: float) -> Waveform:
        raise NotImplementedError

    def scaled(self, factor: float) -> Waveform:
        """Return the waveform with its amplitude/level fields converted by ``factor``.

        Parameters
        ----------
        factor : float
            The factor from the unit of the levels to the new one.

        Returns
        -------
        Waveform
            The converted waveform, or this one if `factor` is 1.
        """
        if factor == 1.0:
            return self
        return self._scaled(factor)

    def parameters(self) -> ConfigDict:
        """Return the parameters of the file form (without ``kind``)."""
        raise NotImplementedError

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form: ``{"kind": ..., <parameters>}``."""
        return {"kind": self.kind, **self.parameters()}

    @classmethod
    def from_dict(cls, params: ConfigDict) -> Waveform:
        """Read a waveform mapping; ``kind`` selects the waveform.

        Parameters
        ----------
        params : dict
            The parameters and the ``kind``, which a subclass does not need.

        Returns
        -------
        Waveform
            The waveform of that kind.

        Raises
        ------
        TypeError
            If `params` is not a mapping or a parameter is not a number.
        ValueError
            If the kind or a parameter is unknown, missing or invalid.
        """
        if not isinstance(params, dict):
            raise TypeError(f"a waveform is a mapping, got {params!r}")
        if cls is Waveform:
            kind = params.get("kind")
            if kind is None:
                raise ValueError(
                    f"a waveform needs a kind, one of {list(WAVEFORM_KINDS)}"
                )
            if not isinstance(kind, str):
                raise ValueError(
                    f"a waveform kind is a string, one of {list(WAVEFORM_KINDS)}, "
                    f"got {kind!r}"
                )
            waveform_type = _WAVEFORMS.get(kind)
            if waveform_type is None:
                raise ValueError(
                    f"unknown waveform kind {kind!r}; one of {list(WAVEFORM_KINDS)}"
                )
            return waveform_type.from_dict(params)
        kind = params.get("kind", cls.kind)
        if not isinstance(kind, str):
            raise ValueError(f"a {cls.kind} waveform kind is a string, got {kind!r}")
        if kind != cls.kind:
            raise ValueError(
                f"a {cls.kind} waveform has kind {cls.kind!r}, got {kind!r}"
            )
        names = {entry.name for entry in dataclasses.fields(cls)}  # type: ignore[arg-type]
        unknown = sorted(set(params) - names - {"kind"})
        if unknown:
            raise ValueError(
                f"a {cls.kind} waveform has unknown parameter(s) {unknown}; known: "
                f"{sorted(names)}"
            )
        values = {name: value for name, value in params.items() if name != "kind"}
        if cls is MultiFrequency and "components" in values:
            values["components"] = _components_from_dict(values["components"])
        missing = [
            entry.name
            for entry in dataclasses.fields(cls)  # type: ignore[arg-type]
            if entry.name not in values
            and entry.default is dataclasses.MISSING
            and entry.default_factory is dataclasses.MISSING
        ]
        if missing:
            raise ValueError(f"a {cls.kind} waveform needs {missing}")
        return cls(**values)


@dataclass(frozen=True)
class DC(Waveform):
    """A constant level (in the unit of the condition); it does not depend on time.

    Parameters
    ----------
    level : float
        The level.
    """

    level: float
    kind: ClassVar[str] = "dc"

    def __post_init__(self) -> None:
        """Check the level."""
        object.__setattr__(self, "level", _number(self.level, "level"))

    @property
    def is_time_dependent(self) -> bool:
        """Return ``False``."""
        return False

    def evaluate(self, t: Array | float | None = None) -> Any:
        """Return the level at every point of ``t``.

        Parameters
        ----------
        t : float or array, optional
            The time [s]; ``None`` is 0 s.

        Returns
        -------
        float or array
            The value, shaped like `t`.
        """
        time = _as_time(t)
        return _result(np.full(time.shape, self.level, dtype=float), time.shape == ())

    def _scaled(self, factor: float) -> DC:
        return DC(level=self.level * factor)

    def parameters(self) -> ConfigDict:
        """Return the level."""
        return {"level": self.level}


@dataclass(frozen=True)
class RF(Waveform):
    """A sinusoidal drive ``amplitude * sin(2 pi frequency t + phase)``.

    Parameters
    ----------
    amplitude : float
        The amplitude, in the unit of the condition.
    frequency : float
        The frequency [Hz], > 0.
    phase : float, optional
        The phase [rad]; default 0.
    """

    amplitude: float
    frequency: float
    phase: float = 0.0
    kind: ClassVar[str] = "rf"

    def __post_init__(self) -> None:
        """Check the amplitude, frequency and phase."""
        object.__setattr__(self, "amplitude", _number(self.amplitude, "amplitude"))
        object.__setattr__(self, "frequency", _positive_frequency(self.frequency))
        object.__setattr__(self, "phase", _number(self.phase, "phase"))

    def evaluate(self, t: Array | float | None = None) -> Any:
        """Return the RF value [SI] at ``t`` [s].

        Parameters
        ----------
        t : float or array, optional
            The time [s]; ``None`` is 0 s.

        Returns
        -------
        float or array
            The value, shaped like `t`.
        """
        time = _as_time(t)
        with np.errstate(invalid="ignore", over="ignore"):
            values = self.amplitude * np.sin(
                2.0 * np.pi * self.frequency * time + self.phase
            )
        return _result(values, time.shape == ())

    def _scaled(self, factor: float) -> RF:
        return RF(
            amplitude=self.amplitude * factor,
            frequency=self.frequency,
            phase=self.phase,
        )

    def parameters(self) -> ConfigDict:
        """Return the amplitude, frequency and phase."""
        return {
            "amplitude": self.amplitude,
            "frequency": self.frequency,
            "phase": self.phase,
        }


@dataclass(frozen=True)
class DCRF(Waveform):
    """A DC level plus an RF drive ``level + amplitude * sin(2 pi frequency t + phase)``.

    Parameters
    ----------
    level : float
        The DC level, in the unit of the condition.
    amplitude : float
        The amplitude, in the unit of the condition.
    frequency : float
        The frequency [Hz], > 0.
    phase : float, optional
        The phase [rad]; default 0.
    """

    level: float
    amplitude: float
    frequency: float
    phase: float = 0.0
    kind: ClassVar[str] = "dcrf"

    def __post_init__(self) -> None:
        """Check the level, amplitude, frequency and phase."""
        object.__setattr__(self, "level", _number(self.level, "level"))
        object.__setattr__(self, "amplitude", _number(self.amplitude, "amplitude"))
        object.__setattr__(self, "frequency", _positive_frequency(self.frequency))
        object.__setattr__(self, "phase", _number(self.phase, "phase"))

    def evaluate(self, t: Array | float | None = None) -> Any:
        """Return the DC + RF value [SI] at ``t`` [s].

        Parameters
        ----------
        t : float or array, optional
            The time [s]; ``None`` is 0 s.

        Returns
        -------
        float or array
            The value, shaped like `t`.
        """
        time = _as_time(t)
        with np.errstate(invalid="ignore", over="ignore"):
            values = self.level + self.amplitude * np.sin(
                2.0 * np.pi * self.frequency * time + self.phase
            )
        return _result(values, time.shape == ())

    def _scaled(self, factor: float) -> DCRF:
        return DCRF(
            level=self.level * factor,
            amplitude=self.amplitude * factor,
            frequency=self.frequency,
            phase=self.phase,
        )

    def parameters(self) -> ConfigDict:
        """Return the level, amplitude, frequency and phase."""
        return {
            "level": self.level,
            "amplitude": self.amplitude,
            "frequency": self.frequency,
            "phase": self.phase,
        }


def _sequence(value: ConfigValue) -> list[ConfigValue]:
    """Return a sequence of components as a list, refusing mappings and strings."""
    if isinstance(value, (str, bytes, dict)):
        raise TypeError(
            f"components is a sequence of RF waveforms or their mappings, got {value!r}"
        )
    try:
        return list(value)
    except TypeError as error:
        raise TypeError(
            f"components is a sequence of RF waveforms or their mappings, got {value!r}"
        ) from error


def _component(index: int, item: ConfigValue) -> RF:
    """Read one component: an `RF` or a mapping of amplitude, frequency and phase."""
    if isinstance(item, RF):
        return item
    if not isinstance(item, dict):
        raise TypeError(
            f"component {index} is an RF waveform or a mapping, got {item!r}"
        )
    if not item:
        raise ValueError(
            f"component {index} is empty; give amplitude, frequency and phase"
        )
    unknown = sorted(set(item) - {"amplitude", "frequency", "phase"})
    if unknown:
        raise ValueError(
            f"component {index}: unknown parameter(s) {unknown}; known: "
            "['amplitude', 'frequency', 'phase']"
        )
    missing = [name for name in ("amplitude", "frequency") if name not in item]
    if missing:
        raise ValueError(f"component {index} needs {missing}")
    return RF(**item)


def _components_from_dict(components: ConfigValue) -> list[RF]:
    """Read a waveform's components: `RF` instances or their mappings."""
    parsed = [
        _component(index, item) for index, item in enumerate(_sequence(components))
    ]
    if not parsed:
        raise ValueError("a multi-frequency waveform needs at least one component")
    return parsed


@dataclass(frozen=True)
class MultiFrequency(Waveform):
    """A sum of RF drives, one per component.

    Parameters
    ----------
    components : sequence of RF or dict
        The drives, at least one: `RF` waveforms or mappings of their amplitude,
        frequency and phase.
    """

    components: Sequence[RF | ConfigDict]
    kind: ClassVar[str] = "multi_frequency"

    def __post_init__(self) -> None:
        """Read the components as `RF` waveforms and check there is at least one."""
        object.__setattr__(
            self, "components", tuple(_components_from_dict(self.components))
        )

    def _rf_components(self) -> tuple[RF, ...]:
        """Return the components as `RF` waveforms."""
        return cast("tuple[RF, ...]", self.components)

    def evaluate(self, t: Array | float | None = None) -> Any:
        """Return the sum of the components [SI] at ``t`` [s].

        Parameters
        ----------
        t : float or array, optional
            The time [s]; ``None`` is 0 s.

        Returns
        -------
        float or array
            The value, shaped like `t`.
        """
        time = _as_time(t)
        values = np.zeros(time.shape, dtype=float)
        with np.errstate(invalid="ignore", over="ignore"):
            for component in self._rf_components():
                values = values + component.amplitude * np.sin(
                    2.0 * np.pi * component.frequency * time + component.phase
                )
        return _result(values, time.shape == ())

    def _scaled(self, factor: float) -> MultiFrequency:
        return MultiFrequency(
            [component._scaled(factor) for component in self._rf_components()]
        )

    def parameters(self) -> ConfigDict:
        """Return the parameters of each component."""
        return {
            "components": [
                component.parameters() for component in self._rf_components()
            ]
        }


@dataclass(frozen=True)
class Pulse(Waveform):
    """A rectangular pulse: ``amplitude`` on the half-open interval ``[t_start, t_end)``, else 0.

    Parameters
    ----------
    amplitude : float
        The value during the pulse, in the unit of the condition.
    t_start : float
        The start of the pulse [s].
    t_end : float
        The end of the pulse [s], after `t_start`.
    """

    amplitude: float
    t_start: float
    t_end: float
    kind: ClassVar[str] = "pulse"

    def __post_init__(self) -> None:
        """Check the amplitude and the times."""
        object.__setattr__(self, "amplitude", _number(self.amplitude, "amplitude"))
        object.__setattr__(self, "t_start", _number(self.t_start, "t_start"))
        object.__setattr__(self, "t_end", _number(self.t_end, "t_end"))
        if not self.t_end > self.t_start:
            raise ValueError(
                f"a pulse needs t_end > t_start, got {self.t_start} and {self.t_end}"
            )

    def evaluate(self, t: Array | float | None = None) -> Any:
        """Return the pulse value [SI] at ``t`` [s].

        Parameters
        ----------
        t : float or array, optional
            The time [s]; ``None`` is 0 s.

        Returns
        -------
        float or array
            The value, shaped like `t`.
        """
        time = _as_time(t)
        with np.errstate(invalid="ignore"):
            values = np.where(
                (time >= self.t_start) & (time < self.t_end), self.amplitude, 0.0
            )
            values = np.where(np.isnan(time), np.nan, values)
        return _result(values, time.shape == ())

    def _scaled(self, factor: float) -> Pulse:
        return Pulse(
            amplitude=self.amplitude * factor,
            t_start=self.t_start,
            t_end=self.t_end,
        )

    def parameters(self) -> ConfigDict:
        """Return the amplitude and the times."""
        return {
            "amplitude": self.amplitude,
            "t_start": self.t_start,
            "t_end": self.t_end,
        }


@dataclass(frozen=True)
class Ramp(Waveform):
    """A linear ramp from ``start`` at ``t_start`` to ``end`` at ``t_end``.

    It holds ``start`` before ``t_start`` and ``end`` after ``t_end``.

    Parameters
    ----------
    start : float
        The value up to `t_start`, in the unit of the condition.
    end : float
        The value from `t_end` on, in the unit of the condition.
    t_start : float
        The start of the ramp [s].
    t_end : float
        The end of the ramp [s], after `t_start`.
    """

    start: float
    end: float
    t_start: float
    t_end: float
    kind: ClassVar[str] = "ramp"

    def __post_init__(self) -> None:
        """Check the levels and the times."""
        object.__setattr__(self, "start", _number(self.start, "start"))
        object.__setattr__(self, "end", _number(self.end, "end"))
        object.__setattr__(self, "t_start", _number(self.t_start, "t_start"))
        object.__setattr__(self, "t_end", _number(self.t_end, "t_end"))
        if not self.t_end > self.t_start:
            raise ValueError(
                f"a ramp needs t_end > t_start, got {self.t_start} and {self.t_end}"
            )

    def evaluate(self, t: Array | float | None = None) -> Any:
        """Return the ramp value [SI] at ``t`` [s].

        Parameters
        ----------
        t : float or array, optional
            The time [s]; ``None`` is 0 s.

        Returns
        -------
        float or array
            The value, shaped like `t`.
        """
        time = _as_time(t)
        with np.errstate(invalid="ignore", over="ignore"):
            linear = self.start + (self.end - self.start) * (
                (time - self.t_start) / (self.t_end - self.t_start)
            )
            values = np.where(
                time <= self.t_start,
                self.start,
                np.where(time >= self.t_end, self.end, linear),
            )
        return _result(values, time.shape == ())

    def _scaled(self, factor: float) -> Ramp:
        return Ramp(
            start=self.start * factor,
            end=self.end * factor,
            t_start=self.t_start,
            t_end=self.t_end,
        )

    def parameters(self) -> ConfigDict:
        """Return the levels and the times."""
        return {
            "start": self.start,
            "end": self.end,
            "t_start": self.t_start,
            "t_end": self.t_end,
        }


_WAVEFORMS: dict[str, type[Waveform]] = {
    waveform.kind: waveform for waveform in (DC, RF, DCRF, MultiFrequency, Pulse, Ramp)
}

_NUMBER_SCHEMA: dict[str, Any] = {"type": "number"}
_COMPONENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "amplitude": _NUMBER_SCHEMA,
        "frequency": _NUMBER_SCHEMA,
        "phase": _NUMBER_SCHEMA,
    },
    "required": ["amplitude", "frequency"],
    "additionalProperties": False,
}


def _waveform_schema(
    kind: str, properties: dict[str, Any], required: list[str]
) -> ConfigDict:
    """Return the schema of one waveform kind of the file form."""
    return {
        "type": "object",
        "properties": {"kind": {"const": kind}, **properties},
        "required": ["kind", *required],
        "additionalProperties": False,
    }


#: the schema of ``{"waveform": {...}}``, a typed waveform
WAVEFORM_SCHEMA: ConfigDict = {
    "oneOf": [
        _waveform_schema("dc", {"level": _NUMBER_SCHEMA}, ["level"]),
        _waveform_schema(
            "rf",
            {
                "amplitude": _NUMBER_SCHEMA,
                "frequency": _NUMBER_SCHEMA,
                "phase": _NUMBER_SCHEMA,
            },
            ["amplitude", "frequency"],
        ),
        _waveform_schema(
            "dcrf",
            {
                "level": _NUMBER_SCHEMA,
                "amplitude": _NUMBER_SCHEMA,
                "frequency": _NUMBER_SCHEMA,
                "phase": _NUMBER_SCHEMA,
            },
            ["level", "amplitude", "frequency"],
        ),
        _waveform_schema(
            "multi_frequency",
            {
                "components": {
                    "type": "array",
                    "minItems": 1,
                    "items": _COMPONENT_SCHEMA,
                }
            },
            ["components"],
        ),
        _waveform_schema(
            "pulse",
            {
                "amplitude": _NUMBER_SCHEMA,
                "t_start": _NUMBER_SCHEMA,
                "t_end": _NUMBER_SCHEMA,
            },
            ["amplitude", "t_start", "t_end"],
        ),
        _waveform_schema(
            "ramp",
            {
                "start": _NUMBER_SCHEMA,
                "end": _NUMBER_SCHEMA,
                "t_start": _NUMBER_SCHEMA,
                "t_end": _NUMBER_SCHEMA,
            },
            ["start", "end", "t_start", "t_end"],
        ),
    ]
}
