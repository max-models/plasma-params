"""The plasma scales of a run and the resolution criteria of an explicit particle code.

The scales are functions of SI numbers (also `Species` properties)::

    debye_length(1e16, 2 * ELECTRON_VOLT)     # [m]
    plasma_frequency(1e16, -ELEMENTARY_CHARGE, ELECTRON_MASS)  # [rad/s]
    cyclotron_frequency(-ELEMENTARY_CHARGE, ELECTRON_MASS, 0.1)  # [rad/s]

:func:`resolution_report` evaluates every criterion of a grid spacing and a time step for a
set of species, each with its value, limit and status (pass, warning or failure);
:func:`resolution_issues` returns the failures, and `plasma_params.case.Case.check_resolution`
calls it with the case's species and time step.
"""

from __future__ import annotations

import importlib
import math
import numbers
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from plasma_params.constants import (
    ELEMENTARY_CHARGE,
    SPEED_OF_LIGHT,
    VACUUM_PERMITTIVITY,
)
from plasma_params.domain import radial_axis_index

if TYPE_CHECKING:
    from plasma_params.species import Species


def _is_number(value: Any) -> bool:
    """Return whether ``value`` is a real number (Python or numpy scalar), not an array."""
    return isinstance(value, numbers.Real)


def _namespace(array: Any) -> Any:
    """Return the array module of ``array`` (numpy, cupy, ...).

    By the array API where the array has it; CuPy 14 arrays do not, so otherwise
    the top-level module of the array's type (``cupy`` for ``cupy.ndarray``).
    """
    namespace = getattr(array, "__array_namespace__", None)
    if namespace is not None:
        return namespace()
    return importlib.import_module(type(array).__module__.split(".")[0])


def debye_length(
    number_density: Any, temperature: Any, charge: float = ELEMENTARY_CHARGE
) -> Any:
    """Return ``sqrt(eps0 T / (n q^2))`` [m]; ``temperature`` in J, ``charge`` in C.

    Infinite for a zero density or charge; zero for a zero temperature. Takes numbers or
    arrays (numpy, cupy: anything with ``**`` and ``where``), elementwise; the Debye length
    of several species combines as ``1 / lambda^2 = sum 1 / lambda_s^2``.
    """
    denominator = number_density * charge**2
    if _is_number(denominator):
        if denominator == 0.0:
            return math.inf
        return math.sqrt(VACUUM_PERMITTIVITY * temperature / denominator)
    xp = _namespace(denominator)
    zero = denominator == 0
    safe = xp.where(zero, 1.0, denominator)
    return xp.where(zero, math.inf, (VACUUM_PERMITTIVITY * temperature / safe) ** 0.5)


def plasma_frequency(number_density: Any, charge: float, mass: float) -> Any:
    """Return ``sqrt(n q^2 / (eps0 m))`` [rad/s], of numbers or arrays (elementwise).

    The plasma frequency of several species combines as ``omega^2 = sum omega_s^2``.
    """
    squared = number_density * charge**2 / (VACUUM_PERMITTIVITY * mass)
    if _is_number(squared):
        return math.sqrt(squared)
    return squared**0.5


def cyclotron_frequency(charge: float, mass: float, magnetic_field: float) -> float:
    """Return ``|q| B / m`` [rad/s] for a field of magnitude ``magnetic_field`` [T]."""
    return abs(charge) * abs(magnetic_field) / mass


def _contributes(species: Species) -> bool:
    assert species.charge is not None
    return species.number_density > 0.0 and species.charge != 0.0


def total_debye_length(species: Iterable[Species]) -> float | None:
    """Return ``1 / sqrt(sum n q^2 / (eps0 T))`` over the hot charged species [m].

    Species without density, charge or temperature are left out; ``None`` when none is left.
    """
    inverse_squares = [
        s.debye_length ** (-2)
        for s in species
        if _contributes(s) and s.effective_temperature > 0.0
    ]
    if not inverse_squares:
        return None
    return 1.0 / math.sqrt(sum(inverse_squares))


#: the criteria whose limit is a lower bound (at least this many markers)
_LOWER_LIMITS = frozenset({"debye_markers"})


def _relation(criterion: str) -> str:
    """Return ``"<"`` for a lower-limit criterion and ``">"`` otherwise."""
    return "<" if criterion in _LOWER_LIMITS else ">"


@dataclass(frozen=True)
class ResolutionIssue:
    """A breached resolution criterion: its ``value`` is beyond its ``limit``.

    ``criterion`` is one of ``"debye_length"`` (dx / lambda_D), ``"plasma_frequency"``
    (omega_p dt), ``"cyclotron_frequency"`` (omega_c dt), ``"particle_cfl"``
    ((|drift| + v_th) dt / dx), ``"light_cfl"`` (c dt sqrt(sum 1/dx^2)) or
    ``"debye_markers"`` (markers per Debye length^ndim, a lower limit); ``species`` names the
    species, empty for a criterion of the whole plasma.
    """

    criterion: str
    species: str
    value: float
    limit: float

    @property
    def message(self) -> str:
        """Return the issue as a sentence."""
        who = f"species {self.species!r}: " if self.species else ""
        relation = _relation(self.criterion)
        return f"{who}{self.criterion} {self.value:.3g} {relation} {self.limit:.3g}"


@dataclass(frozen=True)
class ResolutionResult:
    """One resolution criterion evaluated against its ``limit``.

    ``status`` is ``"pass"`` (inside the warning fraction of the limit),
    ``"warning"`` (between that and the limit) or ``"failure"`` (beyond the limit).
    ``criterion`` and ``species`` are as in :class:`ResolutionIssue`.
    """

    criterion: str
    species: str
    value: float
    limit: float
    status: str

    @property
    def message(self) -> str:
        """Return the result as a sentence."""
        who = f"species {self.species!r}: " if self.species else ""
        relation = _relation(self.criterion)
        return (
            f"{who}{self.criterion} {self.value:.3g} {relation} "
            f"{self.limit:.3g} ({self.status})"
        )


def _spacings(dx: float | Sequence[float], ndim: int) -> tuple[float, ...]:
    spacings = (
        (float(dx),) * ndim
        if isinstance(dx, (int, float))
        else tuple(float(d) for d in dx)
    )
    if len(spacings) != ndim:
        raise ValueError(f"dx needs 1 or {ndim} values, got {len(spacings)}")
    if not all(d > 0.0 and math.isfinite(d) for d in spacings):
        raise ValueError(f"dx must be finite and > 0, got {spacings}")
    return spacings


def cell_volume(
    spacings: float | Sequence[float],
    *,
    ndim: int | None = None,
    radial_axis: int | None = None,
    radial_bounds: tuple[float, float] | None = None,
) -> float:
    """Return the volume [m^ndim] of a cell with ``spacings`` along each axis.

    Cartesian cells are the product of the spacings. In cylindrical coordinates the cell
    is the shell between radii ``radial_bounds = (r_lo, r_hi)`` [m] times the other
    spacings: ``pi (r_hi^2 - r_lo^2)`` times the product of the spacings of the other axes.
    ``radial_axis`` is the index of the radial axis, checked like `Domain.volume`.
    """
    if isinstance(spacings, (int, float)):
        values = (float(spacings),)
    else:
        values = tuple(float(d) for d in spacings)
    ndim = len(values) if ndim is None else ndim
    if len(values) != ndim:
        raise ValueError(f"spacings needs {ndim} values, got {len(values)}")
    if not all(d > 0.0 and math.isfinite(d) for d in values):
        raise ValueError(f"spacings must be finite and > 0, got {values}")
    if radial_axis is None:
        return math.prod(values)
    index = radial_axis_index(ndim, radial_axis, what="cell volume")
    if radial_bounds is None:
        raise ValueError("a cylindrical cell volume needs radial_bounds (r_lo, r_hi)")
    try:
        r_lo, r_hi = (float(r) for r in radial_bounds)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"radial_bounds is a pair (r_lo, r_hi), got {radial_bounds!r}"
        ) from error
    if not (math.isfinite(r_lo) and math.isfinite(r_hi) and 0.0 <= r_lo < r_hi):
        raise ValueError(
            f"radial_bounds must satisfy 0 <= r_lo < r_hi, got {radial_bounds!r}"
        )
    others = math.prod(d for i, d in enumerate(values) if i != index)
    return math.pi * (r_hi**2 - r_lo**2) * others


def _fastest_speed(species: Species, nvel: int) -> float:
    """Return ``|drift| + v_th``, with the largest thermal speed of the components."""
    assert species.mass is not None
    loading = species.loading
    if loading is None:
        return species.thermal_speed
    drift = math.sqrt(sum(v * v for v in loading.drift_of(nvel)))
    return drift + max(
        loading.thermal_speeds(nvel, species.temperature, species.mass), default=0.0
    )


def resolution_report(
    species: Sequence[Species],
    dx: float | Sequence[float],
    dt: float,
    *,
    ndim: int = 1,
    nvel: int = 3,
    magnetic_field: float | None = None,
    electromagnetic: bool = False,
    debye_length_limit: float = 1.0,
    frequency_limit: float = 0.2,
    particle_cfl_limit: float = 1.0,
    light_cfl_limit: float = 1.0,
    debye_markers_limit: float = 10.0,
    warning_fraction: float = 0.5,
    radial_axis: int | None = None,
    radial_bounds: tuple[float, float] | None = None,
) -> list[ResolutionResult]:
    """Return every resolution criterion of a grid spacing ``dx`` [m] and a time step ``dt`` [s].

    ``dx`` is one spacing or one per axis. The criteria of an explicit particle code:

    * the largest ``dx`` resolves the total Debye length (``dx / lambda_D <=
      debye_length_limit``, against the finite-grid instability);
    * ``omega_p dt <= frequency_limit`` for each species, and ``omega_c dt <=
      frequency_limit`` with a ``magnetic_field`` [T];
    * no marker crosses more than a cell per step: ``(|drift| + v_th) dt / min(dx) <=
      particle_cfl_limit``;
    * for an ``electromagnetic`` code, the Courant condition ``c dt sqrt(sum 1/dx^2) <=
      light_cfl_limit``;
    * at least ``debye_markers_limit`` markers per Debye length^ndim, for a species with
      ``particles_per_cell``.

    Each criterion has a status: ``"pass"`` while its value is within ``warning_fraction``
    of its limit (at most ``warning_fraction * limit`` for an upper limit, at least
    ``limit / warning_fraction`` for the lower limit of ``debye_markers``), ``"warning"``
    from there up to the limit, and ``"failure"`` beyond the limit. Species without density
    or charge take part only in the particle CFL.
    """
    if not (dt > 0.0 and math.isfinite(dt)):
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    if not 0.0 < warning_fraction < 1.0:
        raise ValueError(f"warning_fraction must be in (0, 1), got {warning_fraction}")
    spacings = _spacings(dx, ndim)
    if radial_axis is not None:
        radial_axis = radial_axis_index(len(spacings), radial_axis, what="cell volume")
        if radial_bounds is None:
            raise ValueError(
                "a cylindrical cell volume needs radial_bounds (r_lo, r_hi)"
            )
    results: list[ResolutionResult] = []

    def check(criterion: str, name: str, value: float, limit: float) -> None:
        if criterion in _LOWER_LIMITS:
            if value < limit:
                status = "failure"
            elif value < limit / warning_fraction:
                status = "warning"
            else:
                status = "pass"
        elif value > limit:
            status = "failure"
        elif value > warning_fraction * limit:
            status = "warning"
        else:
            status = "pass"
        results.append(ResolutionResult(criterion, name, value, limit, status))

    debye = total_debye_length(species)
    if debye is not None:
        check("debye_length", "", max(spacings) / debye, debye_length_limit)
    for s in species:
        assert s.mass is not None and s.charge is not None
        if _contributes(s):
            check("plasma_frequency", s.name, s.plasma_frequency * dt, frequency_limit)
        if magnetic_field is not None and s.charge != 0.0:
            check(
                "cyclotron_frequency",
                s.name,
                s.cyclotron_frequency(magnetic_field) * dt,
                frequency_limit,
            )
        speed = _fastest_speed(s, nvel)
        if speed > 0.0:
            check(
                "particle_cfl", s.name, speed * dt / min(spacings), particle_cfl_limit
            )
        if debye is not None and s.particles_per_cell is not None:
            cell = cell_volume(
                spacings,
                radial_axis=radial_axis,
                radial_bounds=radial_bounds,
            )
            check(
                "debye_markers",
                s.name,
                s.particles_per_cell * debye**ndim / cell,
                debye_markers_limit,
            )
    if electromagnetic:
        courant = SPEED_OF_LIGHT * dt * math.sqrt(sum(d**-2 for d in spacings))
        check("light_cfl", "", courant, light_cfl_limit)
    return results


def resolution_issues(
    species: Sequence[Species],
    dx: float | Sequence[float],
    dt: float,
    *,
    ndim: int = 1,
    nvel: int = 3,
    magnetic_field: float | None = None,
    electromagnetic: bool = False,
    debye_length_limit: float = 1.0,
    frequency_limit: float = 0.2,
    particle_cfl_limit: float = 1.0,
    light_cfl_limit: float = 1.0,
    debye_markers_limit: float = 10.0,
    radial_axis: int | None = None,
    radial_bounds: tuple[float, float] | None = None,
) -> list[ResolutionIssue]:
    """Return the resolution criteria that a grid spacing ``dx`` [m] and a time step ``dt`` [s] breach.

    The failures of :func:`resolution_report`, which has the criteria and limits: ``dx`` is
    one spacing or one per axis; ``magnetic_field`` [T] adds ``omega_c dt`` and
    ``electromagnetic`` the light Courant condition. Species without density or charge take
    part only in the particle CFL.
    """
    failures = resolution_report(
        species,
        dx,
        dt,
        ndim=ndim,
        nvel=nvel,
        magnetic_field=magnetic_field,
        electromagnetic=electromagnetic,
        debye_length_limit=debye_length_limit,
        frequency_limit=frequency_limit,
        particle_cfl_limit=particle_cfl_limit,
        light_cfl_limit=light_cfl_limit,
        debye_markers_limit=debye_markers_limit,
        radial_axis=radial_axis,
        radial_bounds=radial_bounds,
    )
    return [
        ResolutionIssue(r.criterion, r.species, r.value, r.limit)
        for r in failures
        if r.status == "failure"
    ]
