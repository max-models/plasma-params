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
    ELECTRON_MASS,
    ELEMENTARY_CHARGE,
    REDUCED_PLANCK_CONSTANT,
    SPEED_OF_LIGHT,
    VACUUM_PERMEABILITY,
    VACUUM_PERMITTIVITY,
)
from plasma_params.domain import radial_axis_index

if TYPE_CHECKING:
    from plasma_params.species import Species


def _is_number(value: Any) -> bool:
    """Return whether ``value`` is a real number (Python or numpy scalar), not an array."""
    return isinstance(value, numbers.Real)


def _number(name: str, value: Any) -> float:
    """Return ``value`` as a finite float, refusing non-numbers and non-finite values."""
    if isinstance(value, bool) or not _is_number(value):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive(name: str, value: Any) -> float:
    """Return ``value`` as a finite float > 0."""
    number = _number(name, value)
    if number <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return number


def _nonzero(name: str, value: Any) -> float:
    """Return ``value`` as a finite float != 0."""
    number = _number(name, value)
    if number == 0.0:
        raise ValueError(f"{name} must be nonzero, got {value!r}")
    return number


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
    """Return the Debye length ``sqrt(eps0 T / (n q^2))`` [m].

    Numbers or arrays (numpy, cupy: anything with ``**`` and ``where``) are taken
    elementwise. The Debye length of several species combines as ``1 / lambda^2 = sum 1
    / lambda_s^2``.

    Parameters
    ----------
    number_density : float or array
        The number density [m^-3].
    temperature : float or array
        The temperature ``k_B T`` [J].
    charge : float, optional
        The charge [C]; by default the elementary charge.

    Returns
    -------
    float or array
        The Debye length: infinite for a zero density or charge, zero for a zero
        temperature.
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

    Parameters
    ----------
    number_density : float or array
        The number density [m^-3].
    charge : float
        The charge [C].
    mass : float
        The mass [kg].

    Returns
    -------
    float or array
        The angular plasma frequency.
    """
    squared = number_density * charge**2 / (VACUUM_PERMITTIVITY * mass)
    if _is_number(squared):
        return math.sqrt(squared)
    return squared**0.5


def cyclotron_frequency(charge: float, mass: float, magnetic_field: float) -> float:
    """Return ``|q| B / m`` [rad/s] for a field of magnitude ``magnetic_field`` [T].

    Parameters
    ----------
    charge : float
        The charge [C]; its sign is dropped.
    mass : float
        The mass [kg].
    magnetic_field : float
        The magnetic field [T]; its sign is dropped.

    Returns
    -------
    float
        The angular cyclotron frequency.
    """
    return abs(charge) * abs(magnetic_field) / mass


def gyroradius(
    speed: float, charge: float, mass: float, magnetic_field: float
) -> float:
    """Return ``speed / omega_c = m speed / (|q| |B|)`` [m].

    Parameters
    ----------
    speed : float
        The speed perpendicular to the magnetic field [m/s], >= 0.
    charge : float
        The charge [C], not 0; its sign is dropped.
    mass : float
        The mass [kg], > 0.
    magnetic_field : float
        The magnetic field [T], not 0; its sign is dropped.

    Returns
    -------
    float
        The gyroradius, 0 for a zero speed.

    Raises
    ------
    ValueError
        If a number is out of its range or not finite.
    TypeError
        If an argument is not a number.
    """
    speed = _number("speed", speed)
    if speed < 0.0:
        raise ValueError(f"speed must be >= 0, got {speed!r}")
    charge = abs(_nonzero("charge", charge))
    mass = _positive("mass", mass)
    magnetic_field = abs(_nonzero("magnetic_field", magnetic_field))
    return mass * speed / (charge * magnetic_field)


def coulomb_logarithm(
    temperature: float,
    number_density: float,
    charge1: float = ELEMENTARY_CHARGE,
    mass1: float = ELECTRON_MASS,
    charge2: float = ELEMENTARY_CHARGE,
    mass2: float = ELECTRON_MASS,
    relative_speed: float | None = None,
) -> float:
    """Return the classical Landau-Spitzer Coulomb logarithm ``ln(b_max / b_min)``.

    The Debye length of the electrons is ``b_max``. ``b_min`` is the larger of the
    90-degree impact parameter ``|q1 q2| / (4 pi eps0 mu V^2)`` and the de Broglie
    wavelength ``hbar / (2 mu V)``, with the reduced mass ``mu`` and the relative speed
    ``V``.

    Parameters
    ----------
    temperature : float
        The temperature ``k_B T`` [J], > 0.
    number_density : float
        The electron number density [m^-3], > 0.
    charge1 : float, optional
        The charge of particle 1 [C], not 0; its sign is dropped. By default the
        elementary charge.
    mass1 : float, optional
        The mass of particle 1 [kg], > 0; by default the electron's.
    charge2 : float, optional
        The charge of particle 2 [C], as `charge1`.
    mass2 : float, optional
        The mass of particle 2 [kg], as `mass1`.
    relative_speed : float, optional
        The relative speed [m/s], > 0; by default the most probable thermal speed
        ``sqrt(2 temperature / mu)``.

    Returns
    -------
    float
        The Coulomb logarithm, > 0.

    Raises
    ------
    ValueError
        If a number is out of its range or not finite, the relative speed is at or above
        the speed of light, or the logarithm is <= 0.
    TypeError
        If an argument is not a number.
    """
    temperature = _positive("temperature", temperature)
    number_density = _positive("number_density", number_density)
    charge1 = abs(_nonzero("charge1", charge1))
    charge2 = abs(_nonzero("charge2", charge2))
    mass1 = _positive("mass1", mass1)
    mass2 = _positive("mass2", mass2)
    reduced_mass = mass1 * mass2 / (mass1 + mass2)
    if relative_speed is None:
        speed = math.sqrt(2.0 * temperature / reduced_mass)
    else:
        speed = _positive("relative_speed", relative_speed)
    if speed >= SPEED_OF_LIGHT:
        raise ValueError(
            f"the relative speed must be below the speed of light, got {speed!r} m/s"
        )
    debye = debye_length(number_density, temperature, ELEMENTARY_CHARGE)
    impact = (
        charge1
        * charge2
        / (4.0 * math.pi * VACUUM_PERMITTIVITY * reduced_mass * speed**2)
    )
    broglie = REDUCED_PLANCK_CONSTANT / (2.0 * reduced_mass * speed)
    result = math.log(debye / max(impact, broglie))
    if result <= 0.0:
        raise ValueError(
            f"the Coulomb logarithm is {result:.3g}; weak coupling needs ln Lambda > 0"
        )
    return result


def plasma_parameter(
    number_density: float,
    temperature: float,
    charge: float = ELEMENTARY_CHARGE,
    *,
    weight: float = 1.0,
) -> float:
    """Return the Debye number, ``(4 pi / 3) n lambda_D^3 / weight``.

    The count of markers in a Debye sphere, also called the plasma parameter ``N_D``.

    Parameters
    ----------
    number_density : float
        The number density of the real particles [m^-3], > 0.
    temperature : float
        The temperature ``k_B T`` [J], > 0.
    charge : float, optional
        The charge [C], not 0; by default the elementary charge.
    weight : float, optional
        The real particles per marker, > 0; the default 1 counts the real particles.

    Returns
    -------
    float
        The Debye number.

    Raises
    ------
    ValueError
        If a number is out of its range or not finite.
    TypeError
        If an argument is not a number.
    """
    number_density = _positive("number_density", number_density)
    temperature = _positive("temperature", temperature)
    charge = abs(_nonzero("charge", charge))
    weight = _positive("weight", weight)
    debye = debye_length(number_density, temperature, charge)
    return (4.0 * math.pi / 3.0) * number_density * debye**3 / weight


def mean_free_path(number_density: float, cross_section: float) -> float:
    """Return the mean free path ``1 / (n sigma)`` [m].

    Parameters
    ----------
    number_density : float
        The number density of the targets [m^-3], > 0.
    cross_section : float
        The cross section [m^2], > 0.

    Returns
    -------
    float
        The mean free path.

    Raises
    ------
    ValueError
        If a number is out of its range or not finite.
    TypeError
        If an argument is not a number.
    """
    number_density = _positive("number_density", number_density)
    cross_section = _positive("cross_section", cross_section)
    return 1.0 / (number_density * cross_section)


def bohm_speed(temperature: float, ion_mass: float) -> float:
    """Return the Bohm speed ``sqrt(T_e / m_i)`` [m/s] for singly charged ions.

    Parameters
    ----------
    temperature : float
        The electron temperature ``k_B T_e`` [J], > 0.
    ion_mass : float
        The ion mass [kg], > 0.

    Returns
    -------
    float
        The Bohm speed.

    Raises
    ------
    ValueError
        If a number is out of its range or not finite.
    TypeError
        If an argument is not a number.
    """
    temperature = _positive("temperature", temperature)
    ion_mass = _positive("ion_mass", ion_mass)
    return math.sqrt(temperature / ion_mass)


def sheath_width(
    number_density: float, temperature: float, charge: float = ELEMENTARY_CHARGE
) -> float:
    """Return the Debye sheath width scale, the Debye length [m].

    Parameters
    ----------
    number_density : float
        The number density [m^-3], > 0.
    temperature : float
        The temperature ``k_B T`` [J], > 0.
    charge : float, optional
        The charge [C], not 0; by default the elementary charge.

    Returns
    -------
    float
        The Debye length.

    Raises
    ------
    ValueError
        If a number is out of its range or not finite.
    TypeError
        If an argument is not a number.
    """
    number_density = _positive("number_density", number_density)
    temperature = _positive("temperature", temperature)
    charge = abs(_nonzero("charge", charge))
    return debye_length(number_density, temperature, charge)


def alfven_speed(magnetic_field: float, mass_density: float) -> float:
    """Return the Alfven speed ``|B| / sqrt(mu0 rho)`` [m/s].

    Parameters
    ----------
    magnetic_field : float
        The magnetic field [T]; its sign is dropped.
    mass_density : float
        The mass density [kg/m^3], > 0.

    Returns
    -------
    float
        The Alfven speed, 0 for a zero field.

    Raises
    ------
    ValueError
        If a number is out of its range or not finite.
    TypeError
        If an argument is not a number.
    """
    magnetic_field = _number("magnetic_field", magnetic_field)
    mass_density = _positive("mass_density", mass_density)
    return abs(magnetic_field) / math.sqrt(VACUUM_PERMEABILITY * mass_density)


def beta(number_density: float, temperature: float, magnetic_field: float) -> float:
    """Return ``n k_B T / (B^2 / (2 mu0))``, the ratio of thermal to magnetic pressure.

    Parameters
    ----------
    number_density : float
        The number density [m^-3], > 0.
    temperature : float
        The temperature ``k_B T`` [J], > 0.
    magnetic_field : float
        The magnetic field [T], not 0; its sign is dropped.

    Returns
    -------
    float
        The plasma beta.

    Raises
    ------
    ValueError
        If a number is out of its range or not finite.
    TypeError
        If an argument is not a number.
    """
    number_density = _positive("number_density", number_density)
    temperature = _positive("temperature", temperature)
    magnetic_field = abs(_nonzero("magnetic_field", magnetic_field))
    thermal_pressure = number_density * temperature
    magnetic_pressure = magnetic_field**2 / (2.0 * VACUUM_PERMEABILITY)
    return thermal_pressure / magnetic_pressure


def lower_hybrid_frequency(
    ion_number_density: float,
    ion_charge: float,
    ion_mass: float,
    magnetic_field: float,
) -> float:
    """Return the lower hybrid frequency ``omega_lh`` [rad/s].

    It follows from ``1 / omega_lh^2 = 1 / (omega_ci omega_ce) + 1 / omega_pi^2``.

    Parameters
    ----------
    ion_number_density : float
        The ion number density [m^-3], > 0.
    ion_charge : float
        The ion charge [C], not 0; its sign is dropped.
    ion_mass : float
        The ion mass [kg], > 0.
    magnetic_field : float
        The magnetic field [T]; its sign is dropped.

    Returns
    -------
    float
        The angular frequency, 0 for a zero field.

    Raises
    ------
    ValueError
        If a number is out of its range or not finite.
    TypeError
        If an argument is not a number.
    """
    density = _positive("ion_number_density", ion_number_density)
    charge = abs(_nonzero("ion_charge", ion_charge))
    mass = _positive("ion_mass", ion_mass)
    magnetic_field = abs(_number("magnetic_field", magnetic_field))
    if magnetic_field == 0.0:
        return 0.0
    omega_ci = cyclotron_frequency(charge, mass, magnetic_field)
    omega_pi = plasma_frequency(density, charge, mass)
    omega_ce = cyclotron_frequency(ELEMENTARY_CHARGE, ELECTRON_MASS, magnetic_field)
    return ((omega_ci * omega_ce) ** -1 + omega_pi**-2) ** -0.5


def upper_hybrid_frequency(
    electron_number_density: float, magnetic_field: float
) -> float:
    """Return ``omega_uh = sqrt(omega_pe^2 + omega_ce^2)`` [rad/s].

    Parameters
    ----------
    electron_number_density : float
        The electron number density [m^-3], > 0.
    magnetic_field : float
        The magnetic field [T]; its sign is dropped.

    Returns
    -------
    float
        The angular frequency, that of the electron plasma for a zero field.

    Raises
    ------
    ValueError
        If a number is out of its range or not finite.
    TypeError
        If an argument is not a number.
    """
    density = _positive("electron_number_density", electron_number_density)
    magnetic_field = abs(_number("magnetic_field", magnetic_field))
    omega_pe = plasma_frequency(density, ELEMENTARY_CHARGE, ELECTRON_MASS)
    omega_ce = cyclotron_frequency(ELEMENTARY_CHARGE, ELECTRON_MASS, magnetic_field)
    return math.hypot(omega_pe, omega_ce)


def _contributes(species: Species) -> bool:
    assert species.charge is not None
    return species.number_density > 0.0 and species.charge != 0.0


def total_debye_length(species: Iterable[Species]) -> float | None:
    """Return ``1 / sqrt(sum n q^2 / (eps0 T))`` over the hot charged species [m].

    Parameters
    ----------
    species : iterable of Species
        The species; those without density, charge or temperature are left out.

    Returns
    -------
    float or None
        The combined Debye length, ``None`` when no species is left.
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


def _relation(criterion: str, value: float, limit: float) -> str:
    """Return how ``value`` stands to ``limit``, as the criterion asks for it."""
    if criterion in _LOWER_LIMITS:
        return "<" if value < limit else ">="
    return ">" if value > limit else "<="


def value_and_limit(value: float, limit: float, digits: int = 3) -> tuple[str, str]:
    """Return both numbers as text, with enough digits to tell them apart.

    Parameters
    ----------
    value : float
        The value of a criterion.
    limit : float
        Its limit.
    digits : int, optional
        The significant digits; more are used where the two would read the same.

    Returns
    -------
    tuple of str
        The value and the limit. They are the same text only if they are equal.

    Examples
    --------
    >>> value_and_limit(0.31234, 1.0), value_and_limit(1.00004, 1.0)
    (('0.312', '1'), ('1.00004', '1'))
    """
    texts = f"{value:.{digits}g}", f"{limit:.{digits}g}"
    while texts[0] == texts[1] and value != limit and digits < 17:
        digits += 1
        texts = f"{value:.{digits}g}", f"{limit:.{digits}g}"
    return texts


@dataclass(frozen=True)
class ResolutionIssue:
    """A breached resolution criterion: its ``value`` is beyond its ``limit``.

    Parameters
    ----------
    criterion : str
        The criterion: ``"debye_length"`` (dx / lambda_D), ``"plasma_frequency"``
        (omega_p dt), ``"cyclotron_frequency"`` (omega_c dt), ``"gyroradius"`` (dx /
        rho), ``"particle_cfl"`` ((|drift| + v_th) dt / dx), ``"light_cfl"`` (c dt
        sqrt(sum 1/dx^2)) or ``"debye_markers"`` (markers per Debye length^ndim, a lower
        limit).
    species : str
        The name of the species, empty for a criterion of the whole plasma.
    value : float
        The value of the criterion.
    limit : float
        The limit it breaches.
    """

    criterion: str
    species: str
    value: float
    limit: float

    @property
    def message(self) -> str:
        """Return the issue as a sentence."""
        who = f"species {self.species!r}: " if self.species else ""
        relation = _relation(self.criterion, self.value, self.limit)
        value, limit = value_and_limit(self.value, self.limit)
        return f"{who}{self.criterion} {value} {relation} {limit}"


@dataclass(frozen=True)
class ResolutionResult:
    """One resolution criterion evaluated against its ``limit``.

    Parameters
    ----------
    criterion : str
        The criterion, as in :class:`ResolutionIssue`.
    species : str
        The name of the species, empty for a criterion of the whole plasma.
    value : float
        The value of the criterion; nan when the field it needs is not known.
    limit : float
        The limit.
    status : str
        ``"pass"`` (inside the warning fraction of the limit), ``"warning"`` (between
        that and the limit, or a value of nan) or ``"failure"`` (beyond the limit).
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
        if math.isnan(self.value):
            return f"{who}{self.criterion} is not known ({self.status})"
        relation = _relation(self.criterion, self.value, self.limit)
        value, limit = value_and_limit(self.value, self.limit)
        return f"{who}{self.criterion} {value} {relation} {limit} ({self.status})"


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
    is the shell between two radii: ``pi (r_hi^2 - r_lo^2)`` times the product of the
    spacings of the other axes.

    Parameters
    ----------
    spacings : float or sequence of float
        The spacing along each axis [m].
    ndim : int, optional
        The number of axes; by default the number of spacings.
    radial_axis : int, optional
        The index of the radial axis; ``None`` for a Cartesian cell.
    radial_bounds : tuple of float, optional
        The radii ``(r_lo, r_hi)`` of the shell [m], needed with `radial_axis`.

    Returns
    -------
    float
        The volume.

    Raises
    ------
    ValueError
        If the spacings, the axis or the radii are missing or out of range.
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


def markers_per_cell(species: Species, volume: float) -> float | None:
    """Return the markers of ``species`` in a cell at its ``number_density``.

    Parameters
    ----------
    species : Species
        The species, with ``particles_per_cell`` or with the ``weight`` of a marker.
    volume : float
        The volume of the cell [m^ndim], such as that of `cell_volume`.

    Returns
    -------
    float or None
        The number of markers; ``None`` for a species that sets neither.
    """
    if species.particles_per_cell is not None:
        return float(species.particles_per_cell)
    if species.weight is None:
        return None
    return species.number_density * volume / species.weight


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
    gyroradius_limit: float = 1.0,
    warning_fraction: float = 0.5,
    unknown_magnetic_field: bool = False,
    radial_axis: int | None = None,
    radial_bounds: tuple[float, float] | None = None,
) -> list[ResolutionResult]:
    """Return every resolution criterion of a grid spacing and a time step.

    Parameters
    ----------
    species : sequence of Species
        The species.
    dx : float or sequence of float
        The grid spacing [m], one value or one per axis.
    dt : float
        The time step [s].
    ndim : int, optional
        The number of axes; default 1.
    nvel : int, optional
        The number of velocity components; default 3.
    magnetic_field : float, optional
        The magnetic field [T], which adds ``omega_c dt`` and ``dx / rho``.
    electromagnetic : bool, optional
        Add the Courant condition of light.
    debye_length_limit : float, optional
        The limit of ``dx / lambda_D``; default 1.
    frequency_limit : float, optional
        The limit of ``omega_p dt`` and ``omega_c dt``; default 0.2.
    particle_cfl_limit : float, optional
        The limit of the cells a marker crosses per step; default 1.
    light_cfl_limit : float, optional
        The limit of the Courant condition of light; default 1.
    debye_markers_limit : float, optional
        The least number of markers per Debye length^ndim; default 10.
    gyroradius_limit : float, optional
        The limit of ``dx / rho``; default 1.
    warning_fraction : float, optional
        The fraction of a limit up to which a criterion passes, between 0 and 1; default
        0.5.
    unknown_magnetic_field : bool, optional
        A field exists but is not known, such as a map in a file: its two criteria are
        listed with value nan and status ``"warning"``. `magnetic_field` cannot be given
        with it.
    radial_axis : int, optional
        The index of the radial axis of a cylindrical grid.
    radial_bounds : tuple of float, optional
        The radii ``(r_lo, r_hi)`` [m] of the cell whose volume counts the markers,
        needed with `radial_axis`.

    Returns
    -------
    list of ResolutionResult
        The criteria, each with its value, limit and status.

    Raises
    ------
    ValueError
        If an argument is out of its range, or `radial_axis` has no `radial_bounds`.

    Notes
    -----
    The criteria of an explicit particle code:

    * the largest ``dx`` resolves the total Debye length (``dx / lambda_D <=
      debye_length_limit``, against the finite-grid instability);
    * ``omega_p dt <= frequency_limit`` for each species, and ``omega_c dt <=
      frequency_limit`` with a magnetic field;
    * with a magnetic field, the largest ``dx`` resolves the gyroradius of each charged
      species (``dx / rho <= gyroradius_limit``, absent at B = 0, for a neutral species, or
      for a species with zero temperature);
    * no marker crosses more than a cell per step: ``(|drift| + v_th) dt / min(dx) <=
      particle_cfl_limit``;
    * for an electromagnetic code, the Courant condition ``c dt sqrt(sum 1/dx^2) <=
      light_cfl_limit``;
    * at least ``debye_markers_limit`` markers per Debye length^ndim, for a species with
      ``particles_per_cell``, or with a ``weight`` and a density.

    A criterion has the status ``"pass"`` while its value is at most ``warning_fraction *
    limit`` for an upper limit, or at least ``limit / warning_fraction`` for the lower limit
    of ``debye_markers``; ``"warning"`` from there up to the limit, and ``"failure"`` beyond
    it. Species without density or charge take part only in the particle CFL.
    """
    if not (dt > 0.0 and math.isfinite(dt)):
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    if not 0.0 < warning_fraction < 1.0:
        raise ValueError(f"warning_fraction must be in (0, 1), got {warning_fraction}")
    if not (gyroradius_limit > 0.0 and math.isfinite(gyroradius_limit)):
        raise ValueError(
            f"gyroradius_limit must be finite and > 0, got {gyroradius_limit}"
        )
    if magnetic_field is not None:
        if unknown_magnetic_field:
            raise ValueError("give magnetic_field or unknown_magnetic_field, not both")
        magnetic_field = _number("magnetic_field", magnetic_field)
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

    cell = cell_volume(spacings, radial_axis=radial_axis, radial_bounds=radial_bounds)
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
            if magnetic_field != 0.0 and s.thermal_speed > 0.0:
                radius = gyroradius(s.thermal_speed, s.charge, s.mass, magnetic_field)
                check(
                    "gyroradius",
                    s.name,
                    max(spacings) / radius,
                    gyroradius_limit,
                )
        if unknown_magnetic_field and s.charge != 0.0:
            unknown = [("cyclotron_frequency", frequency_limit)]
            if s.thermal_speed > 0.0:
                unknown.append(("gyroradius", gyroradius_limit))
            results += [
                ResolutionResult(criterion, s.name, math.nan, limit, "warning")
                for criterion, limit in unknown
            ]
        speed = _fastest_speed(s, nvel)
        if speed > 0.0:
            check(
                "particle_cfl", s.name, speed * dt / min(spacings), particle_cfl_limit
            )
        markers = markers_per_cell(s, cell)
        if debye is not None and markers:
            check(
                "debye_markers",
                s.name,
                markers * debye**ndim / cell,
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
    gyroradius_limit: float = 1.0,
    radial_axis: int | None = None,
    radial_bounds: tuple[float, float] | None = None,
) -> list[ResolutionIssue]:
    """Return the resolution criteria that a grid spacing and a time step breach.

    These are the failures of :func:`resolution_report`, which describes the criteria.

    Parameters
    ----------
    species : sequence of Species
        The species.
    dx : float or sequence of float
        The grid spacing [m], one value or one per axis.
    dt : float
        The time step [s].
    ndim : int, optional
        The number of axes; default 1.
    nvel : int, optional
        The number of velocity components; default 3.
    magnetic_field : float, optional
        The magnetic field [T], which adds ``omega_c dt`` and ``dx / rho``.
    electromagnetic : bool, optional
        Add the Courant condition of light.
    debye_length_limit : float, optional
        The limit of ``dx / lambda_D``; default 1.
    frequency_limit : float, optional
        The limit of ``omega_p dt`` and ``omega_c dt``; default 0.2.
    particle_cfl_limit : float, optional
        The limit of the cells a marker crosses per step; default 1.
    light_cfl_limit : float, optional
        The limit of the Courant condition of light; default 1.
    debye_markers_limit : float, optional
        The least number of markers per Debye length^ndim; default 10.
    gyroradius_limit : float, optional
        The limit of ``dx / rho``; default 1.
    radial_axis : int, optional
        The index of the radial axis of a cylindrical grid.
    radial_bounds : tuple of float, optional
        The radii ``(r_lo, r_hi)`` [m] of the cell whose volume counts the markers,
        needed with `radial_axis`.

    Returns
    -------
    list of ResolutionIssue
        The breached criteria.

    Raises
    ------
    ValueError
        If an argument is out of its range, or `radial_axis` has no `radial_bounds`.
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
        gyroradius_limit=gyroradius_limit,
        radial_axis=radial_axis,
        radial_bounds=radial_bounds,
    )
    return [
        ResolutionIssue(r.criterion, r.species, r.value, r.limit)
        for r in failures
        if r.status == "failure"
    ]
