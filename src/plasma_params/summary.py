"""A case at a glance: its plasma scales, resolution margins and capability problems.

`Case.summary` returns a `CaseSummary`: one row of derived scales per species
(``lambda_D``, ``omega_p``, ``omega_c``, the thermal speed and gyroradius), the cell, the time
step and the end time in those scales with the largest ones that no criterion refuses, the
margins of every resolution criterion (``pass``, ``warning`` or ``failure``), and, when a code is
given, the features the code lacks. A code that has the species and the criteria without a
`Case` makes the same summary with `summarize_species`. It renders as plain text (``str(summary)``,
``summary.text``) and as HTML in a notebook (``summary.html``, ``_repr_html_``).
"""

from __future__ import annotations

import html
import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from typing import TYPE_CHECKING, Any

from plasma_params import scales
from plasma_params.capabilities import Capabilities, capabilities_for
from plasma_params.domain import UniformGrid
from plasma_params.scales import ResolutionResult, value_and_limit
from plasma_params.units import to_unit

if TYPE_CHECKING:
    from plasma_params.case import Case
    from plasma_params.species import Species

#: the columns of the scales table and their units
SCALE_COLUMNS = (
    ("species", ""),
    ("v_th", "m/s"),
    ("lambda_D", "m"),
    ("omega_p", "rad/s"),
    ("omega_c", "rad/s"),
    ("rho_th", "m"),
    ("v_th dt", "m"),
    ("markers/cell", ""),
    ("at least", ""),
)

#: the columns of the settings table
SETTING_COLUMNS = (
    ("setting", ""),
    ("value", ""),
    ("in plasma scales", ""),
    ("at most", ""),
)

#: the criteria that a smaller cell or a smaller time step meets, in proportion
_CELL_CRITERIA = frozenset({"debye_length", "gyroradius"})
_STEP_CRITERIA = frozenset(
    {"plasma_frequency", "cyclotron_frequency", "particle_cfl", "light_cfl"}
)

#: the columns of the margins table
MARGIN_COLUMNS = (
    ("criterion", ""),
    ("species", ""),
    ("value", ""),
    ("limit", ""),
    ("status", ""),
)


@dataclass(frozen=True)
class ScaleRow:
    """The derived scales of one species, in SI units; absent values are ``None``, unknown nan.

    Parameters
    ----------
    species : str
        The name of the species.
    thermal_speed : float
        The thermal speed [m/s].
    debye_length : float
        The Debye length [m].
    plasma_frequency : float
        The plasma frequency [rad/s].
    cyclotron_frequency : float or None
        The cyclotron frequency [rad/s].
    gyroradius : float or None
        The gyroradius at the thermal speed [m].
    thermal_step : float or None
        The way at the thermal speed in one time step [m].
    markers_per_cell : float or None
        The markers per cell at the start.
    least_markers_per_cell : int or None
        The least markers per cell that the criterion ``debye_markers`` takes.
    """

    species: str
    thermal_speed: float
    debye_length: float
    plasma_frequency: float
    cyclotron_frequency: float | None
    gyroradius: float | None
    thermal_step: float | None = None
    markers_per_cell: float | None = None
    least_markers_per_cell: int | None = None


def _number(value: float | None) -> str:
    """Return a scale for the tables: fixed significant digits, ``-`` when absent."""
    if value is None:
        return "-"
    number = float(value)
    if math.isnan(number):
        return "nan"
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    return f"{number:.4g}"


def _at_most(value: float) -> str:
    """Return an upper bound rounded down, so that the text still meets it."""
    if not (math.isfinite(value) and value > 0.0):
        return _number(value)
    number = Decimal(value)
    step = Decimal(1).scaleb(number.adjusted() - 3)
    return _number(float(number.quantize(step, rounding=ROUND_FLOOR)))


def _table(rows: list[list[str]]) -> list[str]:
    """Return rows aligned into plain-text columns."""
    if not rows:
        return []
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return [
        "  ".join(
            cell.ljust(width) for cell, width in zip(row, widths, strict=True)
        ).rstrip()
        for row in rows
    ]


def _html_table(headers: list[str], rows: list[list[str]]) -> str:
    """Return a simple HTML table with escaped headers and cells."""
    head = "".join(f"<th>{html.escape(cell)}</th>" for cell in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


@dataclass(frozen=True)
class CaseSummary:
    """The scales, resolution margins and capability problems of a case.

    Parameters
    ----------
    scales : tuple of ScaleRow, optional
        The scales, one row per species.
    total_debye_length : float, optional
        The combined Debye length [m]; ``None`` without a contributing species.
    margins : tuple of ResolutionResult, optional
        Every criterion of `plasma_params.scales.resolution_report`.
    capability_problems : tuple of str, optional
        The problems of the checked `Capabilities`: ``None`` when no code was checked,
        empty when it fully supports the case.
    code : str, optional
        The name of the checked code.
    dx : tuple of float, optional
        The grid spacing along each axis [m].
    dt : float, optional
        The time step [s].
    duration : float, optional
        The simulated time [s].
    """

    scales: tuple[ScaleRow, ...] = ()
    total_debye_length: float | None = None
    margins: tuple[ResolutionResult, ...] = ()
    capability_problems: tuple[str, ...] | None = None
    code: str | None = None
    dx: tuple[float, ...] | None = None
    dt: float | None = None
    duration: float | None = None

    @property
    def failed(self) -> bool:
        """Return whether a margin fails or the checked code lacks a feature."""
        return any(m.status == "failure" for m in self.margins) or bool(
            self.capability_problems
        )

    def _largest(self, setting: float | None, criteria: frozenset[str]) -> float | None:
        """Return the largest ``setting`` that no criterion of ``criteria`` refuses."""
        bounds = [
            setting * m.limit / m.value
            for m in self.margins
            if setting is not None and m.criterion in criteria and m.value > 0.0
        ]
        return min(bounds, default=None)

    @property
    def largest_dx(self) -> float | None:
        """Return the largest cell [m] that resolves the Debye length and the gyroradii.

        ``None`` without a criterion for it. It holds for the longest side of a cell.
        """
        return self._largest(max(self.dx) if self.dx else None, _CELL_CRITERIA)

    @property
    def largest_dt(self) -> float | None:
        """Return the largest time step [s] that meets every criterion with this cell.

        ``None`` without a criterion for it.
        """
        return self._largest(self.dt, _STEP_CRITERIA)

    def _setting_rows(self) -> list[list[str]]:
        """Return the cell, the time step and the end time against the plasma scales."""
        # an unknown scale is nan, so a comparison with it is false
        fastest = max(
            (row for row in self.scales if row.plasma_frequency > 0.0),
            key=lambda row: row.plasma_frequency,
            default=None,
        )
        rows = []
        if self.dx:
            scale = "-"
            if self.total_debye_length:
                ratio = max(self.dx) / self.total_debye_length
                scale = f"{_number(ratio)} Debye lengths"
            bound = self.largest_dx
            most = "-" if bound is None else f"{_at_most(bound)} m"
            sides = " x ".join(_number(side) for side in self.dx)
            rows.append(["cell", f"{sides} m", scale, most])
        if self.dt is not None:
            scale = "-"
            if fastest is not None:
                phase = _number(fastest.plasma_frequency * self.dt)
                scale = f"{phase} / omega_p ({fastest.species})"
            bound = self.largest_dt
            most = "-" if bound is None else f"{_at_most(bound)} s"
            rows.append(["time step", f"{_number(self.dt)} s", scale, most])
        if self.duration is not None:
            scale = "-"
            if fastest is not None:
                periods = fastest.plasma_frequency * self.duration / (2.0 * math.pi)
                scale = f"{_number(periods)} plasma periods ({fastest.species})"
            rows.append(["simulated time", f"{_number(self.duration)} s", scale, "-"])
        return rows

    def _tables(self) -> list[tuple[str, list[str], list[list[str]]]]:
        """Return the title, the headers and the rows of each table."""
        scale_rows = [
            [
                row.species,
                _number(row.thermal_speed),
                _number(row.debye_length),
                _number(row.plasma_frequency),
                _number(row.cyclotron_frequency),
                _number(row.gyroradius),
                _number(row.thermal_step),
                _number(row.markers_per_cell),
                _number(row.least_markers_per_cell),
            ]
            for row in self.scales
        ]
        margin_rows = [
            [
                m.criterion,
                m.species or "-",
                *value_and_limit(m.value, m.limit, digits=4),
                m.status,
            ]
            for m in self.margins
        ]
        tables: list[tuple[str, tuple[tuple[str, str], ...], list[list[str]]]]
        tables = [("Plasma scales", SCALE_COLUMNS, scale_rows)]
        settings = self._setting_rows()
        if settings:
            tables.append(("Settings", SETTING_COLUMNS, settings))
        tables.append(("Resolution margins", MARGIN_COLUMNS, margin_rows))
        return [
            (
                title,
                [f"{name} [{unit}]" if unit else name for name, unit in columns],
                rows,
            )
            for title, columns, rows in tables
        ]

    def _debye_line(self) -> str | None:
        """Return the line about the combined Debye length."""
        if self.total_debye_length is None:
            return None
        return f"total Debye length: {_number(self.total_debye_length)} m"

    @property
    def text(self) -> str:
        """Return the summary as plain text tables."""
        lines: list[str] = []
        for title, headers, rows in self._tables():
            lines += ["", title, *(_table([headers, *rows]) if rows else ["(none)"])]
            debye = self._debye_line()
            if title == "Plasma scales" and debye is not None:
                lines.append(debye)
        if self.capability_problems is not None:
            title = f"Capabilities ({self.code})" if self.code else "Capabilities"
            lines += ["", title]
            if self.capability_problems:
                lines += [f"  - {problem}" for problem in self.capability_problems]
            else:
                lines.append("all supported")
        return "\n".join(lines[1:])

    @property
    def html(self) -> str:
        """Return the summary as HTML tables for notebooks."""
        parts = ['<div class="plasma-params-summary">']
        for title, headers, rows in self._tables():
            parts.append(f"<h3>{title}</h3>")
            parts.append(_html_table(headers, rows) if rows else "<p>(none)</p>")
            debye = self._debye_line()
            if title == "Plasma scales" and debye is not None:
                parts.append(f"<p>{debye}</p>")
        if self.capability_problems is not None:
            title = f"Capabilities ({self.code})" if self.code else "Capabilities"
            parts.append(f"<h3>{html.escape(title)}</h3>")
            if self.capability_problems:
                items = "".join(
                    f"<li>{html.escape(problem)}</li>"
                    for problem in self.capability_problems
                )
                parts.append(f"<ul>{items}</ul>")
            else:
                parts.append("<p>all supported</p>")
        parts.append("</div>")
        return "".join(parts)

    def _repr_html_(self) -> str:
        """Return :attr:`html` for Jupyter notebooks."""
        return self.html

    def __str__(self) -> str:
        """Return :attr:`text`."""
        return self.text


def _coerce_dx(dx: Any, ndim: int) -> float | tuple[float, ...]:
    """Return ``dx`` in metres, checking its count, sign and finiteness."""
    value = to_unit(dx, "m", "dx")
    if isinstance(value, tuple):
        if any(not isinstance(item, (int, float)) for item in value):
            raise ValueError(f"dx must be a number or a list of numbers, got {dx!r}")
        values = tuple(float(item) for item in value)
        if len(values) != ndim:
            raise ValueError(f"dx needs 1 or {ndim} values, got {len(values)}")
        if not all(math.isfinite(item) and item > 0.0 for item in values):
            raise ValueError(f"dx must be finite and > 0, got {list(values)}")
        return values
    number = float(value)
    if not (math.isfinite(number) and number > 0.0):
        raise ValueError(f"dx must be finite and > 0, got {number}")
    return number


def _coerce_time(value: Any, name: str) -> float:
    """Return a time ``value`` in seconds, finite and > 0."""
    converted = to_unit(value, "s", name)
    if isinstance(converted, tuple):
        raise ValueError(f"{name} must be one number, got {value!r}")
    number = float(converted)
    if not (math.isfinite(number) and number > 0.0):
        raise ValueError(f"{name} must be finite and > 0, got {number}")
    return number


def _coerce_field(value: Any) -> float:
    """Return a magnetic field ``value`` in tesla, finite."""
    converted = to_unit(value, "T", "magnetic_field")
    if isinstance(converted, tuple):
        raise ValueError(f"magnetic_field must be one number, got {value!r}")
    number = float(converted)
    if not math.isfinite(number):
        raise ValueError(f"magnetic_field must be finite, got {number}")
    return number


def summarize_species(
    species: Sequence[Species],
    margins: Sequence[ResolutionResult] = (),
    *,
    dx: Sequence[float] | None = None,
    dt: float | None = None,
    duration: float | None = None,
    magnetic_field: float | None = None,
    cell_volume: float | None = None,
    capability_problems: Sequence[str] | None = None,
    code: str | None = None,
) -> CaseSummary:
    """Return the `CaseSummary` of species on a grid, for a code that has no `Case`.

    Parameters
    ----------
    species : sequence of Species
        The species.
    margins : sequence of ResolutionResult, optional
        The criteria (`plasma_params.scales.resolution_report`) of this ``dx`` and ``dt``.
    dx : sequence of float, optional
        The grid spacing along each axis [m].
    dt : float, optional
        The time step [s].
    duration : float, optional
        The simulated time [s].
    magnetic_field : float, optional
        The magnetic field [T], nan where it is not known.
    cell_volume : float, optional
        The volume of a cell [m^ndim], for the markers per cell of a species that has a
        ``weight`` instead. Default: the product of ``dx``.
    capability_problems : sequence of str, optional
        The features that the code lacks.
    code : str, optional
        The name of the code.

    Returns
    -------
    CaseSummary
        The summary.
    """
    least = {
        m.species: m.limit / m.value
        for m in margins
        if m.criterion == "debye_markers" and m.value > 0.0
    }
    volume = cell_volume
    if volume is None and dx is not None:
        volume = math.prod(dx)
    rows: list[ScaleRow] = []
    for each in species:
        assert each.charge is not None and each.mass is not None
        omega_c = None
        rho = None
        if magnetic_field is not None and math.isnan(magnetic_field):
            if each.charge != 0.0:
                omega_c = math.nan
                rho = math.nan if each.thermal_speed > 0.0 else None
            else:
                omega_c = 0.0
        elif magnetic_field is not None:
            omega_c = scales.cyclotron_frequency(each.charge, each.mass, magnetic_field)
            if (
                magnetic_field != 0.0
                and each.charge != 0.0
                and each.thermal_speed > 0.0
            ):
                rho = scales.gyroradius(
                    each.thermal_speed, each.charge, each.mass, magnetic_field
                )
        markers = scales.markers_per_cell(each, math.nan if volume is None else volume)
        rows.append(
            ScaleRow(
                species=each.name,
                thermal_speed=each.thermal_speed,
                debye_length=each.debye_length,
                plasma_frequency=each.plasma_frequency,
                cyclotron_frequency=omega_c,
                gyroradius=rho,
                thermal_step=None if dt is None else each.thermal_speed * dt,
                markers_per_cell=markers,
                least_markers_per_cell=(
                    None
                    if markers is None or math.isnan(markers) or each.name not in least
                    # a whole number; the last bits must not add one more
                    else math.ceil(markers * least[each.name] * (1.0 - 1e-12))
                ),
            )
        )
    return CaseSummary(
        scales=tuple(rows),
        total_debye_length=scales.total_debye_length(species),
        margins=tuple(margins),
        capability_problems=(
            None if capability_problems is None else tuple(capability_problems)
        ),
        code=code,
        dx=None if dx is None else tuple(float(side) for side in dx),
        dt=dt,
        duration=duration,
    )


def summarize(
    case: Case,
    code: Capabilities | str | None = None,
    *,
    dx: float | Sequence[float] | str | None = None,
    dt: float | str | None = None,
    magnetic_field: float | str | None = None,
    electromagnetic: bool = False,
    radial_axis: int | None = None,
    **options: Any,
) -> CaseSummary:
    """Return the `CaseSummary` of ``case``.

    When ``dx`` or ``dt`` is neither given nor known from the case, the margins are
    empty.

    Parameters
    ----------
    case : Case
        The case.
    code : Capabilities or str, optional
        The code to check, a profile or its name (`capabilities_for`); without one the
        summary leaves capability problems out.
    dx : float, str or sequence, optional
        The grid spacing [m], also with a unit; by default the node spacing of a
        `UniformGrid` domain.
    dt : float or str, optional
        The time step [s], also with a unit; by default the timing's.
    magnetic_field : float or str, optional
        The magnetic field [T], also with a unit, which adds the cyclotron frequency,
        the gyroradius and their criteria (nan for a field that is not known here). By
        default the largest ``|B|`` of the case's ``external_field``.
    electromagnetic : bool, optional
        Add the Courant condition of light.
    radial_axis : int, optional
        The index of the radial axis of a cylindrical domain; by default that of an
        `Axis` face.
    **options : object
        Further arguments of `plasma_params.scales.resolution_report` (limits,
        ``warning_fraction``).

    Returns
    -------
    CaseSummary
        The summary.

    Raises
    ------
    ValueError
        If `code` is not known or a number is out of its range.
    TypeError
        If `code` is neither a profile nor a name.
    """
    profile: Capabilities | None
    if isinstance(code, str):
        profile = capabilities_for(code)
    elif code is not None and not isinstance(code, Capabilities):
        raise TypeError(f"code must be a Capabilities profile or name, got {code!r}")
    else:
        profile = code
    parsed_dx = None if dx is None else _coerce_dx(dx, case.domain.ndim)
    parsed_dt = None if dt is None else _coerce_time(dt, "dt")
    parsed_field = None if magnetic_field is None else _coerce_field(magnetic_field)
    if parsed_dt is None and case.timing is not None:
        parsed_dt = case.timing.dt
    margin_dx = parsed_dx
    if margin_dx is None and isinstance(case.domain, UniformGrid):
        margin_dx = case.domain.node_spacing(case.field_bcs)
    margins: tuple[ResolutionResult, ...] = ()
    if margin_dx is not None and parsed_dt is not None:
        margins = tuple(
            case.resolution_report(
                margin_dx,
                parsed_dt,
                radial_axis=radial_axis,
                magnetic_field=parsed_field,
                electromagnetic=electromagnetic,
                **options,
            )
        )
    dx_of_axes = None
    if margin_dx is not None:
        dx_of_axes = (
            (margin_dx,) * case.domain.ndim
            if isinstance(margin_dx, (int, float))
            else tuple(margin_dx)
        )
    return summarize_species(
        case.species,
        margins,
        dx=dx_of_axes,
        dt=parsed_dt,
        duration=None if case.timing is None else case.timing.duration,
        magnetic_field=(
            case.max_magnetic_field() if parsed_field is None else parsed_field
        ),
        cell_volume=(
            # the cells of a cylindrical domain differ from radius to radius
            math.nan if case.domain.coordinates == "cylindrical" else None
        ),
        capability_problems=None if profile is None else profile.problems(case),
        code=None if profile is None else profile.code,
    )
