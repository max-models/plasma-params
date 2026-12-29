"""A case at a glance: its plasma scales, resolution margins and capability problems.

`Case.summary` returns a `CaseSummary`: one row of derived scales per species
(``lambda_D``, ``omega_p``, ``omega_c``, the thermal speed and gyroradius), the margins of
every resolution criterion (``pass``, ``warning`` or ``failure``), and, when a code is
given, the features the code lacks. It renders as plain text (``str(summary)``,
``summary.text``) and as HTML in a notebook (``summary.html``, ``_repr_html_``).
"""

from __future__ import annotations

import html
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from plasma_params import scales
from plasma_params.capabilities import Capabilities, capabilities_for
from plasma_params.domain import UniformGrid
from plasma_params.scales import ResolutionResult
from plasma_params.units import to_unit

if TYPE_CHECKING:
    from plasma_params.case import Case

#: the columns of the scales table and their units
SCALE_COLUMNS = (
    ("species", ""),
    ("v_th", "m/s"),
    ("lambda_D", "m"),
    ("omega_p", "rad/s"),
    ("omega_c", "rad/s"),
    ("rho_th", "m"),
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
    """

    species: str
    thermal_speed: float
    debye_length: float
    plasma_frequency: float
    cyclotron_frequency: float | None
    gyroradius: float | None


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
    """

    scales: tuple[ScaleRow, ...] = ()
    total_debye_length: float | None = None
    margins: tuple[ResolutionResult, ...] = ()
    capability_problems: tuple[str, ...] | None = None
    code: str | None = None

    @property
    def failed(self) -> bool:
        """Return whether a margin fails or the checked code lacks a feature."""
        return any(m.status == "failure" for m in self.margins) or bool(
            self.capability_problems
        )

    @property
    def text(self) -> str:
        """Return the summary as plain text tables."""
        scale_rows = [
            [
                row.species,
                _number(row.thermal_speed),
                _number(row.debye_length),
                _number(row.plasma_frequency),
                _number(row.cyclotron_frequency),
                _number(row.gyroradius),
            ]
            for row in self.scales
        ]
        headers = [f"{name} [{unit}]" if unit else name for name, unit in SCALE_COLUMNS]
        lines = ["Plasma scales"]
        if scale_rows:
            lines += _table([headers, *scale_rows])
        else:
            lines.append("(none)")
        if self.total_debye_length is not None:
            lines.append(f"total Debye length: {_number(self.total_debye_length)} m")
        lines += ["", "Resolution margins"]
        if self.margins:
            margin_rows = [
                [
                    m.criterion,
                    m.species or "-",
                    _number(m.value),
                    _number(m.limit),
                    m.status,
                ]
                for m in self.margins
            ]
            lines += _table(
                [["criterion", "species", "value", "limit", "status"], *margin_rows]
            )
        else:
            lines.append("(none)")
        if self.capability_problems is not None:
            title = f"Capabilities ({self.code})" if self.code else "Capabilities"
            lines += ["", title]
            if self.capability_problems:
                lines += [f"  - {problem}" for problem in self.capability_problems]
            else:
                lines.append("all supported")
        return "\n".join(lines)

    @property
    def html(self) -> str:
        """Return the summary as HTML tables for notebooks."""
        scale_headers = [
            f"{name} [{unit}]" if unit else name for name, unit in SCALE_COLUMNS
        ]
        scale_rows = [
            [
                row.species,
                _number(row.thermal_speed),
                _number(row.debye_length),
                _number(row.plasma_frequency),
                _number(row.cyclotron_frequency),
                _number(row.gyroradius),
            ]
            for row in self.scales
        ]
        parts = ['<div class="plasma-params-summary">', "<h3>Plasma scales</h3>"]
        if scale_rows:
            parts.append(_html_table(scale_headers, scale_rows))
        else:
            parts.append("<p>(none)</p>")
        if self.total_debye_length is not None:
            parts.append(
                f"<p>total Debye length: {_number(self.total_debye_length)} m</p>"
            )
        parts.append("<h3>Resolution margins</h3>")
        if self.margins:
            margin_rows = [
                [
                    m.criterion,
                    m.species or "-",
                    _number(m.value),
                    _number(m.limit),
                    m.status,
                ]
                for m in self.margins
            ]
            parts.append(
                _html_table(
                    [name for name, _ in MARGIN_COLUMNS],
                    margin_rows,
                )
            )
        else:
            parts.append("<p>(none)</p>")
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
    field = parsed_field if parsed_field is not None else case.max_magnetic_field()
    rows: list[ScaleRow] = []
    for species in case.species:
        assert species.charge is not None and species.mass is not None
        omega_c = None
        rho = None
        if field is not None and math.isnan(field):
            if species.charge != 0.0:
                omega_c = math.nan
                rho = math.nan if species.thermal_speed > 0.0 else None
            else:
                omega_c = 0.0
        elif field is not None:
            omega_c = scales.cyclotron_frequency(species.charge, species.mass, field)
            if field != 0.0 and species.charge != 0.0 and species.thermal_speed > 0.0:
                rho = scales.gyroradius(
                    species.thermal_speed,
                    species.charge,
                    species.mass,
                    field,
                )
        rows.append(
            ScaleRow(
                species=species.name,
                thermal_speed=species.thermal_speed,
                debye_length=species.debye_length,
                plasma_frequency=species.plasma_frequency,
                cyclotron_frequency=omega_c,
                gyroradius=rho,
            )
        )
    problems = None if profile is None else tuple(profile.problems(case))
    return CaseSummary(
        scales=tuple(rows),
        total_debye_length=scales.total_debye_length(case.species),
        margins=margins,
        capability_problems=problems,
        code=None if profile is None else profile.code,
    )
