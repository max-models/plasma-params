"""Boundary condition params helpers for simulation parameter parsing and generation."""

from __future__ import annotations

from typing import Literal

import astropy.units as u
import numpy as np

from plasma_params._types import Array, ConfigDict, ConfigValue
from plasma_params.units import parse_quantity, to_unit, with_unit

BCTypeField = Literal["dirichlet", "neumann", "periodic"]
BCTypeParticle = Literal["kill", "reflect", "periodic", "reinject"]
AXES = ("x", "y", "z")


def _is_number(value: ConfigValue) -> bool:
    """Return whether ``value`` is a plain number (not an expression)."""
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


class SymbolicSpaceFunction:
    """Evaluate a symbolic expression of space, and optionally time, in SI units.

    The expression may use ``x``, ``y``, ``z`` and ``t``.  A ``t`` dependence
    makes the value time dependent, for example an RF-driven electrode
    ``"450 * sin(2 * pi * 13.56e6 * t)"``; ``t`` is always in seconds.

    ``expression`` may also be an astropy Quantity, e.g. ``5 * u.kV``: a
    constant, converted to ``unit`` (or kept in its own unit without one).
    """

    def __init__(
        self,
        expression: ConfigValue,
        unit: ConfigValue = None,
        variables: ConfigValue = None,
    ) -> None:
        """Initialize the symbolic space function instance."""
        if isinstance(expression, u.Quantity):
            if unit is None:
                unit = str(expression.unit)
            expression = to_unit(expression, unit, "value")
        self._expression = expression
        self._unit = unit
        self._variables = variables
        if unit is None:
            self._expr_factor = 1.0
        else:
            self._expr_factor = u.Quantity(1.0, unit).si.value

        self._si_factors = {"x": 1.0, "y": 1.0, "z": 1.0, "t": 1.0}
        if variables is not None:
            for variable_name, variable in variables.items():
                assert variable_name in ["x", "y", "z", "t"]
                var_unit = variable["unit"]
                factor = u.Quantity(1.0, var_unit).si.value
                self._si_factors[variable_name] = 1.0 / factor
        # sympy only for a condition given as an expression: it takes 0.2 s to import
        import sympy as sp

        expr = sp.sympify(self._expression)
        x, y, z, t = sp.symbols("x y z t")
        self._is_time_dependent = t in expr.free_symbols
        self._f = sp.lambdify((x, y, z, t), expr, modules=["numpy"])

    def evaluate(
        self,
        x: Array | None = None,
        y: Array | None = None,
        z: Array | None = None,
        t: Array | None = None,
    ) -> ConfigValue:
        """Evaluate the configured expression or boundary condition."""
        return (
            self._f(
                x * self._si_factors["x"] if x is not None else None,
                y * self._si_factors["y"] if y is not None else None,
                z * self._si_factors["z"] if z is not None else None,
                t * self._si_factors["t"] if t is not None else 0.0,
            )
            * self._expr_factor
        )

    @property
    def is_time_dependent(self) -> bool:
        """Return whether the expression depends on time."""
        return self._is_time_dependent

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form (``value`` or ``func``)."""
        if self._variables is None and _is_number(self._expression):
            return {"value": with_unit(float(self._expression), self._unit or "")}
        func: ConfigDict = {"expression": str(self._expression), "unit": self._unit}
        if self._variables is not None:
            func["variables"] = self._variables
        return {"func": func}


class FaceProfile:
    """A face value tabulated along one coordinate, linear between the points.

    ``coordinate`` is the axis the value varies along on the face (``"x"``, ``"y"`` or
    ``"z"``), ``points`` [m] the increasing positions on it and ``values`` the values
    there in ``unit``; beyond the ends the value of the nearer end. The table can
    change during a run (`update`), e.g. the potential a beam-optics code returns for
    the face (a beam-optics code); it counts as time
    dependent, so the field solvers read it again before every solve.
    """

    def __init__(
        self,
        coordinate: str,
        points: Array,
        values: Array,
        unit: str | None = "V",
    ) -> None:
        """Check and store the table."""
        if coordinate not in AXES:
            raise ValueError(f"a profile varies along x, y or z, got {coordinate!r}")
        points = np.asarray(points, dtype=float).ravel()
        if points.size < 2 or np.any(np.diff(points) <= 0.0):
            raise ValueError("a profile needs two or more increasing points")
        self.coordinate = coordinate
        self.points = points
        self.unit = unit
        self._factor = 1.0 if not unit else u.Quantity(1.0, unit).si.value
        self.values = np.zeros_like(points)
        self.update(values)

    def update(self, values: Array) -> None:
        """Replace the values (in `unit`, one per point)."""
        values = np.asarray(values, dtype=float).ravel()
        if values.shape != self.points.shape:
            raise ValueError(
                f"a profile of {self.points.size} points needs as many values, "
                f"got {values.size}"
            )
        self.values = values

    def evaluate(
        self,
        x: Array | None = None,
        y: Array | None = None,
        z: Array | None = None,
        t: Array | None = None,
    ) -> Array:
        """Return the value [SI] at the points, interpolated along `coordinate`."""
        position = {"x": x, "y": y, "z": z}[self.coordinate]
        if position is None:
            raise ValueError(f"the profile needs the {self.coordinate} coordinate")
        position = np.asarray(position, dtype=float)
        return np.interp(position, self.points, self.values) * self._factor

    @property
    def is_time_dependent(self) -> bool:
        """Return ``True``: `update` may change the values at any step."""
        return True

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form, ``{"profile": {...}}``."""
        return {
            "profile": {
                "coordinate": self.coordinate,
                "points": self.points.tolist(),
                "values": self.values.tolist(),
                "unit": self.unit,
            }
        }

    @classmethod
    def from_dict(cls, params: ConfigDict, unit: str = "V") -> FaceProfile:
        """Create the profile from ``{coordinate, points [m], values, unit}``."""
        return cls(
            params["coordinate"],
            params["points"],
            params["values"],
            params.get("unit", unit),
        )


class FieldBoundaryCondition:
    """Represent a single field boundary condition."""

    def __init__(
        self,
        bc_type: BCTypeField,
        value: SymbolicSpaceFunction | FaceProfile | None = None,
    ) -> None:
        """Initialize the field boundary condition instance."""
        if value is None:
            assert bc_type == "periodic", "BC must have a value unless it's periodic!"
        self._value = value
        self._bc_type: BCTypeField = bc_type

    @staticmethod
    def dirichlet(
        value: float | str = 0.0,
        unit: str = "V",
        variables: dict | None = None,
    ) -> FieldBoundaryCondition:
        """Return a Dirichlet condition: a potential or an expression of x, y, z, t.

        ``value`` is a number or expression in ``unit``, or a Quantity such as
        ``5 * u.kV``. ``variables`` gives the units of the coordinates in an expression,
        e.g. ``{"y": {"unit": "mm"}}``; they default to SI.
        """
        return FieldBoundaryCondition(
            "dirichlet",
            SymbolicSpaceFunction(expression=value, unit=unit, variables=variables),
        )

    @staticmethod
    def neumann(
        normal_derivative: float | str = 0.0,
        unit: str = "V/m",
        variables: dict | None = None,
    ) -> FieldBoundaryCondition:
        """Return a Neumann condition on the normal derivative of the potential."""
        return FieldBoundaryCondition(
            "neumann",
            SymbolicSpaceFunction(
                expression=normal_derivative, unit=unit, variables=variables
            ),
        )

    @staticmethod
    def periodic() -> FieldBoundaryCondition:
        """Return a periodic condition."""
        return FieldBoundaryCondition("periodic")

    @staticmethod
    def profile(
        coordinate: str, points: Array, values: Array, unit: str = "V"
    ) -> FieldBoundaryCondition:
        """Return a Dirichlet condition tabulated along ``coordinate`` (`FaceProfile`).

        ``points`` [m] increase; ``values`` are in ``unit``, one per point.
        """
        return FieldBoundaryCondition(
            "dirichlet", FaceProfile(coordinate, points, values, unit)
        )

    def evaluate(
        self,
        x: Array | None = None,
        y: Array | None = None,
        z: Array | None = None,
        t: Array | None = None,
    ) -> ConfigValue:
        """Evaluate the configured expression or boundary condition."""
        return self.value.evaluate(x=x, y=y, z=z, t=t)

    @property
    def is_time_dependent(self) -> bool:
        """Return whether this boundary value depends on time."""
        return self._value is not None and self._value.is_time_dependent

    @property
    def value(self) -> SymbolicSpaceFunction | FaceProfile:
        """Return the boundary condition value (a periodic boundary has none)."""
        if self._value is None:
            raise ValueError("a periodic boundary condition has no value")
        return self._value

    @property
    def bc_type(self) -> BCTypeField:
        """Return the boundary condition type."""
        return self._bc_type


class FieldBCs:
    """Collect field boundary conditions for each simulated axis."""

    def __init__(
        self,
        x_lower: FieldBoundaryCondition,
        x_upper: FieldBoundaryCondition,
        y_lower: FieldBoundaryCondition | None = None,
        y_upper: FieldBoundaryCondition | None = None,
        z_lower: FieldBoundaryCondition | None = None,
        z_upper: FieldBoundaryCondition | None = None,
    ) -> None:
        """Initialize the field b cs instance."""
        self._dirs = ["x"]
        self._bc_dict = {
            "x": {"min": x_lower, "max": x_upper},
        }

        if y_lower is None:
            assert y_upper is None
        else:
            assert y_upper is not None
            self._dirs.append("y")
            self._bc_dict["y"] = {"min": y_lower, "max": y_upper}

        if z_lower is None:
            assert z_upper is None
        else:
            assert z_upper is not None
            assert "y" in self._dirs, "y BC must exist to add z BC!"
            self._dirs.append("z")
            self._bc_dict["z"] = {"min": z_lower, "max": z_upper}

    @staticmethod
    def uniform(
        ndim: int,
        lower: FieldBoundaryCondition,
        upper: FieldBoundaryCondition | None = None,
    ) -> FieldBCs:
        """Return ``lower`` on every lower face and ``upper`` (default: ``lower``)."""
        upper = lower if upper is None else upper
        sides = {}
        for axis in AXES[:ndim]:
            sides[f"{axis}_lower"] = lower
            sides[f"{axis}_upper"] = upper
        return FieldBCs(**sides)

    @staticmethod
    def grounded(ndim: int) -> FieldBCs:
        """Return 0 V on every face."""
        return FieldBCs.uniform(ndim, FieldBoundaryCondition.dirichlet(0.0))

    @staticmethod
    def periodic(ndim: int) -> FieldBCs:
        """Return periodic conditions on every axis."""
        return FieldBCs.uniform(ndim, FieldBoundaryCondition.periodic())

    @property
    def ndim(self) -> int:
        """Return the number of axes with conditions."""
        return len(self._dirs)

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form, the inverse of :meth:`from_dict`."""
        params: ConfigDict = {}
        for axis in self._dirs:
            lower, upper = self._bc_dict[axis]["min"], self._bc_dict[axis]["max"]
            if lower.bc_type == "periodic":
                params[axis] = {"type": "periodic"}
                continue
            entry: ConfigDict = {"type": lower.bc_type}
            for key, bc in (("min", lower), ("max", upper)):
                side = bc.value.to_dict()
                if bc.bc_type != lower.bc_type:
                    side["type"] = bc.bc_type
                entry[key] = side["value"] if list(side) == ["value"] else side
            params[axis] = entry
        return params

    @staticmethod
    def from_dict(bcs_dict: dict, verbose: bool = False) -> FieldBCs:
        """Create the conditions from their configuration-file form.

        Per axis a ``type`` and the ``min`` and ``max`` sides, each a value
        (``5 kV``, or a number in V, V/m for Neumann), ``{value: ..., type:
        ...}`` for a side of another type, ``{func: {expression, unit,
        variables}}`` for an expression of x, y, z and t, or ``{profile:
        {coordinate, points, values, unit}}`` for a tabulated value (`FaceProfile`)::

            x: {type: dirichlet, min: 0 V, max: 5 kV}
            y: {type: periodic}
        """
        parsed: dict[str, dict[str, FieldBoundaryCondition]] = {}

        for direction, item in bcs_dict.items():
            # The axis ``type`` applies to both sides unless a side carries
            # its own ``type`` (e.g. a Neumann plasma face opposite a
            # Dirichlet extraction face).
            bc_type = item.get("type")
            if bc_type is None:
                bc_type = next(
                    (
                        item[key]["type"]
                        for key in ("min", "max")
                        if key in item and "type" in item[key]
                    ),
                    None,
                )
            if bc_type is None:
                raise ValueError(f"field boundary '{direction}' needs a type")
            parsed[direction] = {}

            if bc_type in {"dirichlet", "neumann"}:
                assert "min" in item and "max" in item

                for key in ("min", "max"):
                    bc_def = item[key]
                    if not isinstance(bc_def, dict):
                        # a bare value, e.g. ``min: 5 kV``
                        bc_def = {"value": bc_def}
                    side_type = bc_def.get("type", bc_type)
                    if side_type not in {"dirichlet", "neumann"}:
                        raise ValueError(
                            f"field boundary '{direction}/{key}': a side of a "
                            f"{bc_type} axis must be dirichlet or neumann, got {side_type!r}"
                        )

                    if "profile" in bc_def:
                        parsed[direction][key] = FieldBoundaryCondition(
                            value=FaceProfile.from_dict(
                                bc_def["profile"],
                                "V/m" if side_type == "neumann" else "V",
                            ),
                            bc_type=side_type,
                        )
                        continue

                    if "value" in bc_def:
                        if "unit" in bc_def:
                            raise ValueError(
                                f"field boundary '{direction}/{key}': write the "
                                "value with its unit, e.g. value: 5 kV"
                            )
                        # A number is in V (V/m for Neumann); a string such as
                        # "5 kV" keeps its own unit, which scales the value.
                        expression = bc_def["value"]
                        if isinstance(expression, str):
                            expression = parse_quantity(expression)
                        unit = (
                            None
                            if isinstance(expression, u.Quantity)
                            else ("V/m" if side_type == "neumann" else "V")
                        )
                        variables = None

                    elif "func" in bc_def:
                        func = bc_def["func"]
                        expression = func["expression"]
                        unit = func["unit"]
                        # Variables only need declaring when their unit is not
                        # SI; "t" is always seconds.
                        variables = func.get("variables")

                    else:
                        raise ValueError("Dirichlet BC must define value or func")

                    value = SymbolicSpaceFunction(
                        expression=expression,
                        unit=unit,
                        variables=variables,
                    )

                    parsed[direction][key] = FieldBoundaryCondition(
                        value=value,
                        bc_type=side_type,
                    )

            elif bc_type == "periodic":
                for key in ("min", "max"):
                    parsed[direction][key] = FieldBoundaryCondition(
                        value=None,
                        bc_type=bc_type,
                    )

            else:
                raise NotImplementedError(
                    "Only dirichlet, neumann and periodic BCs are supported",
                )

        # Extract per-axis BCs
        x = parsed.get("x", {})
        y = parsed.get("y", {})
        z = parsed.get("z", {})

        return FieldBCs(
            x_lower=x.get("min"),  # pyright: ignore[reportArgumentType]
            x_upper=x.get("max"),  # pyright: ignore[reportArgumentType]
            y_lower=y.get("min"),
            y_upper=y.get("max"),
            z_lower=z.get("min"),
            z_upper=z.get("max"),
        )

    def get_bc(self, dir: str, side: str) -> FieldBoundaryCondition:
        """Return a boundary condition for one side of one axis."""
        assert dir in self._dirs
        return self._bc_dict[dir][side]

    def get_field_bc_type(self, dir: str, side: str) -> BCTypeField:
        """Return the field boundary condition type."""
        assert dir in self._dirs
        return self.get_bc(dir=dir, side=side).bc_type

    def get_field_bc(self, dir: str, side: str) -> FieldBoundaryCondition:
        """Return a field boundary condition for one side of one axis."""
        assert dir in self._dirs
        assert side in ["min", "max"]
        return self.get_bc(dir=dir, side=side)


class ParticleBoundaryCondition:
    """Represent a single particle boundary condition."""

    def __init__(
        self,
        bc_type: BCTypeParticle,
    ) -> None:
        """Initialize the particle boundary condition instance."""
        self._bc_type: BCTypeParticle = bc_type

    @property
    def bc_type(self) -> BCTypeParticle:
        """Return the boundary condition type."""
        return self._bc_type


class ParticleBCs:
    """Collect particle boundary conditions for each simulated axis."""

    def __init__(
        self,
        x_lower: ParticleBoundaryCondition,
        x_upper: ParticleBoundaryCondition,
        y_lower: ParticleBoundaryCondition | None = None,
        y_upper: ParticleBoundaryCondition | None = None,
        z_lower: ParticleBoundaryCondition | None = None,
        z_upper: ParticleBoundaryCondition | None = None,
    ) -> None:
        """Initialize the particle b cs instance."""
        self._dirs = ["x"]
        self._bc_dict = {
            "x": {"min": x_lower, "max": x_upper},
        }

        if y_lower is None:
            assert y_upper is None
        else:
            assert y_upper is not None
            self._dirs.append("y")
            self._bc_dict["y"] = {"min": y_lower, "max": y_upper}

        if z_lower is None:
            assert z_upper is None
        else:
            assert z_upper is not None
            assert "y" in self._dirs, "y BC must exist to add z BC!"
            self._dirs.append("z")
            self._bc_dict["z"] = {"min": z_lower, "max": z_upper}

    @staticmethod
    def uniform(
        ndim: int,
        lower: BCTypeParticle = "kill",
        upper: BCTypeParticle | None = None,
    ) -> ParticleBCs:
        """Return ``lower`` on every lower face and ``upper`` (default: ``lower``)."""
        upper = lower if upper is None else upper
        sides = {}
        for axis in AXES[:ndim]:
            sides[f"{axis}_lower"] = ParticleBoundaryCondition(lower)
            sides[f"{axis}_upper"] = ParticleBoundaryCondition(upper)
        return ParticleBCs(**sides)

    @staticmethod
    def absorbing(ndim: int) -> ParticleBCs:
        """Return walls that remove the markers reaching them, on every face."""
        return ParticleBCs.uniform(ndim, "kill")

    @staticmethod
    def periodic(ndim: int) -> ParticleBCs:
        """Return periodic conditions on every axis."""
        return ParticleBCs.uniform(ndim, "periodic")

    @property
    def ndim(self) -> int:
        """Return the number of axes with conditions."""
        return len(self._dirs)

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form, the inverse of :meth:`from_dict`."""
        return {
            axis: {side: bc.bc_type for side, bc in self._bc_dict[axis].items()}
            for axis in self._dirs
        }

    @staticmethod
    def from_dict(bcs_dict: dict, verbose: bool = False) -> ParticleBCs:
        """Create an instance from a dictionary definition."""
        parsed: dict[str, dict[str, ParticleBoundaryCondition]] = {}

        for direction, item in bcs_dict.items():
            # bc_type = item["type"]
            parsed[direction] = {}

            for key in ("min", "max"):
                parsed[direction][key] = ParticleBoundaryCondition(
                    bc_type=item[key],
                )

        # Extract per-axis BCs
        x = parsed.get("x", {})
        y = parsed.get("y", {})
        z = parsed.get("z", {})

        return ParticleBCs(
            x_lower=x.get("min"),  # pyright: ignore[reportArgumentType]
            x_upper=x.get("max"),  # pyright: ignore[reportArgumentType]
            y_lower=y.get("min"),
            y_upper=y.get("max"),
            z_lower=z.get("min"),
            z_upper=z.get("max"),
        )

    def get_bc(self, dir: str, side: str) -> ParticleBoundaryCondition:
        """Return a boundary condition for one side of one axis."""
        assert dir in self._dirs
        return self._bc_dict[dir][side]
