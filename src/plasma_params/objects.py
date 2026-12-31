"""Objects inside the domain: electrodes, walls and probes, each a named solid of a case.

::

    disk = Circle(midpoint=["5 mm", "5 mm"], radius="1 mm")
    CaseObject("probe", shape=disk, field_bc="-20 V")
    CaseObject("grid", file="geometry/grid.stl", material="Mo", field_bc=RF(1000.0, 13.56e6))
    CaseObject("sample", shape=disk, particle_bc="reflect")

The geometry is one of `plasma_params.shapes`, or the path of a ``file``, which the code that runs
the case reads. With it come the potential that the object holds and what happens to a marker that
reaches it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from plasma_params.base import Params
from plasma_params.boundary.field import Absorbing, Axis, Dirichlet, Neumann, Periodic
from plasma_params.boundary.particle import ParticleBC
from plasma_params.boundary.values import (
    FaceProfile,
    SpaceFunction,
    number_or_function,
    value_schema,
)
from plasma_params.shapes import Shape

#: the particle conditions of an object: those of a face that need no opposite face or axis
OBJECT_PARTICLE_BCS = tuple(
    bc.value for bc in ParticleBC if bc not in (ParticleBC.PERIODIC, ParticleBC.AXIS)
)


@dataclass(frozen=True)
class CaseObject(Params):
    """A solid inside the domain, named by ``name`` and given by a ``shape`` or a ``file``.

    Give exactly one of ``shape`` and ``file``. The file is not read here, and its path is
    kept as written.

    Parameters
    ----------
    name : str
        The name of the object, not empty.
    shape : Shape or dict, optional
        The geometry, one of `plasma_params.shapes`, such as a `Circle`.
    file : str or Path, optional
        The path of a geometry file.
    material : str, optional
        The material, free text.
    field_bc : Dirichlet, float, quantity, str or Waveform, optional
        The potential the object holds [V], a `Dirichlet` or its value (also an
        expression of x, y, z and t). Without it the object does not fix the potential,
        unless it is an `Electrode` of the case.
    particle_bc : ParticleBC or str, optional
        What happens to a marker that reaches the object: ``kill`` (absorbed, the
        default), ``reflect`` or ``reinject``.
    """

    group: ClassVar[str | None] = "object"

    name: str = ""
    shape: Shape | None = None
    file: str | None = None
    material: str | None = None
    field_bc: Any = None
    particle_bc: ParticleBC = ParticleBC.KILL

    @property
    def _who(self) -> str:
        """Return how messages name the object."""
        return f"object {self.name!r}"

    def _read_field_bc(self, given: Any) -> Dirichlet:
        """Return ``given`` as a `Dirichlet`: one, its value, or its file form."""
        who = f"{self._who}: field_bc"
        kind: Any = None
        value: Any = given
        if isinstance(given, (Neumann, Periodic, Axis, Absorbing)):
            kind = given.bc_type
        elif isinstance(given, dict) and "type" in given:
            value = dict(given)
            kind = value.pop("type")
            if kind == "dirichlet" and not value:
                value = None  # no value of its own, refused below
        if kind not in (None, "dirichlet"):
            raise ValueError(
                f"{who}: an object holds a potential (dirichlet), got {kind!r}"
            )
        try:
            condition = given if isinstance(given, Dirichlet) else Dirichlet(value)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError(f"{who}: {error}") from error
        if condition.value is None:
            raise ValueError(
                f"{who}: give the potential, or leave field_bc out for an object that is an "
                "electrode or does not fix the potential"
            )
        if isinstance(condition.value, FaceProfile):
            raise ValueError(
                f"{who}: a profile is along a face of the domain; give an object a number, an "
                "expression or a waveform"
            )
        if isinstance(condition.value, (float, SpaceFunction)):
            number_or_function(condition.value, "V", who)  # finite, and in units of V
        return condition

    def _read_particle_bc(self, given: Any) -> ParticleBC:
        """Return ``given`` as a `ParticleBC` that an object can have."""
        value = "axis" if isinstance(given, Axis) else given
        try:
            condition = ParticleBC(value)
        except ValueError:
            condition = None
        if condition is None or condition.value not in OBJECT_PARTICLE_BCS:
            got = value if condition is None else condition.value
            raise ValueError(
                f"{self._who}: particle_bc is one of {list(OBJECT_PARTICLE_BCS)}, got {got!r}"
            )
        return condition

    def normalize(self) -> None:
        """Read the shape, the potential and the particle condition; store the path as text."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"object: name is a non-empty string, got {self.name!r}")
        try:
            self._set("shape", Shape.from_value(self.shape))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{self._who}: shape: {error}") from error
        if isinstance(self.file, Path):
            self._set("file", str(self.file))
        if self.field_bc is not None:
            self._set("field_bc", self._read_field_bc(self.field_bc))
        self._set("particle_bc", self._read_particle_bc(self.particle_bc))

    def validate(self) -> None:
        """Check that the geometry is given once and that the texts are not empty."""
        for key in ("file", "material"):
            text = getattr(self, key)
            if text is not None and (not isinstance(text, str) or not text.strip()):
                raise ValueError(
                    f"{self._who}: {key} is a non-empty string, got {text!r}"
                )
        if (self.shape is None) == (self.file is None):
            raise ValueError(
                f"{self._who}: give either shape or file, got shape={self.shape!r} and "
                f"file={self.file!r}"
            )

    @property
    def is_time_dependent(self) -> bool:
        """Return whether the potential of the object changes in time."""
        return self.field_bc is not None and self.field_bc.is_time_dependent

    def problems(self, axes: tuple[str, ...]) -> list[str]:
        """Return what of the shape and the potential does not fit the domain ``axes``.

        Parameters
        ----------
        axes : tuple of str
            The names of the axes of the domain.

        Returns
        -------
        list of str
            One sentence for each, else empty.
        """
        problems = []
        if self.shape is not None and self.shape.ndim != len(axes):
            problems.append(
                f"{self._who}: a {self.shape.kind} in {self.shape.ndim}D, the domain has "
                f"{list(axes)}"
            )
        value = None if self.field_bc is None else self.field_bc.value
        if not isinstance(value, SpaceFunction):
            return problems
        missing = [name for name in value.coordinates if name not in axes]
        if missing:
            problems.append(
                f"{self._who}: field_bc uses {missing}, the domain has {list(axes)}"
            )
        return problems

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration-file form, without what is not given."""
        params: dict[str, Any] = {"name": self.name}
        if self.shape is not None:
            params["shape"] = self.shape.to_dict()
        for key in ("file", "material"):
            if getattr(self, key) is not None:
                params[key] = getattr(self, key)
        if self.field_bc is not None:
            face = self.field_bc.to_dict()
            params["field_bc"] = face["value"] if list(face) == ["value"] else face
        params["particle_bc"] = self.particle_bc.value
        return params

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form: a name and either a shape or a file."""
        from plasma_params.schema import dataclass_schema

        text = {"type": "string", "pattern": r"\S"}
        potential = value_schema("V", side_types=("dirichlet",))
        potential["oneOf"] = [
            option
            for option in potential["oneOf"]
            if "profile" not in option.get("properties", {})
        ]
        schema = dataclass_schema(
            cls,
            {
                **{key: text for key in ("name", "file", "material")},
                "shape": Shape.json_schema(),
                "field_bc": potential,
                "particle_bc": {"enum": list(OBJECT_PARTICLE_BCS)},
            },
        )
        for key in ("name", "shape", "file", "material", "field_bc"):
            schema["properties"][key].pop("default", None)  # None is "not given"
        schema["title"] = cls.__name__
        schema["required"] = ["name"]
        schema["oneOf"] = [{"required": ["shape"]}, {"required": ["file"]}]
        return schema
