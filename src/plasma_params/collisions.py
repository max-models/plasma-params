"""Collisions of the species of a run with its background gases, one entry per process.

::

    Collision("e-", "elastic", "Ar", {"constant": "1e-19 m^2"})
    Collision(
        "e-",
        "ionization",
        "Ar",
        {"energy": ["15.76 eV", "100 eV"], "sigma": ["0 m^2", "2.7e-20 m^2"]},
        threshold="15.76 eV",
        products={"electron": "e-", "ion": "Ar+"},
    )

What a process does to the particles is up to the code that runs the case.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar

from plasma_params.base import Params
from plasma_params.units import unit_field, with_unit

#: the kinds of collision with a neutral gas
COLLISION_TYPES = (
    "elastic",
    "backscatter",
    "excitation",
    "superelastic",
    "ionization",
    "attachment",
    "detachment",
    "charge_transfer",
    "dissociation",
    "dissociative_attachment",
    "dissociative_ionization",
    "beam_ionization",
)
#: the frames whose kinetic energy a cross section is looked up at
ENERGY_FRAMES = ("center_of_mass", "lab")


@dataclass(frozen=True)
class CrossSectionTable(Params):
    """A cross section by energy: one ``constant``, or a table linear between its points.

    Parameters
    ----------
    constant : float or quantity, optional
        The same cross section at every energy [m^2].
    energy : sequence of float or quantity, optional
        The energies of a table [eV], at least two, increasing.
    sigma : sequence of float or quantity, optional
        The cross sections at those energies [m^2].
    """

    group: ClassVar[str | None] = "cross_section"

    constant: float | None = unit_field("m^2", None)
    energy: tuple[float, ...] = unit_field("eV", (), array=True)
    sigma: tuple[float, ...] = unit_field("m^2", (), array=True)

    def normalize(self) -> None:
        """Store the table as two tuples of floats."""
        for name in ("energy", "sigma"):
            value = getattr(self, name)
            if value is None or isinstance(value, (float, int)):
                raise ValueError(f"cross_section: {name} is a list, got {value!r}")
            self._set(name, tuple(float(each) for each in value))

    def validate(self) -> None:
        """Check that there is one form, and its numbers."""
        table = bool(self.energy or self.sigma)
        if (self.constant is None) != table:
            raise ValueError(
                "cross_section: give either a constant or a table of energy and sigma"
            )
        values = self.sigma if table else (self.constant,)
        if not all(
            isinstance(v, float) and math.isfinite(v) and v >= 0.0 for v in values
        ):
            raise ValueError("cross_section: its values must be finite and >= 0")
        if not table:
            return
        if len(self.energy) != len(self.sigma) or len(self.energy) < 2:
            raise ValueError(
                "cross_section: a table needs two or more energies and as many sigma, got "
                f"{len(self.energy)} and {len(self.sigma)}"
            )
        steps = zip(self.energy, self.energy[1:], strict=False)
        if (
            not self.energy[0] >= 0.0
            or not math.isfinite(self.energy[-1])
            or not all(low < high for low, high in steps)
        ):
            raise ValueError(
                "cross_section: the energies must be finite, >= 0 and increasing"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration-file form: the constant or the table."""
        if self.constant is not None:
            return {"constant": with_unit(self.constant, "m^2")}
        return {
            "energy": with_unit(self.energy, "eV"),
            "sigma": with_unit(self.sigma, "m^2"),
        }

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form: a constant or a table."""
        from plasma_params.schema import QUANTITY, dataclass_schema

        schema = dataclass_schema(cls)
        for name in ("energy", "sigma"):
            unit = schema["properties"][name]["x-unit"]
            schema["properties"][name] = {
                "type": "array",
                "items": QUANTITY,
                "minItems": 2,
                "x-unit": unit,
            }
        schema["oneOf"] = [
            {"required": ["constant"]},
            {"required": ["energy", "sigma"]},
        ]
        return schema


@dataclass(frozen=True)
class Collision(Params):
    """One collision process of a species with a background gas.

    The energies and cross sections are in eV and m^2 also in a case with a `Normalization`.

    Parameters
    ----------
    species : str
        The name of the species that collides.
    type : str
        What happens, one of `COLLISION_TYPES`.
    background : str
        The name of the gas, one of the ``backgrounds`` of the case.
    cross_section : CrossSectionTable or dict
        The cross section by energy.
    threshold : float or quantity, optional
        The energy below which it does not happen [eV]; default 0.
    energy_loss : float or quantity, optional
        The energy the collision takes [eV], by default the threshold; what a
        ``superelastic`` one gives, and required there.
    products : mapping of str to str, optional
        The species of the particles made, by role, such as ``{"electron": "e-", "ion": "Ar+"}``.
    name : str, optional
        The name of the process, to tell it from others.
    energy_frame : str, optional
        The frame of the energy of the cross section: ``center_of_mass`` (the default) or
        ``lab``.
    scattering : str, optional
        The angular distribution; default ``isotropic``. Other names are those of the code.
    energy_sharing : str, optional
        How two electrons share the energy after an ionization; default ``equal``. Other
        names are those of the code.
    sharing_energy : float or quantity, optional
        The energy [eV] that an `energy_sharing` needs.
    """

    group: ClassVar[str | None] = "collision"

    species: str = ""
    type: str = ""
    background: str = ""
    cross_section: Any = None
    threshold: float = unit_field("eV", 0.0)
    energy_loss: float | None = unit_field("eV", None)
    products: Mapping[str, str] = field(default_factory=dict)
    name: str | None = None
    energy_frame: str = "center_of_mass"
    scattering: str = "isotropic"
    energy_sharing: str = "equal"
    sharing_energy: float | None = unit_field("eV", None)

    @property
    def _who(self) -> str:
        """Return how messages name the collision."""
        return f"{self.name or self.type} collision of {self.species!r} with {self.background!r}"

    @property
    def loss(self) -> float:
        """Return the energy the collision takes [eV], negative for what it gives."""
        if self.type == "superelastic":
            return -float(self.energy_loss or 0.0)
        return self.threshold if self.energy_loss is None else self.energy_loss

    def normalize(self) -> None:
        """Read the cross section and copy the products."""
        for key in ("species", "type", "background"):
            text = getattr(self, key)
            if not isinstance(text, str) or not text:
                raise ValueError(f"collision: {key} is a name, got {text!r}")
        try:
            table = CrossSectionTable.from_value(self.cross_section)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{self._who}: {error}") from error
        if table is None:
            raise ValueError(f"{self._who}: it needs a cross_section")
        self._set("cross_section", table)
        if not isinstance(self.products, Mapping) or not all(
            isinstance(text, str) and text
            for pair in self.products.items()
            for text in pair
        ):
            raise ValueError(
                f"{self._who}: products are names of species by role, got {self.products!r}"
            )
        self._set("products", dict(self.products))

    def validate(self) -> None:
        """Check the names and the energies."""
        for key, known in (
            ("type", COLLISION_TYPES),
            ("energy_frame", ENERGY_FRAMES),
        ):
            if getattr(self, key) not in known:
                raise ValueError(
                    f"{self._who}: {key} is one of {list(known)}, got {getattr(self, key)!r}"
                )
        for key in ("scattering", "energy_sharing"):
            text = getattr(self, key)
            if not isinstance(text, str) or not text:
                raise ValueError(f"{self._who}: {key} is a name, got {text!r}")
        if self.name is not None and (not isinstance(self.name, str) or not self.name):
            raise ValueError(f"collision: name is a text, got {self.name!r}")
        for key in ("threshold", "energy_loss", "sharing_energy"):
            value = getattr(self, key)
            if value is None and key != "threshold":
                continue
            if not isinstance(value, float) or not 0.0 <= value < math.inf:
                raise ValueError(
                    f"{self._who}: {key} must be one finite number >= 0, got {value!r}"
                )
        if self.type == "superelastic" and not self.energy_loss:
            raise ValueError(f"{self._who}: it needs the energy_loss that it gives")

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration-file form, without what has its default."""
        params: dict[str, Any] = {}
        for entry in fields(self):
            value = getattr(self, entry.name)
            if entry.name == "cross_section":
                params[entry.name] = value.to_dict()
            elif entry.name == "products":
                if value:
                    params[entry.name] = dict(value)
            elif value != entry.default:
                unit = entry.metadata.get("unit")
                params[entry.name] = with_unit(value, unit) if unit else value
        return params

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form."""
        from plasma_params.schema import dataclass_schema

        text = {"type": "string", "minLength": 1}
        schema = dataclass_schema(
            cls,
            {
                "species": text,
                "type": {"enum": list(COLLISION_TYPES)},
                "background": text,
                "cross_section": CrossSectionTable.json_schema(),
                "products": {"type": "object", "additionalProperties": text},
                "energy_frame": {"enum": list(ENERGY_FRAMES)},
            },
        )
        required = ["species", "type", "background", "cross_section"]
        for key in required:
            schema["properties"][key].pop("default", None)
        schema["required"] = required
        return schema
