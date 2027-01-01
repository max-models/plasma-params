"""The JSON Schemas of the configuration-file forms."""

import json
from pathlib import Path

import astropy.units as u
import pytest

jsonschema = pytest.importorskip("jsonschema")

from plasma_params import (  # noqa: E402
    DC,
    DCRF,
    RF,
    Absorbing,
    Axis,
    Beam,
    Case,
    DensityPerturbation,
    Dirichlet,
    Domain,
    FaceProfile,
    FieldBCs,
    InitialLoading,
    Kappa,
    Kill,
    LoadingRegion,
    LossCone,
    Maxwellian,
    MultiFrequency,
    Neumann,
    Output,
    ParticleBC,
    ParticleBCs,
    Periodic,
    Pulse,
    Ramp,
    RandomParams,
    Species,
    Tabulated,
    TemperaturePerturbation,
    Timing,
    UniformGrid,
)
from plasma_params.schema import (  # noqa: E402
    DIALECT,
    SCHEMA_VERSION,
    document,
    main,
    type_schema,
)

PROFILE = FaceProfile(coordinate="y", points=[0.0, 1.0], values=[0.0, 2.0])
LOADING = InitialLoading(
    drift=["1 km/s"],
    temperatures=["1 eV", "2 eV", "2 eV"],
    quiet=True,
    velocity_bases=[2, 3, 5],
    perturbations=[DensityPerturbation(amplitude=0.01, mode=2, axis=1, phase=0.5)],
    temperature_perturbations=[TemperaturePerturbation(amplitude=0.7)],
    jitter=0.01,
)
OBJECTS = [
    Domain(ndim=2, upper_bound=["5 cm", "2 cm"], coordinates="cylindrical"),
    UniformGrid(ndim=2, upper_bound=["5 cm", "2 cm"], num_gridpoints=[11, 5]),
    UniformGrid(num_gridpoints=3),
    Timing(dt="1 ps", t_start="1 ns", t_end="2 ns"),
    Timing(t_end="10 ns", num_steps=7),
    RandomParams(seed=None, generator="PCG64"),
    Output(),
    Output(
        path="run", every=10, products=["phi", "density"], product_every={"density": 50}
    ),
    DensityPerturbation(amplitude=-0.1),
    TemperaturePerturbation(amplitude=0.5, mode=3, axis=1, phase=0.2),
    LOADING,
    InitialLoading(),
    InitialLoading(distribution=Maxwellian(drift=["1 km/s"], temperatures=["2 eV"])),
    InitialLoading(distribution=Kappa(kappa=4.0, temperatures=["2 eV"])),
    InitialLoading(distribution=Beam(spread="1e4 m/s")),
    InitialLoading(distribution=LossCone(temperature="2 eV", loss_angle=0.5)),
    InitialLoading(distribution=Tabulated(knots=["0 m/s", "1 m/s"], values=[1.0, 0.0])),
    LoadingRegion(),
    LoadingRegion(lower_bound=[0.0, "1 mm"], upper_bound=["1 cm", "2 cm"]),
    Species("e-", number_density="1e16 m^-3", temperature="2 eV", loading=LOADING),
    Species("Ar+", mass="6e-26 kg", weight=100.0, particles_per_cell=8),
    Species(name="dust", mass="1e-15 kg", charge_number=-1000),
    Species("e-", particle_bcs={"x": {"max": "reflect"}}),
    Dirichlet(5 * u.kV),
    Dirichlet("100 * sin(2 * pi * 1e6 * t)"),
    Dirichlet(DC(5.0)),
    Dirichlet(RF(450.0, 13.56e6, 0.5)),
    Dirichlet(DCRF(level=-20.0, amplitude=100.0, frequency=13.56e6)),
    Dirichlet(
        MultiFrequency([RF(450.0, 13.56e6), {"amplitude": 50.0, "frequency": 27.12e6}])
    ),
    Dirichlet(Pulse(1.0, t_start=0.0, t_end=1e-6)),
    Dirichlet(Ramp(start=0.0, end=5.0, t_start=0.0, t_end=1e-6)),
    Neumann(PROFILE),
    Periodic(),
    FieldBCs(x=(Dirichlet(0.0), Neumann("1 kV/m")), y=Periodic()),
    FieldBCs(x=(Dirichlet("x * t", length_unit="mm"), Dirichlet(PROFILE))),
    FieldBCs(x=(Axis(), Dirichlet("5 V")), y=Periodic()),
    FieldBCs(x=Absorbing(), y=(Dirichlet(0.0), Absorbing()), z=(Axis(), Absorbing())),
    ParticleBCs(x=(ParticleBC.AXIS, "kill"), y="periodic"),
    ParticleBCs(x=(ParticleBC.REFLECT, "kill"), y="periodic", z="reinject"),
    ParticleBCs(x=(None, "reflect")),
    ParticleBCs(x="kill", y=(None, None), z="reflect"),
    Case(domain=Domain()),
    Case(
        domain=Domain(ndim=2, upper_bound="2 cm"),
        timing=Timing(dt="10 ps", num_steps=10),
        species=[Species("e-", loading=LOADING), Species("Ar+")],
        field_bcs=FieldBCs(x=Dirichlet(0.0), y=Dirichlet(0.0)),
        particle_bcs=ParticleBCs(x=Kill(), y=Kill()),
        random=RandomParams(),
        output=Output(every=5),
        nvel=3,
    ),
]


def _validator(cls):
    schema = document(cls)
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


@pytest.mark.slow
@pytest.mark.parametrize("obj", OBJECTS, ids=lambda obj: type(obj).__name__)
def test_the_schema_takes_the_file_form(obj):
    data = json.loads(json.dumps(obj.to_dict()))  # as a YAML or JSON file holds it
    errors = list(_validator(type(obj)).iter_errors(data))
    assert errors == [], [error.message for error in errors]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("cls", "data"),
    [
        (Domain, {"ndim": 1, "upper_bound": "1 m", "uper_bound": "2 m"}),
        (Domain, {"ndim": 4}),
        (Domain, {"coordinates": "spherical"}),
        (UniformGrid, {"num_gridpoints": 1}),
        (UniformGrid, {"num_gridpoints": [8, 2.5]}),
        (UniformGrid, {"num_gridpoint": 8}),
        (Timing, {"dt": "1 ps", "num_steps": 1.5}),
        (Timing, {"dt": [1.0], "num_steps": 1}),
        (RandomParams, {"generator": "mine"}),
        (Output, {"every": "often"}),
        (Output, {"products": "phi"}),
        (Output, {"evry": 1}),
        (Output, {"product_every": {"phi": 0}}),
        (Output, {"product_every": {"phi": 1.5}}),
        (Output, {"product_every": ["phi"]}),
        (DensityPerturbation, {"mode": 1}),
        (InitialLoading, {"quiet": "yes"}),
        (Species, {"particle": "e-", "particles_per_cell": "many"}),
        (Species, {"particle": "e-", "loading": {"drfit": "1 m/s"}}),
        (FieldBCs, {"x": {"type": "robin", "min": 0, "max": 0}}),
        (FieldBCs, {"x": {"type": "axis", "min": "0 V"}}),
        (
            FieldBCs,
            {"x": {"type": "dirichlet", "min": {"type": "axis", "value": 0}, "max": 0}},
        ),
        (FieldBCs, {"w": {"type": "periodic"}}),
        (FieldBCs, {"x": {"type": "dirichlet", "min": {"value": 0, "func": {}}}}),
        (Dirichlet, {"func": {"unit": "V"}}),
        (Dirichlet, {"waveform": {"kind": "sawtooth"}}),
        (Dirichlet, {"waveform": {"kind": "rf", "amplitude": 1.0}}),
        (
            Dirichlet,
            {"waveform": {"kind": "rf", "amplitude": 1.0, "frequency": 1.0, "x": 1}},
        ),
        (
            Dirichlet,
            {"waveform": {"kind": "multi_frequency", "components": []}},
        ),
        (
            Dirichlet,
            {"waveform": {"kind": "pulse", "amplitude": 1.0, "t_start": 0.0}},
        ),
        (ParticleBCs, {"x": "absorb"}),
        (ParticleBCs, {"x": {}}),
        (ParticleBCs, {"x": {"min": "kill", "side": "kill"}}),
        (Species, {"particle": "e-", "particle_bcs": {"x": "absorb"}}),
        (InitialLoading, {"distribution": {"kind": "sawtooth"}}),
        (InitialLoading, {"distribution": {"kind": "kappa"}}),
        (
            InitialLoading,
            {"distribution": {"kind": "kappa", "kappa": 4.0, "bogus": 1}},
        ),
        (Case, {"timing": {"dt": 1.0, "num_steps": 1}}),
        (Case, {"domain": {}, "nvel": 4}),
        (Case, {"domain": {}, "species": {"particle": "e-"}}),
    ],
)
def test_the_schema_rejects(cls, data):
    assert list(_validator(cls).iter_errors(data))


def test_units_are_named():
    schema = Species.json_schema()["properties"]
    assert schema["temperature"]["x-unit"] == "J"
    assert schema["number_density"]["x-unit"] == "m^-3"
    assert "x-unit" not in schema["weight"]
    assert Species.json_schema()["description"].startswith("A species of markers.")
    assert Domain.json_schema()["properties"]["ndim"]["default"] == 1


def test_type_schemas():
    from typing import Any, Literal

    assert type_schema(Literal["a", "b"]) == {"enum": ["a", "b"]}
    assert type_schema(list[int]) == {"type": "array", "items": {"type": "integer"}}
    assert type_schema(bool) == {"type": "boolean"}
    assert type_schema(None) == {"type": "null"}
    assert type_schema(Any) == {}
    assert type_schema(int | Any) == {}
    assert type_schema(object) == {}


def test_an_annotation_only_for_type_checking_is_any():
    from dataclasses import dataclass

    from plasma_params import Params

    @dataclass
    class Group(Params):
        thing: "NotImported" = None  # noqa: F821

    assert Group.json_schema()["properties"]["thing"] == {"default": None}


def test_the_command_line(capsys):
    main([])
    printed = json.loads(capsys.readouterr().out)
    assert printed["title"] == "Case" and printed["$schema"].endswith("2020-12/schema")
    main(["Species"])
    assert json.loads(capsys.readouterr().out)["title"] == "Species"
    with pytest.raises(SystemExit, match="unknown group 'Nothing'; one of .*Case"):
        main(["Nothing"])


def test_evaluated_annotations_enums_and_defaults_that_json_lacks():
    import dataclasses
    import enum

    from plasma_params import Params

    class Shape(enum.Enum):
        ROUND = "round"

    fields = [
        ("shape", Shape, dataclasses.field(default=Shape.ROUND)),
        ("tags", frozenset, dataclasses.field(default=frozenset())),
    ]
    Group = dataclasses.make_dataclass("Group", fields, bases=(Params,))
    Group.__doc__ = ""
    schema = Group.json_schema()
    assert schema["properties"]["shape"] == {"enum": ["round"]}
    assert schema["properties"]["tags"] == {}
    assert "description" not in schema


def test_validate_accepts_a_case_and_names_unknown_and_missing_keys():
    import copy

    import yaml

    from plasma_params import validate as top_level_validate
    from plasma_params.cases import case_file
    from plasma_params.schema import SchemaError, validate, validation_errors

    data = yaml.safe_load(case_file("two_stream").read_text())
    assert validation_errors(data, Case) == []
    validate(data, Case)
    top_level_validate(data)

    unknown = copy.deepcopy(data)
    unknown["domain"]["uper_bound"] = unknown["domain"].pop("upper_bound")
    problems = validation_errors(unknown, Case)
    assert any("domain" in problem and "uper_bound" in problem for problem in problems)
    with pytest.raises(SchemaError, match="uper_bound"):
        validate(unknown, Case)

    missing = copy.deepcopy(data)
    del missing["domain"]
    with pytest.raises(SchemaError, match="domain") as error:
        validate(missing, Case)
    assert "required" in str(error.value)
    assert validation_errors(missing)


def test_validate_a_species_group():
    from plasma_params import validate
    from plasma_params.schema import SchemaError

    species = Species("e-", number_density="1e16 m^-3")
    assert validate(species.to_dict(), Species) is None
    with pytest.raises(SchemaError, match="number_densiy"):
        validate({"particle": "e-", "number_densiy": "1e16 m^-3"}, Species)


def test_the_schema_lists_an_axis_face_and_rejects_its_value():
    assert '"axis"' in json.dumps(FieldBCs.json_schema())
    assert '"axis"' in json.dumps(ParticleBCs.json_schema())
    assert (
        list(
            _validator(FieldBCs).iter_errors(
                {
                    "x": {
                        "type": "dirichlet",
                        "min": {"type": "axis"},
                        "max": "5 V",
                    }
                }
            )
        )
        == []
    )
    assert list(
        _validator(FieldBCs).iter_errors(
            {
                "x": {
                    "type": "dirichlet",
                    "min": {"type": "axis", "value": "0 V"},
                    "max": "5 V",
                }
            }
        )
    )


def test_the_schema_allows_the_axis_forms_and_refuses_an_upper_axis():
    field = _validator(FieldBCs)
    top_axis = {
        "x": {"type": "axis", "max": {"type": "dirichlet", "value": "5 V"}},
        "y": {"type": "periodic"},
    }
    assert list(field.iter_errors(top_axis)) == []
    assert FieldBCs.from_dict(top_axis) == FieldBCs(
        x=(Axis(), Dirichlet("5 V")), y=Periodic()
    )
    assert (
        list(
            field.iter_errors(
                {
                    "x": {
                        "type": "axis",
                        "min": {"type": "axis"},
                        "max": {"type": "dirichlet", "value": "5 V"},
                    }
                }
            )
        )
        == []
    )
    # an axis on the upper face, as the top-level type or the face's own type
    for bad in (
        {"x": {"type": "dirichlet", "min": "0 V", "max": {"type": "axis"}}},
        {"x": {"type": "axis", "max": {"type": "axis"}}},
        {
            "x": {
                "type": "axis",
                "min": "0 V",
                "max": {"type": "dirichlet", "value": "5 V"},
            }
        },
        {"x": {"type": "axis", "min": {"type": "axis"}, "max": {"type": "axis"}}},
        {"x": {"type": "axis"}},
        {"x": {"type": "axis", "max": {"value": "5 V"}}},
    ):
        assert list(field.iter_errors(bad)), bad
    particle = _validator(ParticleBCs)
    assert (
        list(
            particle.iter_errors({"x": {"min": "axis", "max": "kill"}, "y": "periodic"})
        )
        == []
    )
    assert list(particle.iter_errors({"x": {"min": "axis", "max": None}})) == []
    for bad in (
        {"x": "axis"},
        {"x": {"min": "kill", "max": "axis"}},
        {"x": {"min": "axis", "max": "axis"}},
    ):
        assert list(particle.iter_errors(bad)), bad


def test_the_published_case_schema_matches_case_json_schema():
    from plasma_params.schema import validation_errors

    root = Path(__file__).resolve().parents[4]
    published = json.loads((root / "docs" / "public" / "case.schema.json").read_text())
    assert published == json.loads(
        json.dumps({"$schema": DIALECT, **Case.json_schema()})
    )
    assert published["properties"]["schema_version"] == {"const": SCHEMA_VERSION}
    assert published["required"] == ["domain"]
    assert validation_errors({"domain": {"ndim": 1}}) == []  # the latest version


def test_validate_refuses_an_unknown_schema_version():
    from plasma_params.schema import SchemaError, validate, validation_errors

    assert validation_errors({"schema_version": SCHEMA_VERSION, "domain": {}}) == []
    for version in (None, 0, SCHEMA_VERSION + 1, True):
        data = {"schema_version": version, "domain": {}}
        assert validation_errors(data, Case)
        with pytest.raises(SchemaError):
            validate(data, Case)
