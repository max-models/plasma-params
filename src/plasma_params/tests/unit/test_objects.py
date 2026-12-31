"""Tests of the objects inside the domain."""

import dataclasses
import json
from pathlib import Path

import pytest
import yaml

from plasma_params import (
    DC,
    RF,
    Absorbing,
    Axis,
    Capabilities,
    Case,
    CaseObject,
    Dirichlet,
    Domain,
    FaceProfile,
    Neumann,
    Normalization,
    ParticleBC,
    Periodic,
    SpaceFunction,
)
from plasma_params.schema import validation_errors
from plasma_params.shapes import Circle

DISK = Circle(midpoint=["5 mm", "5 mm"], radius="1 mm")
PROBE = CaseObject("probe", shape=DISK, field_bc="-20 V")
GRID = CaseObject(
    "grid",
    file="../geometry/grid.stl",
    material="Mo",
    field_bc=RF(1000.0, 13.56e6),
    particle_bc="reflect",
)


def make_case(*objects, **groups):
    return Case(domain=Domain(ndim=2, upper_bound="2 cm"), objects=objects, **groups)


def test_the_stored_form():
    assert PROBE.field_bc == Dirichlet(-20.0)
    assert PROBE.particle_bc is ParticleBC.KILL
    assert not PROBE.is_time_dependent
    assert GRID.is_time_dependent
    assert GRID.particle_bc is ParticleBC.REFLECT
    floating = CaseObject("wall", shape=DISK)
    assert floating.field_bc is None
    assert not floating.is_time_dependent
    assert floating.to_dict() == {
        "name": "wall",
        "shape": DISK.to_dict(),
        "particle_bc": "kill",
    }


def test_two_objects_round_trip_as_dict_and_yaml(tmp_path):
    case = make_case(PROBE, GRID)
    data = case.to_dict()
    assert validation_errors(data) == []
    assert Case.from_dict(json.loads(json.dumps(data))) == case
    assert Case.from_file(case.to_file(tmp_path / "case.yaml")) == case
    assert data["objects"][0]["field_bc"] == "-20 V"
    assert data["objects"][1]["field_bc"]["waveform"]["kind"] == "rf"


def test_a_case_without_objects_does_not_write_them():
    assert make_case().objects == ()
    assert "objects" not in make_case().to_dict()


def test_object_named():
    case = make_case(PROBE, GRID)
    assert case.object_named("grid") is GRID
    with pytest.raises(KeyError, match=r"no object 'anode'.*'probe', 'grid'"):
        case.object_named("anode")


def test_a_path_is_kept_as_written_and_not_opened():
    assert GRID.file == "../geometry/grid.stl"
    assert CaseObject("a", file=Path("absent/a.stl")).file == "absent/a.stl"
    assert CaseObject("a", file="./absent//a.stl").to_dict()["file"] == (
        "./absent//a.stl"
    )


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({}, "'a': give either shape or file"),
        ({"shape": DISK, "file": "f"}, "'a': give either shape or file"),
        ({"shape": "disk"}, "'a': shape: object is|'a': shape: Shape is a"),
        ({"shape": {"type": "cone"}}, "'a': shape: a shape has a type, one of"),
        ({"file": " "}, "'a': file is a non-empty string"),
        ({"shape": DISK, "material": ""}, "'a': material is a non-empty string"),
        ({"shape": DISK, "particle_bc": "periodic"}, "'a': particle_bc.*'periodic'"),
        ({"shape": DISK, "particle_bc": "axis"}, "'a': particle_bc.*'axis'"),
        ({"shape": DISK, "particle_bc": Axis()}, "'a': particle_bc.*'axis'"),
        ({"shape": DISK, "particle_bc": "absorb"}, "'a': particle_bc.*'absorb'"),
        ({"shape": DISK, "particle_bc": None}, "'a': particle_bc.*None"),
        ({"shape": DISK, "field_bc": Neumann(1.0)}, "'a': field_bc.*'neumann'"),
        ({"shape": DISK, "field_bc": Periodic()}, "'a': field_bc.*'periodic'"),
        ({"shape": DISK, "field_bc": Axis()}, "'a': field_bc.*'axis'"),
        ({"shape": DISK, "field_bc": Absorbing()}, "'a': field_bc.*'absorbing'"),
        (
            {"shape": DISK, "field_bc": {"type": "neumann", "value": 1.0}},
            "'a': field_bc.*'neumann'",
        ),
        (
            {"shape": DISK, "field_bc": {"type": "dirichlet"}},
            "'a': field_bc: give the potential",
        ),
        ({"shape": DISK, "field_bc": Dirichlet()}, "'a': field_bc: give the potential"),
        ({"shape": DISK, "field_bc": "3 m"}, "'a': field_bc"),
        ({"shape": DISK, "field_bc": True}, "'a': field_bc"),
        ({"shape": DISK, "field_bc": float("nan")}, "'a': field_bc.*finite"),
        (
            {"shape": DISK, "field_bc": SpaceFunction("x", unit="m")},
            "'a': field_bc.*units of V",
        ),
        (
            {"shape": DISK, "field_bc": FaceProfile("x", [0.0, 1.0], [0.0, 1.0])},
            "'a': field_bc: a profile",
        ),
    ],
)
def test_refusals_name_the_object(given, message):
    with pytest.raises(ValueError, match=message):
        CaseObject("a", **given)


@pytest.mark.parametrize("name", ["", "  ", None, 3])
def test_an_object_needs_a_name(name):
    with pytest.raises(ValueError, match="name is a non-empty string"):
        CaseObject(name, shape=DISK)


def test_a_field_condition_may_carry_its_type():
    item = {
        "name": "a",
        "shape": DISK.to_dict(),
        "field_bc": {"type": "dirichlet", "value": 5.0},
    }
    assert CaseObject.from_dict(item) == CaseObject("a", shape=DISK, field_bc=5.0)
    assert validation_errors(item, CaseObject) == []


def test_two_objects_of_one_name_are_refused():
    with pytest.raises(ValueError, match=r"object names must differ.*'probe'"):
        make_case(PROBE, dataclasses.replace(GRID, name="probe"))


def test_an_expression_uses_only_axes_of_the_domain():
    make_case(CaseObject("a", shape=DISK, field_bc="5 * x + y"))
    with pytest.raises(ValueError, match=r"object 'a': field_bc uses \['z'\]"):
        make_case(CaseObject("a", shape=DISK, field_bc="5 * z"))


@pytest.mark.parametrize("objects", [None, PROBE, {"name": "a", "shape": DISK}, [None]])
def test_objects_is_a_list_of_objects(objects):
    with pytest.raises(TypeError, match="objects"):
        Case(domain=Domain(ndim=1, upper_bound=1.0), objects=objects)


def test_replace_reaches_an_object_by_name():
    changed = make_case(PROBE, GRID).replace("objects.probe.field_bc", "5 V")
    assert changed.object_named("probe").field_bc == Dirichlet(5.0)
    assert changed.object_named("grid") == GRID


NORMALIZATION = Normalization(number_density="1e16 m^-3", temperature="2 eV")


def test_normalized_potentials_scale_as_on_a_face():
    case = make_case(
        CaseObject.from_dict({"name": "a", "shape": DISK, "field_bc": "10 V"}),
        GRID,
        CaseObject("floating", shape=DISK),
        normalization=NORMALIZATION,
    )
    data = yaml.safe_load(yaml.safe_dump(case.to_dict()))
    assert validation_errors(data) == []
    assert data["objects"][0]["field_bc"] == pytest.approx(5.0)
    wave = data["objects"][1]["field_bc"]["waveform"]
    assert wave["amplitude"] == pytest.approx(500.0)
    assert wave["frequency"] == pytest.approx(13.56e6 * NORMALIZATION.plasma_period)
    back = Case.from_dict(data)
    assert back.object_named("a").field_bc.value == pytest.approx(10.0)
    assert back.object_named("floating") == case.object_named("floating")
    read = back.object_named("grid").field_bc.value
    assert read.amplitude == pytest.approx(1000.0)
    assert read.frequency == pytest.approx(13.56e6)


def test_plain_numbers_of_a_normalized_mapping_are_scaled():
    case = make_case(
        {"name": "a", "shape": DISK, "field_bc": 5.0},
        {"name": "b", "shape": DISK, "field_bc": "5 V"},
        normalization=NORMALIZATION,
    )
    assert case.object_named("a").field_bc.value == pytest.approx(10.0)
    assert case.object_named("b").field_bc.value == 5.0


def test_capabilities():
    case = make_case(PROBE, GRID)
    assert Capabilities("all").problems(case) == []
    assert Capabilities("none", objects=False).problems(case) == [
        "object 'probe': an object in the domain",
        "object 'grid': an object in the domain",
    ]
    assert Capabilities("dc", waveforms="dc").problems(case) == [
        "object 'grid': a rf waveform"
    ]
    assert Capabilities("static", time_dependent_fields=False).problems(case) == [
        "object 'grid': a time-dependent value"
    ]
    assert Capabilities("constant", field_values="constant").problems(case) == [
        "object 'grid': a value given as waveform"
    ]
    assert Capabilities("kill", particle_bcs="kill").problems(case) == [
        "object 'grid': particle boundary reflect"
    ]
    steady = make_case(dataclasses.replace(PROBE, field_bc=DC(5.0)))
    assert Capabilities("dc", waveforms="dc").problems(steady) == []


@pytest.mark.parametrize(
    ("change", "found"),
    [
        ({"shape": None}, "shape"),
        ({"file": "f"}, "objects.0"),
        ({"particle_bc": "axis"}, "axis"),
        ({"field_bc": {"type": "neumann", "value": 1.0}}, "neumann"),
        ({"field_bc": "3 m"}, "objects.0: object 'probe': field_bc"),
        ({"colour": "red"}, "colour"),
    ],
)
def test_the_schema_check_names_a_wrong_entry(change, found):
    data = make_case(PROBE).to_dict()
    data["objects"][0].update(change)
    assert any(found in problem for problem in validation_errors(data))
