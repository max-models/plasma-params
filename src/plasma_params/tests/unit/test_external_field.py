"""External fields: their three forms, the checks that see them, and normalized units."""

import json
import math
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
import yaml

from plasma_params import (
    Capabilities,
    Case,
    Domain,
    ElectricField,
    ExternalField,
    FieldBCs,
    MagneticField,
    Normalization,
    ParticleBCs,
    Periodic,
    Scan,
    SpaceFunction,
    Species,
    Timing,
    UniformGrid,
    validate,
)
from plasma_params.boundary import RF, FaceProfile
from plasma_params.capabilities import UnsupportedError
from plasma_params.constants import ELECTRON_MASS, ELEMENTARY_CHARGE
from plasma_params.scales import gyroradius, resolution_report
from plasma_params.schema import SchemaError, validation_errors
from plasma_params.testing import assert_roundtrip

FORMS = {
    "uniform": {"magnetic": {"x": "3 mT", "z": 0.02}, "electric": {"y": "1 kV/m"}},
    "expression": {
        "magnetic": {"x": "0.01 * exp(-(x**2) / 1e-4)", "y": "5 mT"},
        "electric": {"x": "1e3 * sin(2 * pi * 13.56e6 * t)"},
    },
    "file": {"magnetic": {"file": "./maps/magnets.nc"}, "electric": {"file": "e.nc"}},
}


def _case(magnetic=None, *, electric=None, domain=None, **kwargs):
    external = {"magnetic": magnetic, "electric": electric}
    params = {
        "domain": domain or UniformGrid(ndim=1, upper_bound="2 cm", num_gridpoints=101),
        "timing": Timing(dt="10 ps", num_steps=100),
        "species": [
            Species("e-", number_density="1e15 m^-3", temperature="3 eV"),
            Species("Ar", number_density="1e19 m^-3", temperature="0.03 eV"),
        ],
        "external_field": {k: v for k, v in external.items() if v is not None},
    }
    return Case(**{**params, **kwargs})


def _magnetic_rows(case, **options):
    return {
        (r.criterion, r.species): r
        for r in case.resolution_report(**options)
        if r.criterion in ("cyclotron_frequency", "gyroradius")
    }


# -- the file form ---------------------------------------------------------------------


@pytest.mark.parametrize("kind", FORMS)
def test_each_kind_round_trips_as_dict_yaml_and_case_file(kind, tmp_path):
    field = ExternalField.from_dict(FORMS[kind])
    assert field.magnetic.kind == field.electric.kind == kind
    assert_roundtrip(field)
    text = yaml.safe_dump(field.to_dict())
    assert ExternalField.from_dict(yaml.safe_load(text)) == field
    case = _case(**FORMS[kind])
    assert_roundtrip(case)
    assert Case.from_file(case.to_file(tmp_path / "case.yaml")) == case
    validate(yaml.safe_load((tmp_path / "case.yaml").read_text()))


def test_components_are_stored_in_si_and_omitted_ones_are_zero():
    field = ExternalField(magnetic={"z": "20 mT"}, electric={"x": 2 * u.kV / u.m})
    assert field.magnetic.components == pytest.approx(
        (0.0, 0.0, 0.02), rel=1e-12, abs=0
    )
    assert field.electric.components == pytest.approx(
        (2000.0, 0.0, 0.0), rel=1e-12, abs=0
    )
    assert field.to_dict()["magnetic"] == {"x": "0 T", "y": "0 T", "z": "0.02 T"}
    assert ExternalField(magnetic=MagneticField(z=0.02)).magnetic == field.magnetic


def test_a_file_path_is_kept_as_written_and_not_opened():
    path = "./no/such/../map.nc"
    assert MagneticField(file=path).to_dict() == {"file": path}
    assert ElectricField(file=Path("e.nc")).file == "e.nc"


def test_an_absent_group_is_not_written():
    case = _case(magnetic={"z": 0.02})
    data = case.to_dict()
    del data["external_field"]
    assert Case.from_dict(data).external_field is None
    assert "external_field" not in Case.from_dict(data).to_dict()


def test_a_function_can_be_a_component():
    function = SpaceFunction("20 * x", unit="mT", length_unit="cm")
    field = MagneticField(y=function)
    assert field.y is function
    assert_roundtrip(field)
    # 20 mT per cm at 2 cm
    grid = UniformGrid(ndim=1, upper_bound="2 cm", num_gridpoints=3)
    assert field.max_magnitude(grid) == pytest.approx(0.04, rel=1e-12, abs=0)


REFUSED = {
    "components and file": ({"x": 0.1, "file": "a.nc"}, "file"),
    "neither": ({}, "at least one of x, y, z, or file"),
    "unknown key": ({"bx": 0.1}, "bx"),
    "wrong unit": ({"x": "5 V"}, "magnetic.x"),
    "nan": ({"y": math.nan}, "magnetic.y"),
    "nan string": ({"y": "nan T"}, "magnetic.y"),
    "inf": ({"z": -math.inf}, "magnetic.z"),
    "huge integer": ({"z": 10**400}, "magnetic.z"),
    "overflow": ({"z": "1e400 T"}, "magnetic.z"),
    "bool": ({"z": True}, "magnetic.z"),
    "list": ({"z": [0.1, 0.2]}, "magnetic.z"),
    "quantity list": ({"z": "[1, 2] T"}, "magnetic.z"),
    "bad expression": ({"x": "0.1 * undefined_name"}, "magnetic.x"),
    "waveform": (
        {"x": {"waveform": {"kind": "rf", "amplitude": 1.0, "frequency": 1e6}}},
        "magnetic.x",
    ),
    "value mapping": ({"x": {"value": 0.1}}, "magnetic.x"),
    "func unit": (
        {
            "x": {
                "func": {
                    "source": "def f(x: float, y: float, z: float, t: float) -> float:"
                    "\n    return x",
                    "unit": "V",
                }
            }
        },
        "magnetic.x",
    ),
    "func length unit": (
        {
            "x": {
                "func": {
                    "source": "def f(x: float, y: float, z: float, t: float) -> float:"
                    "\n    return x",
                    "unit": "T",
                    "length_unit": "s",
                }
            }
        },
        "magnetic.x",
    ),
    "empty file": ({"file": ""}, "magnetic.file"),
    "file number": ({"file": 5}, "magnetic.file"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_what_the_reader_refuses_the_schema_check_refuses_too(name):
    magnetic, text = REFUSED[name]
    with pytest.raises(ValueError, match=r"external_field\.magnetic") as error:
        ExternalField.from_dict({"magnetic": magnetic})
    assert text in str(error.value)
    with pytest.raises(ValueError, match=r"external_field\.magnetic"):
        MagneticField.from_dict(magnetic)
    data = {**_case({"z": 0.02}).to_dict(), "external_field": {"magnetic": magnetic}}
    with pytest.raises(SchemaError, match="external_field"):
        validate(data)
    assert validation_errors({"magnetic": magnetic}, ExternalField)
    assert validation_errors(magnetic, MagneticField)


@pytest.mark.parametrize(
    "value",
    [
        SpaceFunction("x", "T", None),
        RF(1.0, 1e6),
        FaceProfile("x", [0, 1], [0, 1], "T"),
        np.True_,
        1j,
    ],
)
def test_a_component_object_of_another_kind_is_refused(value):
    with pytest.raises(ValueError, match=r"external_field\.magnetic\.x"):
        MagneticField(x=value)


@pytest.mark.parametrize("group", [{}, {"magnetic": 0.02}, {"b": {"x": 1}}])
def test_a_group_without_a_field_is_refused(group):
    with pytest.raises(ValueError, match="external_field"):
        ExternalField.from_dict(group)
    assert validation_errors(group, ExternalField)


def test_the_schema_accepts_what_is_written():
    for form in FORMS.values():
        assert validation_errors(form, ExternalField) == []
        assert validation_errors(form["electric"], ElectricField) == []
    assert validation_errors({"ndim": 1}, Domain) == []


def test_replace_and_scan_reach_a_component():
    case = _case({"z": "20 mT"})
    changed = case.replace("external_field.magnetic.y", "15 mT")
    assert changed.external_field.magnetic.components == (0.0, 0.015, 0.02)
    scan = Scan(case, {"external_field.magnetic.z": ["10 mT", "30 mT"]})
    assert [c.max_magnetic_field() for c in scan] == pytest.approx(
        [0.01, 0.03], rel=1e-12, abs=0
    )


# -- the resolution criteria -----------------------------------------------------------


def test_the_gyrofrequency_uses_all_three_components():
    # each component passes omega_c dt <= 0.2, |B| (sqrt(3) larger) does not
    b = 0.15 * ELECTRON_MASS / (ELEMENTARY_CHARGE * 1e-11)
    for name in "xyz":
        assert not [
            i
            for i in _case({name: b}).check_resolution(dx=1e-6)
            if i.criterion == "cyclotron_frequency"
        ]
    issues = [
        i
        for i in _case({"x": b, "y": -b, "z": b}).check_resolution(dx=1e-6)
        if i.criterion == "cyclotron_frequency"
    ]
    assert [i.species for i in issues] == ["e-"]
    assert issues[0].value == pytest.approx(0.15 * math.sqrt(3), rel=1e-12, abs=0)


def test_an_explicit_field_wins_over_the_group():
    case = _case({"z": 1.0})
    explicit = _magnetic_rows(case, magnetic_field=0.01)
    assert explicit == _magnetic_rows(_case({"z": 0.01}))
    zero = _magnetic_rows(case, magnetic_field=0.0)
    assert zero[("cyclotron_frequency", "e-")].value == 0.0
    assert _magnetic_rows(case, magnetic_field=None) == _magnetic_rows(case)
    electrons = case.summary(magnetic_field=0.0).scales[0]
    assert (electrons.cyclotron_frequency, electrons.gyroradius) == (0.0, None)
    file_case = _case({"file": "a.nc"})
    assert _magnetic_rows(file_case, magnetic_field=0.01) == explicit
    assert not math.isnan(
        file_case.summary(magnetic_field=0.01).scales[0].cyclotron_frequency
    )


def test_the_summary_shows_the_gyrofrequency_and_gyroradius():
    case = _case({"x": 0.03, "y": 0.04})
    summary = case.summary()
    electrons, argon = summary.scales
    species = case.species_named("e-")
    assert electrons.cyclotron_frequency == pytest.approx(
        ELEMENTARY_CHARGE * 0.05 / ELECTRON_MASS, abs=0
    )
    assert electrons.gyroradius == pytest.approx(
        gyroradius(species.thermal_speed, species.charge, species.mass, 0.05), abs=0
    )
    assert argon.gyroradius is None
    assert {"cyclotron_frequency", "gyroradius"} <= {
        m.criterion for m in summary.margins
    }


def test_a_static_expression_uses_the_largest_magnitude_on_the_nodes():
    # Bx peaks at the left end, By at the right end: the norm of the two maxima is wrong
    case = _case({"x": "0.03 * (1 - x / 0.02)", "y": "0.04 * x / 0.02"})
    assert case.max_magnetic_field() == pytest.approx(0.04, rel=1e-12, abs=0)
    # a peak between the nodes at 0, 1 and 2 cm is not seen
    grid = UniformGrid(ndim=1, upper_bound="2 cm", num_gridpoints=3)
    case = _case({"z": "exp(-(((x - 0.005) / 1e-4) ** 2)) + 0.01"}, domain=grid)
    assert case.max_magnetic_field() == pytest.approx(0.01, rel=1e-12, abs=0)


def test_a_periodic_axis_leaves_out_its_upper_bound():
    grid = UniformGrid(ndim=1, upper_bound=1.0, num_gridpoints=4)
    bcs = {
        "field_bcs": FieldBCs(x=Periodic()),
        "particle_bcs": ParticleBCs(x=Periodic()),
    }
    assert _case({"z": "x"}, domain=grid).max_magnetic_field() == 1.0
    assert _case({"z": "x"}, domain=grid, **bcs).max_magnetic_field() == 0.75
    (nodes,) = grid.node_positions(FieldBCs(x=Periodic()))
    np.testing.assert_allclose(np.diff(nodes), grid.node_spacing([True])[0], rtol=1e-14)


def test_blocks_of_a_grid_give_the_same_maximum(monkeypatch):
    grid = UniformGrid(
        ndim=3, lower_bound=-1.0, upper_bound=[1.0, 2.0, 3.0], num_gridpoints=[7, 5, 4]
    )
    x, y, z = np.meshgrid(*grid.node_positions(), indexing="ij")
    expected = np.sqrt((x * z) ** 2 + (y - x) ** 2 + 0.25).max()
    field = MagneticField(x="x * z", y="y - x", z=0.5)
    assert field.max_magnitude(grid) == pytest.approx(expected, rel=1e-12, abs=0)
    for nodes in (1, 45):
        monkeypatch.setattr("plasma_params.external_field._BLOCK_NODES", nodes)
        assert field.max_magnitude(grid) == pytest.approx(expected, rel=1e-12, abs=0)
    assert MagneticField(x="2 * z").max_magnitude(grid) == 6.0
    assert MagneticField(x="2 * 0.5").max_magnitude(grid) == 1.0


UNKNOWN = {
    "file": ({"file": "absent.nc"}, None),
    "time": ({"z": "0.02 * cos(1e6 * t)"}, None),
    "no grid": ({"z": "0.02 * x"}, Domain(ndim=1, upper_bound="2 cm")),
    "not finite": ({"z": "0.02 / x"}, None),
    "raises ValueError": ({"z": "math.sqrt(-1 - x)"}, None),
    "raises TypeError": ({"z": "math.factorial(x)"}, None),
    "raises IndexError": ({"z": "[0.1, 0.2][int(x > 0.01) * 2]"}, None),
    "complex number": ({"z": "(-1) ** 0.5"}, None),
    "complex array": ({"y": 0.1, "z": "1j * x"}, None),
}


@pytest.mark.parametrize("name", UNKNOWN)
def test_an_unknown_field_is_a_warning_of_value_nan(name):
    magnetic, domain = UNKNOWN[name]
    case = _case(magnetic, domain=domain)
    assert math.isnan(case.max_magnetic_field())
    rows = _magnetic_rows(case, dx=1e-5, frequency_limit=0.1)
    assert set(rows) == {("cyclotron_frequency", "e-"), ("gyroradius", "e-")}
    for row in rows.values():
        assert math.isnan(row.value)
        assert row.status == "warning"
        assert "not known" in row.message
    assert rows[("cyclotron_frequency", "e-")].limit == 0.1
    assert not [i for i in case.check_resolution(dx=1e-5) if math.isnan(i.value)]
    summary = case.summary(dx=1e-5)
    electrons, argon = summary.scales
    assert math.isnan(electrons.cyclotron_frequency)
    assert math.isnan(electrons.gyroradius)
    assert (argon.cyclotron_frequency, argon.gyroradius) == (0.0, None)
    assert "nan" in summary.text


def test_a_cold_species_has_no_gyroradius_in_an_unknown_field():
    cold = Species("e-", number_density="1e15 m^-3", temperature=0.0)
    case = _case({"file": "a.nc"}, species=[cold])
    assert set(_magnetic_rows(case)) == {("cyclotron_frequency", "e-")}
    assert case.summary().scales[0].gyroradius is None


@pytest.mark.parametrize("magnetic", [{"x": 0.0}, {"y": 0, "z": "0 T"}, {"z": "0 * x"}])
def test_a_zero_field_has_no_criterion(magnetic):
    assert _magnetic_rows(_case(magnetic)) == {}


def test_an_electric_field_alone_has_no_criterion():
    case = _case(electric={"x": "1 kV/m"})
    assert case.max_magnetic_field() is None
    assert _magnetic_rows(case) == {}
    assert case.summary().scales[0].cyclotron_frequency is None


def test_a_uniform_field_beyond_the_floats_is_unknown():
    assert math.isnan(MagneticField(x=1.7e308, y=1.7e308).max_magnitude())


def test_a_known_and_an_unknown_field_exclude_each_other():
    with pytest.raises(ValueError, match="not both"):
        resolution_report(
            [], 1e-4, 1e-12, magnetic_field=0.1, unknown_magnetic_field=True
        )


# -- the case and the code -------------------------------------------------------------


@pytest.mark.parametrize(("ndim", "name"), [(1, "y"), (1, "z"), (2, "z")])
def test_an_expression_of_an_axis_the_domain_lacks_is_a_problem(ndim, name):
    domain = Domain(ndim=ndim)
    for field in ("magnetic", "electric"):
        text = rf"external_field\.{field}\.x uses \['{name}'\]"
        with pytest.raises(ValueError, match=text):
            _case(**{field: {"x": f"2 * {name}"}}, domain=domain)
    with pytest.raises(ValueError, match=r"external_field\.electric\.x uses"):
        _case({"z": 0.02}, electric={"x": f"2 * {name}"}, domain=domain)
    _case({"x": f"2 * {name}"}, domain=Domain(ndim=3))


def test_capabilities_name_the_kinds_a_code_takes():
    cases = {kind: _case(**form) for kind, form in FORMS.items()}
    for case in cases.values():
        case.check(Capabilities("all"))
        with pytest.raises(UnsupportedError, match="external magnetic field"):
            case.check(Capabilities("none", external_fields=()))
    uniform = Capabilities("uniform only", external_fields="uniform")
    assert uniform.problems(cases["uniform"]) == []
    assert uniform.problems(cases["file"]) == [
        "external magnetic field: given as file",
        "external electric field: given as file",
    ]
    static = Capabilities("static", time_dependent_fields=False)
    assert static.problems(cases["expression"]) == [
        "external electric field: a time-dependent value"
    ]
    with pytest.raises(ValueError, match="external_fields: unknown"):
        Capabilities("typo", external_fields="files")


# -- normalized units ------------------------------------------------------------------


def test_normalized_components_scale_and_expressions_and_files_do_not():
    normalization = Normalization(length="1 mm", time="1 ns")
    b0 = ELECTRON_MASS / (ELEMENTARY_CHARGE * 1e-9)
    e0 = ELECTRON_MASS * (1e-3 / 1e-9) ** 2 / ELEMENTARY_CHARGE / 1e-3
    assert normalization.magnetic_field == pytest.approx(b0, rel=1e-12, abs=0)
    data = {
        "schema_version": 1,
        "normalization": normalization.to_dict(),
        "domain": {"ndim": 1, "upper_bound": 20.0},
        "external_field": {
            "magnetic": {"x": 0.5, "y": "20 mT", "z": "0.01 * x"},
            "electric": {"x": "2", "y": -3},
        },
    }
    case = Case.from_dict(json.loads(json.dumps(data)))
    field = case.external_field
    assert field.magnetic.x == pytest.approx(0.5 * b0, rel=1e-12, abs=0)
    assert field.magnetic.y == pytest.approx(0.02, rel=1e-12, abs=0)
    assert field.magnetic.z == SpaceFunction("0.01 * x", unit="T")
    assert field.electric.components == pytest.approx(
        (2 * e0, -3 * e0, 0.0), rel=1e-12, abs=0
    )
    written = case.to_dict()["external_field"]
    assert written["magnetic"]["x"] == pytest.approx(0.5, rel=1e-12, abs=0)
    assert written["magnetic"]["y"] == pytest.approx(0.02 / b0, rel=1e-12, abs=0)
    assert written["magnetic"]["z"] == field.magnetic.z.to_dict()
    assert written["electric"] == pytest.approx(
        {"x": 2.0, "y": -3.0, "z": 0.0}, rel=1e-12, abs=0
    )
    again = Case.from_dict(case.to_dict()).external_field
    assert again.magnetic.x == pytest.approx(field.magnetic.x, rel=1e-12, abs=0)
    validate(case.to_dict())
    numbered = {**data, "external_field": {"magnetic": {"file": "5"}}}
    assert Case.from_dict(numbered).external_field.magnetic.file == "5"
    assert Case.from_dict(numbered).to_dict()["external_field"] == {
        "magnetic": {"file": "5"}
    }
