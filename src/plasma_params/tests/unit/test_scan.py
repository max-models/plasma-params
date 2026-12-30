"""Changing a case by path and expanding parameter scans."""

import astropy.units as u
import numpy as np
import pytest

from plasma_params import (
    Case,
    Dirichlet,
    Domain,
    FieldBCs,
    ParticleBCs,
    Periodic,
    RandomParams,
    Scan,
    Species,
    Timing,
)
from plasma_params import scan as scan_module
from plasma_params.testing import assert_roundtrip

EV = 1.602176634e-19


def _case(**kwargs):
    params = {
        "domain": Domain(ndim=2, upper_bound=["2 cm", "1 cm"]),
        "timing": Timing(dt="10 ps", num_steps=100),
        "species": [
            Species("e-", name="e", number_density="1e15 m^-3", temperature="3 eV"),
            Species("Ar+", number_density="1e15 m^-3", temperature="0.03 eV"),
        ],
        "field_bcs": FieldBCs(x=(Dirichlet("1 kV"), Dirichlet(0.0)), y=Periodic()),
        "particle_bcs": ParticleBCs(x="kill", y="periodic"),
    }
    params.update(kwargs)
    return Case(**params)


def test_replace_changes_a_species_by_name_and_leaves_the_original():
    case = _case()
    original = case.to_dict()
    changed = case.replace("species.e.temperature", "5 eV")
    assert changed is not case
    assert changed.species_named("e").temperature == pytest.approx(5 * EV)
    assert case.species_named("e").temperature == pytest.approx(3 * EV)
    assert case.to_dict() == original
    assert_roundtrip(changed)


def test_replace_takes_indices_mappings_and_quantities():
    case = _case()
    by_index = case.replace("species.0.temperature", 4 * u.eV)
    by_name = case.replace("species.e.temperature", "4 eV")
    assert by_index.species_named("e") == by_name.species_named("e")
    assert by_index.species_named("e").temperature == pytest.approx(4 * EV)
    assert case.replace("domain.upper_bound.0", "3 cm").domain.upper_bound == (
        pytest.approx(0.03),
        pytest.approx(0.01),
    )
    assert case.replace("nvel", 2).nvel == 2
    assert case.replace(
        "species.Ar+",
        {
            "particle": "Ar+",
            "number_density": "2e15 m^-3",
            "temperature": "0.03 eV",
        },
    ).species_named("Ar+").number_density == pytest.approx(2e15)


@pytest.mark.parametrize(
    ("path", "value", "error", "match"),
    [
        ("timing.nope", 1, KeyError, r"timing\.nope"),
        ("species.nope.temperature", "1 eV", KeyError, r"species\.nope\.temperature"),
        ("species.5.temperature", "1 eV", ValueError, r"species\.5\.temperature"),
        ("species.-1.temperature", "1 eV", ValueError, r"species\.-1\.temperature"),
        ("timing.dt.x", 1, TypeError, r"timing\.dt\.x"),
        ("species.e.temperature.x", 1, TypeError, r"species\.e\.temperature\.x"),
        ("species.e.temperature", -1.0, ValueError, r"species\.e\.temperature"),
        ("species.e.temperature", "hot", ValueError, r"species\.e\.temperature"),
        ("", 1, ValueError, r"path ''"),
        ("species..temperature", "1 eV", ValueError, r"species\.\.temperature"),
    ],
)
def test_replace_errors_name_the_path(path, value, error, match):
    with pytest.raises(error, match=match):
        _case().replace(path, value)


def test_replace_requires_a_string_path():
    with pytest.raises(TypeError, match="path is a string"):
        _case().replace(3, 1)


def test_scan_expands_the_product_in_parameter_order():
    case = _case()
    original = case.to_dict()
    scan = Scan(
        case,
        {
            "species.e.temperature": ["2 eV", "4 eV"],
            "species.e.number_density": ["1e15 m^-3", "2e15 m^-3"],
        },
    )
    assert len(scan) == 4
    assert scan.cases == tuple(scan)
    pairs = [
        (
            trial.species_named("e").temperature / EV,
            trial.species_named("e").number_density,
        )
        for trial in scan
    ]
    assert pairs == [
        pytest.approx((2.0, 1e15)),
        pytest.approx((2.0, 2e15)),
        pytest.approx((4.0, 1e15)),
        pytest.approx((4.0, 2e15)),
    ]
    assert all(trial is not case for trial in scan)
    assert case.to_dict() == original
    assert scan[1] is scan.cases[1]
    assert scan[-1] == scan.cases[-1]
    assert Scan(case, {"species.e.temperature": [2 * u.eV, 4 * u.eV]})[1] == scan[2]


def test_scan_single_value_empty_values_and_duplicates():
    case = _case()
    single = Scan(case, {"species.e.temperature": ["3 eV"]})
    assert len(single) == 1
    assert single[0] == case
    with pytest.raises(ValueError, match="species.e.temperature.*no values"):
        Scan(case, {"species.e.temperature": []})
    with pytest.raises(ValueError, match="duplicate scan parameter 'timing.num_steps'"):
        Scan(
            case,
            [("timing.num_steps", [100]), ("timing.num_steps", [200])],
        )
    with pytest.raises(TypeError, match="takes a list of values"):
        Scan(case, {"species.e.temperature": "3 eV"})
    with pytest.raises(ValueError, match="non-empty dotted path"):
        Scan(case, {"": ["3 eV"]})


def test_scan_zips_equal_length_parameters():
    case = _case()
    scan = Scan(
        case,
        {
            "species.e.temperature": ["2 eV", "4 eV"],
            "species.e.number_density": ["1e15 m^-3", "2e15 m^-3"],
        },
        zipped=[["species.e.temperature", "species.e.number_density"]],
    )
    assert len(scan) == 2
    assert [
        (
            trial.species_named("e").temperature / EV,
            trial.species_named("e").number_density,
        )
        for trial in scan
    ] == [pytest.approx((2.0, 1e15)), pytest.approx((4.0, 2e15))]


def test_scan_product_of_a_zip_and_another_parameter():
    case = _case()
    scan = Scan(
        case,
        {
            "species.e.temperature": ["2 eV", "4 eV"],
            "species.e.number_density": ["1e15 m^-3", "2e15 m^-3"],
            "species.Ar+.temperature": ["0.03 eV", "0.05 eV"],
        },
        zipped=[["species.e.temperature", "species.e.number_density"]],
    )
    assert [
        (
            trial.species_named("e").temperature / EV,
            trial.species_named("e").number_density,
            trial.species_named("Ar+").temperature / EV,
        )
        for trial in scan
    ] == [
        pytest.approx((2.0, 1e15, 0.03)),
        pytest.approx((2.0, 1e15, 0.05)),
        pytest.approx((4.0, 2e15, 0.03)),
        pytest.approx((4.0, 2e15, 0.05)),
    ]


def test_scan_refuses_bad_zip_groups():
    case = _case()
    with pytest.raises(ValueError, match="equal lengths"):
        Scan(
            case,
            {"species.e.temperature": ["2 eV", "4 eV"], "timing.num_steps": [100]},
            zipped=[["species.e.temperature", "timing.num_steps"]],
        )
    with pytest.raises(KeyError, match="unknown scan parameter 'nope'"):
        Scan(
            case,
            {"timing.num_steps": [100]},
            zipped=[["nope"]],
        )
    with pytest.raises(ValueError, match="more than one zip group"):
        Scan(
            case,
            {"species.e.temperature": [2, 4], "timing.num_steps": [100, 200]},
            zipped=[["species.e.temperature"], ["species.e.temperature"]],
        )
    with pytest.raises(TypeError, match="zip group is a list"):
        Scan(
            case,
            {"species.e.temperature": [2, 4]},
            zipped=["species.e.temperature"],
        )
    with pytest.raises(ValueError, match="at least one parameter"):
        Scan(case, {"timing.num_steps": [100]}, zipped=[[]])


def test_scan_validates_every_expanded_case_and_names_its_paths():
    case = _case()
    with pytest.raises(
        ValueError, match=r"invalid case of the scan.*species\.e\.temperature='-1 eV'"
    ):
        Scan(
            case,
            {"species.e.temperature": ["2 eV", "-1 eV"], "timing.num_steps": [100]},
        )
    with pytest.raises(KeyError, match=r"timing\.nope"):
        Scan(case, {"timing.nope": [100]})


TEMPERATURE, DENSITY = "species.e.temperature", "species.e.number_density"


def test_the_points_and_the_shape_of_a_product():
    scan = Scan(
        _case(random=RandomParams(seed=3)),
        {TEMPERATURE: ["2 eV", "4 eV"], "random": [{"seed": 1}, {"seed": 2}, None]},
    )
    assert scan.sizes == {TEMPERATURE: 2, "random": 3}
    assert scan.points[1] == {TEMPERATURE: "2 eV", "random": {"seed": 2}}
    assert scan.points[3] == {TEMPERATURE: "4 eV", "random": {"seed": 1}}
    assert len(scan.points) == len(scan)
    dim, values, attrs = scan.coords[TEMPERATURE]
    assert (dim, attrs) == (TEMPERATURE, {"units": "eV"})
    np.testing.assert_array_equal(values, [2.0, 4.0])
    assert scan.coords["random"][1].tolist() == ["{'seed': 1}", "{'seed': 2}", "None"]
    scan.points[0].clear()
    assert scan.points[0]


def test_a_zipped_group_is_one_dimension_with_a_coordinate_each():
    scan = Scan(
        _case(),
        {
            TEMPERATURE: ["2 eV", "4 eV"],
            "nvel": [2, 3],
            DENSITY: ["1e15 m^-3", "2e15 m^-3"],
        },
        zipped=[[DENSITY, TEMPERATURE]],
    )
    assert scan.sizes == {DENSITY: 2, "nvel": 2}
    assert {name: c[0] for name, c in scan.coords.items()} == {
        DENSITY: DENSITY,
        TEMPERATURE: DENSITY,
        "nvel": "nvel",
    }
    # the cases are in the order of the dimensions
    values = {name: c[1] for name, c in scan.coords.items()}
    for number, case in enumerate(scan):
        i, j = np.unravel_index(number, tuple(scan.sizes.values()))
        electrons = case.species_named("e")
        assert electrons.temperature == pytest.approx(values[TEMPERATURE][i] * EV)
        assert electrons.number_density == pytest.approx(values[DENSITY][i])
        assert case.nvel == values["nvel"][j]


@pytest.mark.parametrize(
    ("values", "expected", "units"),
    [
        (["1 eV", "11604.518121550082 K"], [1.0, 1.0], "eV"),
        ([2 * u.eV, "3000 meV"], [2.0, 3.0], "eV"),
        ([1e-19, 2e-19], [1e-19, 2e-19], None),
        (["1e-19", 2e-19], [1e-19, 2e-19], None),
        (["1 eV", "1 eV"], [1.0, 1.0], "eV"),
    ],
)
def test_the_coordinate_has_one_unit(values, expected, units):
    _, found, attrs = Scan(_case(), {TEMPERATURE: values}).coords[TEMPERATURE]
    np.testing.assert_allclose(found, expected)
    assert attrs.get("units") == units


def test_values_with_and_without_a_unit_have_no_coordinate():
    scan = Scan(_case(), {TEMPERATURE: ["1 eV", 2e-19]})
    with pytest.raises(ValueError, match=rf"{TEMPERATURE}.*with and without a unit"):
        _ = scan.coords


def test_values_that_are_not_numbers_are_texts():
    def ramp(t):
        return t

    path = "field_bcs.x.min"
    scan = Scan(
        _case(), {path: [Dirichlet("1 kV").to_dict(), Dirichlet(0.0).to_dict()]}
    )
    assert all(isinstance(text, str) for text in scan.coords[path][1].tolist())
    scan = Scan(_case(), {"domain.upper_bound": [["1 cm", "1 cm"], ["2 cm", "1 cm"]]})
    assert scan.coords["domain.upper_bound"][1].tolist() == [
        "['1 cm', '1 cm']",
        "['2 cm', '1 cm']",
    ]
    scan = Scan(_case(), {"particle_bcs.x": ["kill", "reflect"]})
    assert scan.coords["particle_bcs.x"][1].tolist() == ["kill", "reflect"]
    assert scan_module._label(ramp) == "ramp"


def test_short_names_replace_the_paths_in_the_results():
    values = {TEMPERATURE: ["2 eV", "4 eV"], "nvel": [2, 3]}
    plain = Scan(_case(), values)
    scan = Scan(_case(), values, names={"temperature": TEMPERATURE})
    assert scan.sizes == {"temperature": 2, "nvel": 2}
    assert scan.points[2] == {"temperature": "4 eV", "nvel": 2}
    dim, found, attrs = scan.coords["temperature"]
    assert dim == "temperature"
    assert attrs == {"units": "eV", "parameter": TEMPERATURE}
    np.testing.assert_array_equal(found, [2.0, 4.0])
    assert scan.coords["nvel"][2] == {}
    # the cases are those of the paths
    assert [c.to_dict() for c in scan] == [c.to_dict() for c in plain]


@pytest.mark.parametrize(
    ("names", "dimension"),
    [
        ({}, DENSITY),
        ({"n": DENSITY}, "n"),
        ({"T": TEMPERATURE}, "T"),
        ({"T": TEMPERATURE, "n": DENSITY}, "n"),
    ],
)
def test_a_zipped_group_has_the_first_short_name(names, dimension):
    scan = Scan(
        _case(),
        {DENSITY: ["1e15 m^-3", "2e15 m^-3"], TEMPERATURE: ["2 eV", "4 eV"]},
        zipped=[[DENSITY, TEMPERATURE]],
        names=names,
    )
    assert scan.sizes == {dimension: 2}
    assert {c[0] for c in scan.coords.values()} == {dimension}
    short = {path: name for name, path in names.items()}
    assert list(scan.coords) == [short.get(p, p) for p in (DENSITY, TEMPERATURE)]
    assert set(scan.points[0]) == set(scan.coords)


@pytest.mark.parametrize(
    ("names", "error", "match"),
    [
        ({"n": DENSITY}, KeyError, "unknown scan parameter"),
        ({"a b": TEMPERATURE}, ValueError, "Python name"),
        ({1: TEMPERATURE}, ValueError, "Python name"),
        ({"T": TEMPERATURE, "Te": TEMPERATURE}, ValueError, "two names"),
        ({"nvel": TEMPERATURE}, ValueError, "path of another"),
        ([("T", TEMPERATURE)], TypeError, "mapping"),
    ],
)
def test_bad_short_names_are_refused(names, error, match):
    with pytest.raises(error, match=match):
        Scan(_case(), {TEMPERATURE: ["2 eV"], "nvel": [2]}, names=names)


def test_a_scan_without_parameters_has_no_dimensions():
    scan = Scan(_case())
    assert (len(scan), scan.points, scan.sizes, scan.coords) == (1, ({},), {}, {})


@pytest.mark.parametrize(
    ("path", "value", "steps", "end"),
    [
        # a new step or end keeps the other one, a new number of steps the time step
        ("timing.dt", "5 ps", 200, 1e-9),
        ("timing.t_end", "2 ns", 200, 2e-9),
        ("timing.num_steps", 50, 50, 5e-10),
    ],
)
def test_a_change_of_the_timing_sets_the_third(path, value, steps, end):
    case = _case()
    for changed in (case.replace(path, value), Scan(case, {path: [value]})[0]):
        assert changed.timing.num_steps == steps
        assert changed.timing.t_end == pytest.approx(end)
