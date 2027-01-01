"""A whole run: `Case`."""

import json
from dataclasses import dataclass

import pytest
import yaml

from plasma_params import (
    SCHEMA_VERSION,
    Absorbing,
    Axis,
    Capabilities,
    Case,
    DensityPerturbation,
    Dirichlet,
    Domain,
    FieldBCs,
    InitialLoading,
    Kill,
    LoadingRegion,
    ParticleBC,
    ParticleBCs,
    Periodic,
    RandomParams,
    Species,
    Timing,
    UniformGrid,
    UnsupportedError,
    read_case_file,
)
from plasma_params.scales import resolution_issues
from plasma_params.testing import assert_roundtrip


def _case(**kwargs):
    params = {
        "domain": Domain(ndim=2, upper_bound=["2 cm", "1 cm"]),
        "timing": Timing(dt="10 ps", num_steps=100),
        "species": [
            Species("e-", number_density="1e15 m^-3", temperature="3 eV"),
            Species("Ar+", number_density="1e15 m^-3", temperature="0.03 eV"),
        ],
        "field_bcs": FieldBCs(x=(Dirichlet("1 kV"), Dirichlet(0.0)), y=Periodic()),
        "particle_bcs": ParticleBCs(x="kill", y="periodic"),
        "random": RandomParams(seed=3),
    }
    params.update(kwargs)
    return Case(**params)


def test_a_case_round_trips():
    case = _case()
    assert_roundtrip(case)
    data = case.to_dict()
    assert list(data) == [
        "schema_version",
        "domain",
        "timing",
        "field_bcs",
        "particle_bcs",
        "random",
        "species",
        "equations",
        "nvel",
    ]
    assert data["schema_version"] == SCHEMA_VERSION
    assert Case.from_dict(data).species_named("Ar+").temperature == pytest.approx(
        0.03 * 1.602176634e-19
    )
    minimal = Case(domain={"ndim": 1})
    assert minimal.to_dict() == {
        "schema_version": SCHEMA_VERSION,
        "domain": Domain().to_dict(),
        "equations": "electrostatic",
        "nvel": 3,
    }
    assert_roundtrip(minimal)


def test_groups_from_mappings():
    case = Case.from_dict(
        {
            "schema_version": SCHEMA_VERSION,
            "domain": {"ndim": 1, "upper_bound": "1 cm"},
            "timing": {"dt": "1 ps", "num_steps": 10},
            "species": [{"particle": "e-", "temperature": "1 eV"}],
            "field_bcs": {"x": {"type": "dirichlet", "min": "0 V", "max": "5 kV"}},
            "particle_bcs": {"x": "kill"},
            "nvel": 1,
        }
    )
    assert isinstance(case.domain, Domain) and case.domain.upper_bound == (0.01,)
    assert case.field_bcs.get_bc("x", "max").value == 5000.0
    assert case.species[0].name == "e-" and case.nvel == 1


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"domain": None}, "needs a domain"),
        (
            {"field_bcs": FieldBCs(x=Dirichlet(0.0))},
            r"field_bcs are along \['x'\], the domain has \['x', 'y'\]",
        ),
        (
            {"particle_bcs": ParticleBCs(x=Kill(), y=Kill(), z=Kill())},
            r"particle_bcs are along \['x', 'y', 'z'\]",
        ),
        (
            {"particle_bcs": ParticleBCs(x="kill", y="reflect")},
            "axis y: the field is periodic, the particles are not periodic on both faces",
        ),
        (
            {
                "field_bcs": FieldBCs(x=Dirichlet(0.0), y=Dirichlet(0.0)),
                "particle_bcs": ParticleBCs(x="kill", y="periodic"),
            },
            "axis y: the field is not periodic, the particles are periodic",
        ),
        ({"species": [Species("e-"), Species("e-")]}, r"repeated: \['e-'\]"),
        ({"nvel": 4}, "nvel is 1, 2 or 3"),
        ({"nvel": 1.5}, "nvel must be an integer"),
        (
            {
                "nvel": 1,
                "species": [Species("e-", loading=InitialLoading(drift=[1.0, 2.0]))],
            },
            "drift has 2 components, the model nvel = 1",
        ),
        (
            {
                "species": [
                    Species(
                        "e-",
                        loading=InitialLoading(
                            perturbations=[DensityPerturbation(amplitude=0.1, axis=2)]
                        ),
                    )
                ]
            },
            "perturbation along axis 2, the grid has 2",
        ),
    ],
)
def test_inconsistent_cases(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _case(**kwargs)


def test_one_error_lists_every_problem():
    with pytest.raises(ValueError) as caught:
        _case(species=[Species("e-"), Species("e-")], nvel=0)
    assert str(caught.value).count("\n  - ") == 2


def test_species_is_a_list():
    with pytest.raises(TypeError, match="species is a list"):
        _case(species=Species("e-"))
    with pytest.raises(KeyError, match="no species 'p\\+'"):
        _case().species_named("p+")


def test_the_particle_boundaries_of_a_species():
    own = ParticleBCs(x=(None, "reflect"))
    case = _case(species=[Species("e-", particle_bcs=own), Species("Ar+")])
    assert case.species_named("e-").particle_bcs == own
    with pytest.raises(ValueError, match="species 'e-': particle_bcs along \\['z'\\]"):
        _case(
            species=[
                Species("e-", particle_bcs=ParticleBCs(x="kill", y="kill", z="kill"))
            ]
        )
    with pytest.raises(
        ValueError, match="axis y: the field is periodic, species 'e-' are not periodic"
    ):
        _case(species=[Species("e-", particle_bcs=ParticleBCs(x="kill", y="reflect"))])
    with pytest.raises(
        ValueError, match=r"particle_bcs leave faces unset: \['x min'\]"
    ):
        _case(particle_bcs=ParticleBCs(x=(None, "kill"), y="periodic"))


def test_a_half_periodic_particle_axis_is_allowed():
    bcs = ParticleBCs(x="kill", y=(ParticleBC.REFLECT, ParticleBC.PERIODIC))
    case = _case(
        field_bcs=FieldBCs(x=Dirichlet(0.0), y=Dirichlet(0.0)), particle_bcs=bcs
    )
    assert case.particle_bcs == bcs


def test_check_resolution_takes_the_time_step_of_the_case():
    case = _case()
    # the cold argon sets the total Debye length, 40 um
    assert case.check_resolution(dx=2e-5) == []
    issues = case.check_resolution(dx=1e-4)
    assert [i.criterion for i in issues] == ["debye_length"]
    assert [i.criterion for i in case.check_resolution(dx=2e-5, dt=1e-9)] == [
        "plasma_frequency",
        "particle_cfl",
    ]
    with pytest.raises(ValueError, match="needs dt"):
        _case(timing=None).check_resolution(dx=2e-5)


def test_check_resolution_takes_the_node_spacing_of_a_uniform_grid():
    # y is periodic: 1 cm over 250 cells is 40 um, x bounded: 2 cm over 1000 cells is 20 um
    grid = UniformGrid(ndim=2, upper_bound=["2 cm", "1 cm"], num_gridpoints=[1001, 250])
    case = _case(domain=grid)
    assert case.check_resolution() == case.check_resolution(dx=(2e-5, 4e-5))
    coarse = _case(
        domain=UniformGrid(ndim=2, upper_bound=["2 cm", "1 cm"], num_gridpoints=11)
    )
    assert [i.criterion for i in coarse.check_resolution()] == ["debye_length"]
    with pytest.raises(ValueError, match="not a UniformGrid"):
        _case().check_resolution()


def test_a_code_sets_its_own_group_classes():
    @dataclass
    class Grid(Domain):
        cells: int = 64

    @dataclass
    class GridCase(Case):
        group_classes = {**Case.group_classes, "domain": Grid}

    case = GridCase.from_dict(
        {"schema_version": SCHEMA_VERSION, "domain": {"ndim": 1, "cells": 8}}
    )
    assert isinstance(case.domain, Grid) and case.domain.cells == 8
    assert_roundtrip(case)


def test_a_loading_region_in_the_domain():
    domain = Domain(ndim=2, upper_bound=1.0)
    domain.check_region(LoadingRegion())
    domain.check_region(LoadingRegion(lower_bound=0.2, upper_bound=0.5))
    domain.check_region(LoadingRegion(lower_bound=[0.0, 0.5], upper_bound=[1.0, 1.0]))
    with pytest.raises(ValueError, match="leaves the domain"):
        domain.check_region(LoadingRegion(lower_bound=0.5, upper_bound=1.5))
    with pytest.raises(ValueError, match="needs 2 values"):
        domain.check_region(
            LoadingRegion(lower_bound=[0.0, 0.0, 0.0], upper_bound=[1.0, 1.0, 1.0])
        )


def test_a_case_reads_and_writes_a_yaml_file(tmp_path):
    case = _case()
    path = tmp_path / "case.yaml"
    assert case.to_file(path) == path
    text = path.read_text()
    assert text.splitlines()[0] == (
        "# yaml-language-server: "
        "$schema=https://max-models.github.io/plasma-params/case.schema.json"
    )
    assert Case.from_file(path) == case
    assert Case.from_file(path).to_dict() == case.to_dict()
    # a YAML file without the header (or with any other comments) reads the same
    plain = tmp_path / "plain.yaml"
    plain.write_text(yaml.safe_dump(case.to_dict(), sort_keys=False))
    assert Case.from_file(plain) == case


def test_the_shared_case_file_reads_with_from_file_and_a_yaml_parser():
    from plasma_params.cases import case_file

    path = case_file("two_stream")
    assert (
        Case.from_file(path).to_dict()
        == Case.from_dict(yaml.safe_load(path.read_text())).to_dict()
    )


def test_every_shared_case_round_trips_through_a_yaml_file(tmp_path):
    from plasma_params.cases import case_file

    paths = sorted(case_file("two_stream").parent.glob("*.yaml"))
    assert paths
    for path in paths:
        case = Case.from_file(path)
        written = case.to_file(tmp_path / path.name)
        assert Case.from_file(written) == case
        assert Case.from_file(written).to_dict() == case.to_dict()


def test_a_case_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        Case.from_file(tmp_path / "missing.yaml")
    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    with pytest.raises(ValueError, match="holds a mapping"):
        Case.from_file(empty)
    bad = tmp_path / "bad.yaml"
    bad.write_text("- not\n- a mapping\n")
    with pytest.raises(ValueError, match="holds a mapping"):
        Case.from_file(bad)
    with pytest.raises(yaml.YAMLError):
        bad.write_text("domain: [1, 2\n")
        Case.from_file(bad)


def test_axis_faces_need_a_cylindrical_domain_starting_at_zero():
    domain = Domain(ndim=2, upper_bound=["2 cm", "1 cm"], coordinates="cylindrical")
    case = _case(
        domain=domain,
        field_bcs=FieldBCs(x=(Axis(), Dirichlet("1 kV")), y=Periodic()),
        particle_bcs=ParticleBCs(x=("axis", "kill"), y="periodic"),
    )
    assert case.radial_axis == 0
    assert_roundtrip(case)
    assert Case.from_dict(case.to_dict()).radial_axis == 0

    with pytest.raises(ValueError, match="only in a cylindrical domain"):
        _case(
            domain=Domain(ndim=2, upper_bound=["2 cm", "1 cm"]),
            field_bcs=FieldBCs(x=(Axis(), Dirichlet(0.0)), y=Periodic()),
        )
    with pytest.raises(ValueError, match="needs lower_bound 0 on axis x"):
        _case(
            domain=Domain(
                ndim=2,
                lower_bound=[1e-3, 0.0],
                upper_bound=["2 cm", "1 cm"],
                coordinates="cylindrical",
            ),
            field_bcs=FieldBCs(x=(Axis(), Dirichlet(0.0)), y=Periodic()),
        )
    with pytest.raises(ValueError, match="needs lower_bound 0 on axis y"):
        _case(
            domain=Domain(
                ndim=2,
                lower_bound=[0.0, -1e-3],
                upper_bound=["2 cm", "1 cm"],
                coordinates="cylindrical",
            ),
            particle_bcs=ParticleBCs(y=("axis", "kill"), x="kill"),
        )
    with pytest.raises(ValueError, match="more than one radial axis"):
        _case(
            domain=domain,
            field_bcs=FieldBCs(x=(Axis(), Dirichlet(0.0)), y=Periodic()),
            particle_bcs=ParticleBCs(y=("axis", "kill"), x="kill"),
        )


def test_a_cylindrical_resolution_check_uses_the_radial_axis():
    species = Species(
        "e-",
        number_density="1e16 m^-3",
        temperature="2 eV",
        particles_per_cell=10,
    )
    grid = UniformGrid(
        ndim=2,
        upper_bound=["2 cm", "1 cm"],
        num_gridpoints=[101, 51],
        coordinates="cylindrical",
    )
    case = _case(
        domain=grid,
        species=[species],
        field_bcs=FieldBCs(x=(Axis(), Dirichlet(0.0)), y=Periodic()),
        particle_bcs=ParticleBCs(x=("axis", "kill"), y="periodic"),
    )
    issues = case.check_resolution(dt=1e-12)
    errors = resolution_issues(
        [species],
        grid.node_spacing(case.field_bcs),
        1e-12,
        ndim=2,
        radial_axis=0,
        radial_bounds=(grid.upper_bound[0] - 2e-4, grid.upper_bound[0]),
        nvel=case.nvel,
    )
    assert [(i.criterion, i.species, i.value) for i in issues] == [
        (i.criterion, i.species, i.value) for i in errors
    ]
    with pytest.raises(ValueError, match="needs radial_axis"):
        _case(
            domain=Domain(
                ndim=2,
                upper_bound=["2 cm", "1 cm"],
                coordinates="cylindrical",
            ),
            species=[species],
        ).check_resolution(dx=1e-4, dt=1e-12)
    with pytest.raises(ValueError, match=r"radial_axis is one of 0\.\.1"):
        _case(
            domain=Domain(
                ndim=2,
                upper_bound=["2 cm", "1 cm"],
                coordinates="cylindrical",
            ),
            species=[species],
        ).check_resolution(dx=1e-4, dt=1e-12, radial_axis=2)


def test_a_species_axis_face_sets_the_radial_axis():
    species = Species(
        "e-",
        number_density="1e16 m^-3",
        temperature="2 eV",
        particles_per_cell=10,
        particle_bcs=ParticleBCs(x=("axis", "kill")),
    )
    grid = UniformGrid(
        ndim=2,
        upper_bound=["2 cm", "1 cm"],
        num_gridpoints=[101, 51],
        coordinates="cylindrical",
    )
    case = _case(
        domain=grid,
        species=[species],
        field_bcs=FieldBCs(x=(Dirichlet(0.0), Dirichlet(0.0)), y=Periodic()),
        particle_bcs=ParticleBCs(x=("kill", "kill"), y="periodic"),
    )
    assert case.problems() == []
    assert case.radial_axis == 0
    issues = case.check_resolution(dt=1e-12)
    errors = resolution_issues(
        [species],
        grid.node_spacing(case.field_bcs),
        1e-12,
        ndim=2,
        radial_axis=0,
        radial_bounds=(grid.upper_bound[0] - 2e-4, grid.upper_bound[0]),
        nvel=case.nvel,
    )
    assert [(i.criterion, i.species, i.value) for i in issues] == [
        (i.criterion, i.species, i.value) for i in errors
    ]


def test_a_cylindrical_resolution_check_validates_the_dx_length():
    case = _case(
        domain=Domain(
            ndim=2,
            upper_bound=["1 cm", "1 cm"],
            coordinates="cylindrical",
        ),
        field_bcs=FieldBCs(x=Dirichlet(0.0), y=Dirichlet(0.0)),
        particle_bcs=ParticleBCs(x=Kill(), y=Kill()),
    )
    with pytest.raises(ValueError, match="dx needs 1 or 2 values"):
        case.check_resolution(dx=[1e-3] * 3, dt=1e-12, radial_axis=1)


def test_a_resolution_check_of_a_cylinder_with_an_angle_is_refused():
    domain = Domain(ndim=3, upper_bound="1 cm", coordinates="cylindrical")
    with pytest.raises(ValueError, match="full turn.*got 3 axes"):
        _case(
            domain=domain,
            field_bcs=FieldBCs(x=Dirichlet(0.0), y=Dirichlet(0.0), z=Dirichlet(0.0)),
            particle_bcs=ParticleBCs(x=Kill(), y=Kill(), z=Kill()),
        ).check_resolution(dx=1e-3, dt=1e-12, radial_axis=1)


def test_a_case_file_without_a_schema_version_is_of_the_latest(tmp_path):
    path = tmp_path / "case.yaml"
    base = {"domain": {"ndim": 1}, "nvel": 3}
    path.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    latest = Case.from_dict({**base, "schema_version": SCHEMA_VERSION})
    assert Case.from_file(path) == Case.from_dict(base) == latest


def test_a_case_file_refuses_an_unknown_schema_version(tmp_path):
    path = tmp_path / "case.yaml"
    base = {"domain": {"ndim": 1}, "nvel": 3}
    path.write_text(
        yaml.safe_dump({**base, "schema_version": 99}, sort_keys=False),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match=r"case\.yaml.*unknown schema_version.*99.*expected 1"
    ):
        Case.from_file(path)
    path.write_text(
        yaml.safe_dump({**base, "schema_version": True}, sort_keys=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"case\.yaml.*unknown schema_version"):
        Case.from_file(path)
    path.write_text(
        yaml.safe_dump({**base, "schema_version": SCHEMA_VERSION}, sort_keys=False),
        encoding="utf-8",
    )
    assert Case.from_file(path) == Case(domain=Domain(ndim=1))
    with pytest.raises(ValueError, match=r"unknown schema_version.*99"):
        Case.from_dict({**base, "schema_version": 99})


def test_a_case_writes_its_schema_version(tmp_path):
    case = _case()
    path = case.to_file(tmp_path / "case.yaml")
    data = yaml.safe_load(path.read_text())
    assert data["schema_version"] == SCHEMA_VERSION
    assert list(data)[0] == "schema_version"
    assert Case.from_file(path) == case


@pytest.mark.parametrize("indent", [None, 2, "\t"])
def test_a_json_file_is_a_case_too(tmp_path, indent):
    case = _case()
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case.to_dict(), indent=indent))
    assert Case.from_file(path) == case
    changed = Case.from_file(path, {"nvel": 2})
    assert changed == case.replace("nvel", 2)


def test_a_case_is_written_as_json_by_its_name(tmp_path):
    case = _case()
    path = case.to_file(tmp_path / "case.json")
    assert json.loads(path.read_text()) == case.to_dict()
    assert Case.from_file(path) == case


def test_a_malformed_json_file_is_named(tmp_path):
    path = tmp_path / "case.json"
    path.write_text('{"domain": {"ndim": 1},}')
    with pytest.raises(ValueError, match=r"case\.json.*line 1"):
        Case.from_file(path)


def test_a_case_keeps_the_settings_of_each_code(tmp_path):
    own = {"one": {"model": "A", "solver": {"tolerance": 1e-6}}, "two": {"level": 3}}
    case = Case(domain=Domain(ndim=1), codes=own)
    own["one"]["solver"]["tolerance"] = 1.0  # the case has a copy
    assert case.codes["one"]["solver"] == {"tolerance": 1e-6}
    assert Case.from_file(case.to_file(tmp_path / "case.yaml")) == case
    finer = case.replace("codes.two.level", 4)
    assert (case.codes["two"], finer.codes["two"]) == ({"level": 3}, {"level": 4})
    assert "codes" not in Case(domain=Domain(ndim=1)).to_dict()


def test_a_case_names_its_equations(tmp_path):
    plain = Case(domain=Domain(ndim=1))
    assert plain.equations == "electrostatic"
    path = tmp_path / "case.yaml"
    path.write_text("schema_version: 1\ndomain: {ndim: 1}\n")
    assert Case.from_file(path) == plain
    darwin = plain.replace("equations", "darwin")
    assert Case.from_file(darwin.to_file(path)) == darwin != plain
    scaled = {**darwin.to_dict(), "normalization": {"length": "1 mm", "time": "1 ns"}}
    assert Case.from_dict(scaled).to_dict()["equations"] == "darwin"
    for wrong in ("Darwin", None, ["darwin"]):
        with pytest.raises(ValueError, match="equations is one of .*'maxwell'"):
            Case(domain=Domain(ndim=1), equations=wrong)


def test_a_code_without_the_equations_refuses_the_case():
    darwin = Case(domain=Domain(ndim=1), equations="darwin")
    with pytest.raises(UnsupportedError, match="the darwin equations"):
        darwin.check(Capabilities("a code that names none"))
    darwin.check(Capabilities("b", equations=("electrostatic", "darwin")))
    with pytest.raises(UnsupportedError, match="the electrostatic equations"):
        Case(domain=Domain(ndim=1)).check(Capabilities("c", equations="darwin"))
    with pytest.raises(ValueError, match="equations: unknown"):
        Capabilities("d", equations="Darwin")


def test_the_content_of_a_file_has_the_changes(tmp_path):
    path = tmp_path / "case.yaml"
    path.write_text(
        "schema_version: 1\ndomain: {ndim: 1}\ntiming: {dt: 1 ns, t_end: 5 ns}"
    )
    changes = {"timing.num_steps": 3, "random.seed": 7}
    data = read_case_file(path, changes)
    assert data == {
        "schema_version": 1,
        "domain": {"ndim": 1},
        "timing": {"dt": "1 ns", "num_steps": 3},
        "random": {"seed": 7},
    }
    assert Case.from_dict(data) == Case.from_file(path, changes)


def test_a_file_is_read_with_changes(tmp_path):
    path = tmp_path / "case.yaml"
    path.write_text(
        "schema_version: 1\ndomain: {ndim: 1}\ntiming: {dt: 1 ns, num_steps: 100}\n"
        "species:\n- {particle: e-, number_density: 1e15}\noutput:\n"
    )
    case = Case.from_file(
        path,
        {
            "timing.dt": "2 ns",
            "species.e-.temperature": "3 eV",
            "output.every": 5,  # the file has an empty group
            "codes.one.solver.tolerance": 1e-6,  # and lacks this one
        },
    )
    assert (case.timing.dt, case.timing.num_steps) == (2e-9, 100)
    assert case.species[0].temperature == Species("e-", temperature="3 eV").temperature
    assert case.output.every == 5
    assert case.codes == {"one": {"solver": {"tolerance": 1e-6}}}
    assert Case.from_file(path, {}) == Case.from_file(path)


@pytest.mark.parametrize(
    ("written", "changes", "expected"),
    [
        ("dt: 1 ns, t_end: 100 ns", {"num_steps": 50}, (1e-9, 50e-9, 50)),
        ("dt: 1 ns, num_steps: 100", {"t_end": "50 ns"}, (1e-9, 50e-9, 50)),
        ("num_steps: 100, t_end: 100 ns", {"dt": "2 ns"}, (2e-9, 100e-9, 50)),
        ("dt: 1 ns, t_end: 100 ns", {"dt": "2 ns"}, (2e-9, 100e-9, 50)),
        (
            "dt: 1 ns, t_end: 100 ns, num_steps: 100",
            {"num_steps": 50, "t_end": "100 ns"},
            (2e-9, 100e-9, 50),
        ),
    ],
)
def test_a_changed_time_replaces_one_of_the_others(
    tmp_path, written, changes, expected
):
    path = tmp_path / "case.yaml"
    path.write_text(f"schema_version: 1\ndomain: {{ndim: 1}}\ntiming: {{{written}}}\n")
    timing = Case.from_file(path, {f"timing.{k}": v for k, v in changes.items()}).timing
    assert (timing.dt, timing.t_end, timing.num_steps) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"timing.dtt": 1.0}, ValueError, "dtt"),
        ({"timng.dt": 1.0}, ValueError, "timng"),
        ({"species.H+.weight": 1.0}, KeyError, "no item 'H\\+'"),
        ({"timing.dt.x": 1.0}, TypeError, "cannot step into 'x'"),
        (
            {"timing.dt": 1.0, "timing.t_end": 5.0, "timing.num_steps": 3},
            ValueError,
            "takes 5 steps",
        ),
    ],
)
def test_a_wrong_change_of_a_file_is_refused(tmp_path, changes, error, message):
    path = _case().to_file(tmp_path / "case.yaml")
    with pytest.raises(error, match=message) as caught:
        Case.from_file(path, changes)
    assert str(path) in str(caught.value)


def test_the_settings_of_a_code_are_not_normalized():
    case = Case.from_dict(
        {
            **_case().to_dict(),
            "normalization": {"length": "1 mm", "time": "1 ns"},
            "codes": {"one": {"width": 2.0}},
        }
    )
    assert case.codes["one"] == {"width": 2.0}
    assert case.to_dict()["codes"] == {"one": {"width": 2.0}}


@pytest.mark.parametrize(
    ("codes", "match"),
    [
        (["one"], "codes is a mapping"),
        ({1: {}}, "the name of a code"),
        ({"": {}}, "the name of a code"),
        ({"one": "A"}, "codes.one is a mapping"),
        ({"one": None}, "codes.one is a mapping"),
    ],
)
def test_the_settings_of_a_code_are_a_mapping(codes, match):
    with pytest.raises(TypeError, match=match):
        Case(domain=Domain(ndim=1), codes=codes)
    # a misspelt group stays an error, also next to them
    with pytest.raises(ValueError, match="onee"):
        Case.from_dict({"schema_version": 1, "domain": {"ndim": 1}, "onee": {}})


def test_an_absorbing_face_needs_the_maxwell_equations():
    faces = FieldBCs(x=(Dirichlet(0.0), Absorbing()))
    with pytest.raises(ValueError, match="x/max: absorbing needs the maxwell"):
        Case(domain=Domain(ndim=1), field_bcs=faces)
    case = Case(domain=Domain(ndim=1), field_bcs=faces, equations="maxwell")
    assert Case.from_dict(case.to_dict()) == case
    scaled = {**case.to_dict(), "normalization": {"length": "1 mm", "time": "1 ns"}}
    absorbing = Case.from_dict(scaled).field_bcs.get_bc("x", "max")
    assert absorbing == Absorbing()
    unaware = Capabilities("unaware", equations=("maxwell",))
    assert unaware.problems(case) == ["field boundary x/max: absorbing"]
    aware = Capabilities(
        "aware", equations=("maxwell",), field_bcs=("dirichlet", "absorbing")
    )
    aware.check(case)


def test_a_missing_domain_is_named_before_what_depends_on_it():
    with pytest.raises(ValueError, match="a case needs a domain"):
        Case.from_dict({"field_bcs": "periodic", "particle_bcs": "periodic"})


def test_the_known_parameters_are_those_of_a_file():
    data = {"domain": {"ndim": 1, "upper_bound": 1.0}, "species": [{"particel": "e-"}]}
    with pytest.raises(ValueError, match="unknown parameter.*'particel'") as error:
        Case.from_dict(data)
    assert "'particle'" in str(error.value) and "_derived" not in str(error.value)
