"""The shared case files: each reads into a consistent Case and writes back the same."""

import re

import pytest
import yaml

from plasma_params import Case, Output, UniformGrid
from plasma_params.cases import case_file, case_files, case_names, case_note
from plasma_params.scales import plasma_frequency
from plasma_params.schema import validation_errors

NEW_CASES = (
    "buneman",
    "collisionless_sheath",
    "diocotron",
    "ion_acoustic_wave",
    "landau_damping",
    "turner_ccp",
)

EXPECTED_NOTES = {
    "landau_damping": ("expected result", "1.416", "0.153"),
    "ion_acoustic_wave": ("expected result", "0.0622", "0.0154"),
    "buneman": ("expected result", "0.054", "omega_pe"),
    "diocotron": ("expected result", "0.192", "3.38e7"),
    "collisionless_sheath": ("expected result", "2.84", "bohm"),
    "turner_ccp": ("expected result", "1280", "1.4e14"),
}


def read(name):
    return Case.from_dict(yaml.safe_load(case_file(name).read_text()))


def test_the_two_stream_case():
    case = read("two_stream")
    assert isinstance(case.domain, UniformGrid)
    assert case.domain.num_gridpoints == (64, 64)
    assert case.field_bcs.periodic_axes == (True, True)
    assert case.domain.node_spacing(case.field_bcs) == pytest.approx((1 / 64, 1 / 64))
    electrons = [s for s in case.species if s.is_electron]
    assert [s.name for s in electrons] == ["beam_right", "beam_left"]
    total = sum(s.number_density for s in electrons)
    omega_pe = plasma_frequency(total, electrons[0].charge, electrons[0].mass)
    assert omega_pe * case.timing.dt == pytest.approx(0.1, rel=2e-3)
    drifts = [s.loading.drift_of(2)[0] for s in electrons]
    assert drifts == pytest.approx([1e7, -1e7])
    assert case.output == Output(every=50, products=["potential", "density"])
    assert Case.from_dict(case.to_dict()) == case


def test_the_case_library_lists_the_shipped_cases():
    assert case_names() == tuple(sorted(("two_stream", *NEW_CASES)))
    assert [path.name for path in case_files()] == [
        f"{name}.yaml" for name in case_names()
    ]
    assert case_file("two_stream").name == "two_stream.yaml"


def test_an_unknown_case_names_the_known_ones():
    with pytest.raises(
        FileNotFoundError, match=re.escape(f"the cases are {list(case_names())}")
    ):
        case_file("three_stream")


@pytest.mark.parametrize("name", case_names())
def test_every_case_file_loads_validates_schema_and_round_trips(name, tmp_path):
    path = case_file(name)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert validation_errors(data, Case) == []
    case = Case.from_file(path)
    assert case.problems() == []
    case.validate()
    assert Case.from_dict(case.to_dict()) == case
    written = case.to_file(tmp_path / path.name)
    assert Case.from_file(written) == case
    assert Case.from_file(written).to_dict() == case.to_dict()


@pytest.mark.parametrize("name", case_names())
def test_every_case_file_has_a_specific_expected_result_note(name):
    note = case_note(name)
    assert len(note.split()) >= 8
    assert re.search(r"\d", note)


@pytest.mark.parametrize("name", NEW_CASES)
def test_each_new_case_states_its_expected_result(name):
    note = case_note(name).lower()
    for fragment in EXPECTED_NOTES[name]:
        assert fragment in note


@pytest.mark.parametrize(
    "name", ("landau_damping", "ion_acoustic_wave", "buneman", "collisionless_sheath")
)
def test_the_1d_verification_cases_resolve_the_plasma(name):
    case = Case.from_file(case_file(name))
    assert case.check_resolution() == []


def test_the_diocotron_case_has_the_grounded_walls_and_periodic_y():
    case = Case.from_file(case_file("diocotron"))
    assert case.field_bcs.periodic_axes == (False, True)
    assert case.particle_bcs.pair("x") == ("kill", "kill")
    assert case.particle_bcs.pair("y") == ("periodic", "periodic")
    assert case.check_resolution() == []
    assert case.external_field.magnetic.z == 0.1
    region = case.species_named("electrons").loading.region
    assert (region.lower_bound[0], region.upper_bound[0]) == (4e-3, 6e-3)


def test_the_turner_case_drives_the_electrode_with_an_rf_waveform():
    case = Case.from_file(case_file("turner_ccp"))
    drive = case.field_bcs.get_bc("x", "min")
    assert drive.is_time_dependent
    assert drive.evaluate(t=1.0 / (4.0 * 13.56e6)) == pytest.approx(450.0, rel=1e-9)
    assert case.field_bcs.get_bc("x", "max").value == 0.0


def test_a_case_with_a_uniform_grid_reads_back():
    case = Case(domain=UniformGrid(ndim=2, upper_bound="1 cm", num_gridpoints=[9, 5]))
    assert Case.from_dict(case.to_dict()) == case


def test_the_buneman_case_seeds_its_fastest_mode():
    case = Case.from_file(case_file("buneman"))
    electrons = case.species_named("electrons")
    assert any(
        p.mode == 4 and p.amplitude > 0.0 for p in electrons.loading.perturbations
    )


def test_a_malformed_or_unknown_case_names_its_file(tmp_path):
    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("domain: [1, 2\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError, match="malformed.yaml"):
        Case.from_file(malformed)
    mapping = tmp_path / "mapping.yaml"
    mapping.write_text("- not\n- a mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping.yaml"):
        Case.from_file(mapping)
    unknown = tmp_path / "unknown.yaml"
    unknown.write_text(
        "schema_version: 1\ndomain:\n  ndim: 1\n  upper_bound: 1 m\n  bogus: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown.yaml"):
        Case.from_file(unknown)


@pytest.mark.parametrize("bc", ("periodic", "dirichlet"))
def test_an_unknown_field_bc_key_names_the_file(tmp_path, bc):
    path = tmp_path / f"unknown_{bc}.yaml"
    faces = "" if bc == "periodic" else "    min: 0 V\n    max: 0 V\n"
    path.write_text(
        "schema_version: 1\n"
        "domain:\n"
        "  ndim: 1\n"
        "  upper_bound: 1 m\n"
        "field_bcs:\n"
        "  x:\n"
        f"    type: {bc}\n"
        f"{faces}"
        "    bogus: 2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=rf"unknown_{bc}\.yaml.*bogus"):
        Case.from_file(path)


def test_a_non_mapping_field_bc_names_the_file(tmp_path):
    path = tmp_path / "non_mapping_bc.yaml"
    path.write_text(
        "domain:\n  ndim: 1\n  upper_bound: 1 m\nfield_bcs:\n  x: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non_mapping_bc.yaml"):
        Case.from_file(path)


def test_a_case_with_duplicate_species_names_names_its_file(tmp_path):
    path = tmp_path / "duplicate_species.yaml"
    path.write_text(
        "schema_version: 1\n"
        "domain:\n"
        "  ndim: 1\n"
        "  upper_bound: 1 m\n"
        "species:\n"
        "  - particle: e-\n"
        "    name: electrons\n"
        "    number_density: 1e14 m^-3\n"
        "    temperature: 1 eV\n"
        "  - particle: e-\n"
        "    name: electrons\n"
        "    number_density: 1e14 m^-3\n"
        "    temperature: 1 eV\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate_species.yaml"):
        Case.from_file(path)


def test_a_duplicate_case_name_names_both_files(tmp_path):
    (tmp_path / "duplicate.yaml").write_text("domain: {}\n", encoding="utf-8")
    (tmp_path / "duplicate.yml").write_text("domain: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"duplicate\.yaml.*duplicate\.yml"):
        case_files(tmp_path)


def test_a_missing_expected_result_note_names_its_file(tmp_path):
    path = tmp_path / "no_note.yaml"
    path.write_text("domain:\n  ndim: 1\n  upper_bound: 1 m\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no_note.yaml"):
        case_note(path)
    no_note = tmp_path / "empty_note.yaml"
    no_note.write_text(
        "# yaml-language-server: $schema=case.schema.json\n"
        "domain:\n  ndim: 1\n  upper_bound: 1 m\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="empty_note.yaml"):
        case_note(no_note)


def test_the_note_skips_the_schema_header():
    assert case_note("landau_damping").startswith("Landau damping:")
    assert "yaml-language-server" not in case_note("landau_damping")
    path = case_file("landau_damping")
    assert case_note(str(path)) == case_note(path) == case_note("landau_damping")
