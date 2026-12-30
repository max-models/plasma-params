"""Collisions with a background gas and pairs of sources, alone and in a case."""

import dataclasses

import pytest

from plasma_params import (
    BackgroundGas,
    Capabilities,
    Case,
    Collision,
    CrossSectionTable,
    Domain,
    LoadingRegion,
    Normalization,
    Species,
    SurfaceSource,
    UnsupportedError,
    VolumeSource,
)
from plasma_params.schema import validation_errors
from plasma_params.testing import assert_roundtrip

ELASTIC = {
    "species": "e",
    "type": "elastic",
    "background": "Ar",
    "cross_section": {"constant": "1e-19 m^2"},
}
IONIZATION = {
    "species": "e",
    "type": "ionization",
    "background": "Ar",
    "cross_section": {
        "energy": ["15.76 eV", "0.1 keV"],
        "sigma": ["0 m^2", "2.7e-16 cm^2"],
    },
    "threshold": "15.76 eV",
    "products": {"electron": "e", "ion": "i"},
    "name": "ionization of argon",
}


def case(**groups) -> Case:
    return Case(
        **{
            "domain": Domain(ndim=1, upper_bound="1 cm"),
            "species": [
                Species(name="e", mass=1.0, charge=-1.0),
                Species(name="i", mass=9.0, charge=1.0),
            ],
            "backgrounds": [BackgroundGas("Ar", temperature="300 K", pressure=1.0)],
            **groups,
        }
    )


def test_the_file_form_of_a_collision_has_only_what_was_given():
    collision = Collision.from_dict(IONIZATION)
    assert collision.cross_section.energy == (15.76, 100.0)
    assert collision.cross_section.sigma == pytest.approx((0.0, 2.7e-20))
    assert collision.loss == 15.76
    assert set(collision.to_dict()) == set(IONIZATION)
    assert Collision.from_dict(ELASTIC).to_dict() == ELASTIC
    assert_roundtrip(collision)
    assert_roundtrip(case(collisions=[ELASTIC, IONIZATION]))


def test_the_energy_that_a_collision_takes():
    excitation = {**ELASTIC, "type": "excitation", "threshold": "12 eV"}
    assert Collision.from_dict(excitation).loss == 12.0
    assert Collision.from_dict({**excitation, "energy_loss": "11 eV"}).loss == 11.0
    inverse = {**ELASTIC, "type": "superelastic", "energy_loss": "11 eV"}
    assert Collision.from_dict(inverse).loss == -11.0


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"species": ""}, "species is a name"),
        ({"type": "elastik"}, "type is one of"),
        ({"energy_frame": "moon"}, "energy_frame is one of"),
        ({"scattering": ""}, "scattering is a name"),
        ({"energy_sharing": 3}, "energy_sharing is a name"),
        ({"name": ""}, "name is a text"),
        ({"threshold": -1.0}, "threshold must be one finite number"),
        ({"threshold": None}, "threshold must be one finite number"),
        ({"energy_loss": float("inf")}, "energy_loss must be one finite number"),
        ({"type": "superelastic"}, "needs the energy_loss"),
        ({"products": {"ion": 3}}, "products are names of species"),
        ({"products": ["i"]}, "products are names of species"),
        ({"cross_section": None}, "needs a cross_section"),
        ({"cross_section": 1e-19}, "cross_section"),
        ({"cross_section": {}}, "either a constant or a table"),
        ({"cross_section": {"constant": -1.0}}, "finite and >= 0"),
        (
            {"cross_section": {"constant": 1.0, "energy": [0, 1], "sigma": [1, 1]}},
            "either a constant or a table",
        ),
        ({"cross_section": {"energy": 1.0, "sigma": [1.0]}}, "energy is a list"),
        ({"cross_section": {"energy": [1.0], "sigma": [1.0]}}, "two or more energies"),
        ({"cross_section": {"energy": [0, 1], "sigma": [1.0]}}, "two or more energies"),
        ({"cross_section": {"energy": [1, 0], "sigma": [1, 1]}}, "increasing"),
        ({"cross_section": {"energy": [0, 1], "sigma": [1, -1]}}, "finite and >= 0"),
        ({"treshold": 1.0}, "unknown parameter"),
    ],
)
def test_a_wrong_collision_is_an_error(changes, match):
    data = {**ELASTIC, **changes}
    with pytest.raises(ValueError, match=match):
        Collision.from_dict(data)
    assert validation_errors(data, Collision)
    whole = {**case().to_dict(), "collisions": [data]}
    assert any("collisions.0" in problem for problem in validation_errors(whole))


@pytest.mark.parametrize(
    ("collisions", "match"),
    [
        ([{**ELASTIC, "species": "p"}], r"no species \['p'\]"),
        ([{**IONIZATION, "products": {"ion": "p"}}], r"no species \['p'\]"),
        ([{**ELASTIC, "background": "He"}], "no background 'He'"),
        ([IONIZATION, IONIZATION], "names of the collisions of a species must differ"),
    ],
)
def test_a_collision_that_does_not_fit_the_case_is_an_error(collisions, match):
    with pytest.raises(ValueError, match=match):
        case(collisions=collisions)


def test_two_species_may_have_collisions_of_one_name():
    named = {**ELASTIC, "name": "elastic"}
    assert len(case(collisions=[named, {**named, "species": "i"}]).collisions) == 2


def test_collisions_that_are_no_list_are_an_error():
    with pytest.raises(TypeError, match="collisions is a list"):
        case(collisions=ELASTIC)
    with pytest.raises(TypeError, match="got None"):
        case(collisions=[None])


def test_collisions_stay_in_ev_in_a_normalized_case():
    normalization = Normalization(number_density=1e16, temperature="2 eV")
    collisions = [{**ELASTIC, "threshold": 3.0}]
    normalized = case(normalization=normalization, collisions=collisions)
    assert normalized.collisions[0].threshold == 3.0
    data = normalized.to_dict()
    assert data["collisions"][0]["threshold"] == "3 eV"
    assert not validation_errors(data)
    data["collisions"][0]["threshold"] = -1.0
    assert validation_errors(data)


def test_a_setting_of_a_named_collision_is_changed():
    given = case(collisions=[ELASTIC, IONIZATION])
    changed = given.replace("collisions.ionization of argon.threshold", "20 eV")
    assert changed.collisions[1].threshold == 20.0


PAIR = [VolumeSource("e", 1e20, pair="a"), VolumeSource("i", 1e20, pair="a")]


def test_sources_with_one_label_are_a_pair():
    given = case(sources=PAIR)
    assert given.sources[0].to_dict()["pair"] == "a"
    assert_roundtrip(given)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"pair": "b"}, "needs two or more species"),
        ({"species": "e"}, "needs two or more species"),
        ({"rate_density": 2e20}, "one rate_density and one region"),
        (
            {"region": LoadingRegion(lower_bound=0.0, upper_bound=1e-3)},
            "one rate_density and one region",
        ),
    ],
)
def test_a_pair_that_does_not_fit_is_an_error(changes, match):
    with pytest.raises(ValueError, match=match):
        case(sources=[PAIR[0], dataclasses.replace(PAIR[1], **changes)])


def test_the_label_of_a_pair_is_a_text():
    with pytest.raises(ValueError, match="pair is a label"):
        VolumeSource("e", 1.0, pair=0)
    assert validation_errors(
        {"type": "volume", "species": "e", "rate_density": 1.0, "pair": 0}, VolumeSource
    )


def test_what_a_code_does_not_support():
    given = case(collisions=[ELASTIC, IONIZATION], sources=PAIR)
    assert Capabilities("all").problems(given) == []
    code = Capabilities("one", collisions="elastic", source_pairs=False)
    with pytest.raises(UnsupportedError) as error:
        code.check(given)
    assert error.value.problems == [
        "species 'e': ionization collisions with 'Ar'",
        "species 'e': a source in a pair",
        "species 'i': a source in a pair",
    ]
    surface = case(sources=[SurfaceSource("e", "x/min", 1.0)])
    assert code.problems(surface) == []
    with pytest.raises(ValueError, match="collisions: unknown"):
        Capabilities("one", collisions=("elastik",))


def test_a_cross_section_is_equal_to_the_one_read_back():
    table = CrossSectionTable(energy=[0.0, 1.0], sigma=[1e-20, 2e-20])
    assert CrossSectionTable.from_dict(table.to_dict()) == table
