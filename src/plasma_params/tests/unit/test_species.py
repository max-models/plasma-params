"""Particle species: `Species`."""

import pytest

from plasma_params import InitialLoading, Species
from plasma_params.species import ELEMENTARY_CHARGE
from plasma_params.testing import assert_roundtrip


def test_a_particle_gives_mass_and_charge():
    electrons = Species("e-", number_density="1e16 m^-3", temperature="2 eV")
    assert electrons.name == "e-"
    assert electrons.mass == pytest.approx(9.1093837e-31)
    assert electrons.charge == pytest.approx(-ELEMENTARY_CHARGE)
    assert electrons.charge_number == pytest.approx(-1.0)
    assert electrons.temperature == pytest.approx(2 * ELEMENTARY_CHARGE)
    assert electrons.thermal_speed == pytest.approx(
        (2 * ELEMENTARY_CHARGE / electrons.mass) ** 0.5
    )
    assert Species("Ar").charge == 0.0
    assert Species("Ar 2+").charge_number == pytest.approx(2.0)
    assert Species("H-", temperature="300 K").temperature == pytest.approx(
        4.1419e-21, rel=1e-4
    )


def test_the_file_form_leaves_out_what_the_particle_gives():
    ions = Species(
        "Ar+",
        name="ions",
        number_density="1e16 m^-3",
        temperature="0.1 eV",
        weight=1e6,
        particles_per_cell=50,
        loading={"drift": ["1 km/s"], "quiet": True},
    )
    params = ions.to_dict()
    assert params["particle"] == "Ar+" and params["name"] == "ions"
    assert "mass" not in params and "charge" not in params
    assert params["temperature"] == "0.1 eV"
    assert isinstance(ions.loading, InitialLoading)
    assert_roundtrip(ions)
    heavy = Species("Ar+", mass="1e-25 kg")
    assert heavy.to_dict()["mass"] == "1e-25 kg" and "charge" not in heavy.to_dict()
    assert heavy.derived == ("charge",)
    assert_roundtrip(heavy)
    custom = Species(name="heavy", mass="1e-25 kg", charge="1.6e-19 C")
    assert_roundtrip(custom)
    with pytest.raises(ValueError, match="unknown parameter"):
        Species.from_dict({"particle": "e-", "_derived": ()})
    with pytest.raises(ValueError, match="unknown parameter"):
        Species.from_dict({"particle": "e-", "subcycle": 2})


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": "x"}, "give a particle"),
        ({"mass": 1.0, "charge": 0.0}, "needs a name"),
        ({"name": "x", "mass": -1.0, "charge": 0.0}, "mass must be > 0"),
        ({"particle": "e-", "number_density": -1.0}, "number_density must be >= 0"),
        ({"particle": "e-", "weight": 0.0}, "weight must be > 0"),
        ({"particle": "e-", "particles_per_cell": 0}, "particles_per_cell must be > 0"),
        ({"particle": "e-", "particles_per_cell": 1.5}, "integer"),
    ],
)
def test_invalid_species(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Species(**kwargs)


def test_the_loading_is_an_initial_loading():
    with pytest.raises(TypeError, match="loading is an InitialLoading"):
        Species("e-", loading=[1])
