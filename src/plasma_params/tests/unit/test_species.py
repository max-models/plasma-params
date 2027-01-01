"""Particle species: `Species`."""

import pytest

from plasma_params import InitialLoading, Kill, ParticleBCs, Species
from plasma_params.constants import ELEMENTARY_CHARGE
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
    assert heavy.derived == ("charge", "charge_number")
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
        ({"name": "x", "mass": 1.0}, "give a particle"),
        ({"particle": "Xx+"}, "unknown element"),
        (
            {"name": "x", "mass": 1.0, "charge": 1.0, "charge_number": 1},
            "give one of them",
        ),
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


def test_a_custom_species_has_a_mass_and_a_charge():
    dust = Species(name="dust", mass="1e-15 kg", charge_number=-1000)
    assert dust.is_custom and not dust.is_electron and dust.particle_data is None
    assert dust.charge == pytest.approx(-1000 * ELEMENTARY_CHARGE)
    assert dust.to_dict() == {
        "name": "dust",
        "mass": "1e-15 kg",
        "charge_number": -1000.0,
        "number_density": "0 m^-3",
        "temperature": "0 eV",
    }
    assert_roundtrip(dust)
    # a charge in C gives the charge number, which need not be whole
    unit = Species(name="unit", mass=1.0, charge=1.0)
    assert unit.charge_number == pytest.approx(1 / ELEMENTARY_CHARGE)
    assert "charge_number" not in unit.to_dict()
    assert_roundtrip(unit)
    # both, when they agree
    both = Species(
        name="x", mass=1.0, charge_number=0.5, charge=0.5 * ELEMENTARY_CHARGE
    )
    assert both.derived == ()
    assert_roundtrip(both)


def test_a_particle_with_overrides():
    electrons = Species("electron", mass="1e-29 kg")
    assert electrons.is_electron and not electrons.is_custom
    assert electrons.particle_data.symbol == "e-"
    assert electrons.charge_number == -1.0
    half = Species("Ar+", charge_number=0.5)
    assert half.charge == pytest.approx(0.5 * ELEMENTARY_CHARGE)
    assert half.derived == ("mass", "charge")
    assert half.to_dict()["charge_number"] == 0.5
    assert_roundtrip(half)
    assert not Species("p+").is_electron
    assert Species("Ar").charge_number == 0.0


def test_a_species_has_its_own_particle_bcs():
    electrons = Species("e-", particle_bcs={"x": {"max": "reflect"}})
    assert electrons.particle_bcs == ParticleBCs(x=(None, "reflect"))
    assert electrons.to_dict()["particle_bcs"] == {"x": {"max": "reflect"}}
    assert_roundtrip(electrons)
    run = ParticleBCs(x=Kill())
    assert electrons.particle_bcs.over(run) == ParticleBCs(x=("kill", "reflect"))
    with pytest.raises(TypeError, match="particle_bcs is a ParticleBCs"):
        Species("e-", particle_bcs=["kill"])


def test_temperatures_per_velocity_component():
    plain = Species("e-", temperature="2 eV")
    assert plain.temperatures(3) == pytest.approx((2 * ELEMENTARY_CHARGE,) * 3)
    assert plain.thermal_speeds(1) == pytest.approx((plain.thermal_speed,))
    hot = Species(
        "e-",
        temperature="2 eV",
        loading={"temperatures": ["1 eV", "4 eV", "4 eV"]},
    )
    assert hot.temperatures(3) == pytest.approx(
        (ELEMENTARY_CHARGE, 4 * ELEMENTARY_CHARGE, 4 * ELEMENTARY_CHARGE)
    )
    assert hot.thermal_speeds(3)[1] == pytest.approx(2 * hot.thermal_speeds(3)[0])
    with pytest.raises(ValueError, match="3 values for 2 velocity components"):
        hot.temperatures(2)


@pytest.mark.parametrize(
    "temperature", ["25 J", "1971139359808563 J", "213876637858041 J"]
)
def test_a_temperature_in_eV_reads_back_exactly(temperature):
    # found by the property-based round trips: J -> eV -> J moved these by an ulp
    species = Species(name="a", mass=1.0, charge_number=1, temperature=temperature)
    assert Species.from_dict(species.to_dict()).temperature == species.temperature
    loading = InitialLoading(temperatures=[0.0, "2.5 eV", "1e-9 J"])
    assert InitialLoading.from_dict(loading.to_dict()) == loading
