"""Background gases: pressure and density, the profile, the case and normalized units."""

import dataclasses
import json
import math

import astropy.units as u
import numpy as np
import pytest
import yaml

from plasma_params import (
    BackgroundGas,
    Capabilities,
    Case,
    Dirichlet,
    Domain,
    FieldBCs,
    Normalization,
    ParticleBCs,
    Periodic,
    Scan,
    SpaceFunction,
    Species,
    UniformGrid,
    particle,
    validate,
)
from plasma_params.boundary import RF, FaceProfile
from plasma_params.capabilities import UnsupportedError
from plasma_params.constants import BOLTZMANN_CONSTANT, ELECTRON_MASS
from plasma_params.schema import SchemaError, validation_errors
from plasma_params.testing import assert_roundtrip

#: 1 Pa at 300 K, from p = n k_B T with k_B = 1.380649e-23 J/K
DENSITY_1PA_300K = 1.0 / (1.380649e-23 * 300.0)
GRID = UniformGrid(ndim=1, upper_bound="2 cm", num_gridpoints=5)

GASES = {
    "pressure": {"particle": "Ar", "temperature": "300 K", "pressure": "1 Pa"},
    "density": {"particle": "He", "temperature": "0.03 eV", "number_density": 9.64e20},
    "both": {
        "particle": "Ar",
        "temperature": "300 K",
        "pressure": 1.0,
        "number_density": DENSITY_1PA_300K,
    },
    "profile": {
        "particle": "Ar",
        "name": "argon",
        "temperature": "300 K",
        "pressure": "5 mbar",
        "profile": "1 - 0.5 * x / 0.02",
        "drift": ["10 m/s", 0.0, "-1 km/s"],
    },
    "constant profile": {
        "particle": "Ar",
        "temperature": "300 K",
        "number_density": 1e20,
        "profile": 0.3,
    },
    "molecule": {
        "name": "H2",
        "mass": "3.3474e-27 kg",
        "temperature": "500 K",
        "pressure": "0.3 Pa",
    },
}


def _case(*gases, domain=GRID, **kwargs):
    return Case(domain=domain, backgrounds=list(gases), **kwargs)


# -- pressure and density --------------------------------------------------------------


def test_pressure_and_density_follow_from_each_other():
    assert DENSITY_1PA_300K == pytest.approx(2.4143e20, rel=1e-4, abs=0)
    by_pressure = BackgroundGas("Ar", temperature="300 K", pressure="1 Pa")
    assert by_pressure.number_density == pytest.approx(
        DENSITY_1PA_300K, rel=1e-12, abs=0
    )
    assert by_pressure.derived == ("mass", "number_density")
    by_density = BackgroundGas(
        "Ar", temperature=300 * u.K, number_density=by_pressure.number_density
    )
    assert by_density.pressure == pytest.approx(1.0, rel=1e-12, abs=0)
    assert by_density.derived == ("mass", "pressure")
    hot = BackgroundGas("Ar", temperature="600 K", number_density=2e20)
    assert hot.pressure == pytest.approx(
        2e20 * BOLTZMANN_CONSTANT * 600, rel=1e-12, abs=0
    )


@pytest.mark.parametrize("name", GASES)
def test_a_gas_round_trips_as_dict_yaml_and_case_file(name, tmp_path):
    gas = BackgroundGas.from_dict(GASES[name])
    assert_roundtrip(gas)
    assert BackgroundGas.from_dict(yaml.safe_load(yaml.safe_dump(gas.to_dict()))) == gas
    assert BackgroundGas.from_dict(gas.to_dict()).derived == gas.derived
    case = _case(gas)
    assert_roundtrip(case)
    assert Case.from_file(case.to_file(tmp_path / "case.yaml")) == case
    validate(yaml.safe_load((tmp_path / "case.yaml").read_text()))
    assert validation_errors(GASES[name], BackgroundGas) == []


@pytest.mark.parametrize("name", GASES)
def test_the_file_form_has_what_was_given_and_not_what_follows(name):
    written = BackgroundGas.from_dict(GASES[name]).to_dict()
    assert set(written) == set(GASES[name]) | {"drift"}
    given = GASES["pressure"]
    assert BackgroundGas.from_dict(given).to_dict()["pressure"] == "1 Pa"


def test_both_given_agree_to_1e_6():
    def gas(factor):
        return BackgroundGas(
            "Ar",
            temperature="300 K",
            pressure=1.0,
            number_density=DENSITY_1PA_300K * factor,
        )

    kept = gas(1 + 5e-7)
    assert kept.pressure == 1.0
    assert kept.number_density == DENSITY_1PA_300K * (1 + 5e-7)
    for factor in (1 + 2e-6, 1 - 2e-6, 0.0):
        with pytest.raises(ValueError, match="'Ar'.*disagree") as error:
            gas(factor)
        assert "pressure 1.0 Pa" in str(error.value)
        assert f"number_density {DENSITY_1PA_300K * factor} m^-3" in str(error.value)


@pytest.mark.parametrize("key", ["pressure", "number_density"])
def test_no_gas_is_allowed_and_keeps_its_profile(key):
    gas = BackgroundGas("Ar", temperature="300 K", profile="1 + x", **{key: 0})
    assert (gas.pressure, gas.number_density) == (0.0, 0.0)
    assert gas.profile == SpaceFunction("1 + x", unit="")
    assert_roundtrip(gas)
    assert key in gas.to_dict()
    np.testing.assert_array_equal(gas.density_on(GRID), np.zeros(5))
    both = BackgroundGas("Ar", temperature="300 K", pressure=0, number_density=0)
    assert both.derived == ("mass",)


# -- what is refused -------------------------------------------------------------------

BASE = GASES["pressure"]
REFUSED = {
    "neither": (
        {"particle": "Ar", "temperature": "300 K"},
        "pressure=None and number_density=None",
    ),
    "disagree": ({**BASE, "number_density": 1e20}, "disagree"),
    "no temperature": ({"particle": "Ar", "pressure": 1.0}, "temperature"),
    "charged": ({**BASE, "particle": "Ar+"}, "'Ar\\+' is charged"),
    "electron": ({**BASE, "particle": "e-", "mass": 1.0}, "'e-' is charged"),
    "unknown particle": ({**BASE, "particle": "Xx"}, "Xx"),
    "particle number": ({**BASE, "particle": 5}, "particle is a string"),
    "name number": ({**BASE, "name": 5}, "name is a string"),
    "no particle or name": ({"mass": 1e-26, "temperature": 1e-21, "pressure": 1}, ""),
    "no mass": ({"name": "H2", "temperature": 1e-21, "pressure": 1}, "needs a mass"),
    "unknown key": ({**BASE, "density": 1e20}, "density"),
    "derived key": ({**BASE, "_derived": ["mass"]}, "_derived"),
    "pressure unit": ({**BASE, "pressure": "1 V"}, "pressure must be in units of Pa"),
    "density overflow": (
        {**BASE, "pressure": 1e300},
        "number_density that follows .* out of range",
    ),
    "pressure underflow": (
        {"particle": "Ar", "temperature": 1e-300, "number_density": 1e-30},
        "pressure that follows .* out of range",
    ),
    "time": ({**BASE, "profile": "1 + 0 * t"}, "not of t"),
    "negative profile": ({**BASE, "profile": -0.1}, "profile must be >= 0"),
    "nan profile": ({**BASE, "profile": math.nan}, "profile"),
    "profile with a unit": ({**BASE, "profile": "5 mm"}, "profile"),
    "bool profile": ({**BASE, "profile": True}, "profile"),
    "profile mapping": ({**BASE, "profile": {"value": 1.0}}, "profile"),
    "profile expression": ({**BASE, "profile": "undefined * x"}, "profile"),
    "profile function unit": (
        {
            **BASE,
            "profile": {
                "func": {
                    "source": "def f(x: float, y: float, z: float, t: float) -> float:"
                    "\n    return x",
                    "unit": "V",
                }
            },
        },
        "profile: the expression must be dimensionless",
    ),
    "scalar drift": ({**BASE, "drift": 5.0}, "drift"),
    "two drift components": ({**BASE, "drift": [1.0, 2.0]}, "drift"),
    "nan drift": ({**BASE, "drift": [1.0, math.nan, 0.0]}, "drift"),
    "inf drift": ({**BASE, "drift": [1.0, 0.0, "inf m/s"]}, "drift"),
    "nested drift": ({**BASE, "drift": [1.0, 0.0, [1.0]]}, "drift"),
}
for _key in ("temperature", "pressure", "number_density", "mass"):
    _start = {
        k: v for k, v in BASE.items() if _key != "number_density" or k != "pressure"
    }
    for _name, _value in {
        "negative": -1e-21,
        "nan": math.nan,
        "inf": math.inf,
        "huge integer": 10**400,
        "bool": True,
        "list": [1.0, 2.0],
    }.items():
        REFUSED[f"{_name} {_key}"] = ({**_start, _key: _value}, _key)
for _key in ("temperature", "mass"):
    REFUSED[f"zero {_key}"] = ({**BASE, _key: 0.0}, f"{_key} must be > 0")


@pytest.mark.parametrize("name", REFUSED)
def test_what_the_reader_refuses_the_schema_check_refuses_too(name):
    params, text = REFUSED[name]
    with pytest.raises(ValueError, match=f"background.*{text}"):
        BackgroundGas.from_dict(params)
    with pytest.raises(ValueError, match="background"):
        _case(params)
    assert validation_errors(params, BackgroundGas)
    data = {**_case().to_dict(), "backgrounds": [BASE, params]}
    with pytest.raises(SchemaError, match=r"backgrounds\.1"):
        validate(data)


def test_a_complex_number_is_refused():
    with pytest.raises(ValueError, match="background 'Ar': pressure"):
        BackgroundGas("Ar", temperature="300 K", pressure=1j)


@pytest.mark.parametrize(
    "value",
    [RF(1.0, 1e6), FaceProfile("x", [0, 1], [0, 1], ""), SpaceFunction("x", "", None)],
)
def test_a_profile_object_of_another_kind_is_refused(value):
    with pytest.raises(ValueError, match="background 'Ar': profile"):
        BackgroundGas("Ar", temperature="300 K", pressure=1.0, profile=value)


def test_a_gas_cannot_change_in_place():
    gas = BackgroundGas.from_dict(BASE)
    with pytest.raises(dataclasses.FrozenInstanceError):
        gas.pressure = 2.0


def test_the_mass_and_the_name_default_to_the_particle():
    gas = BackgroundGas.from_dict(BASE)
    assert (gas.name, gas.mass) == ("Ar", particle("Ar").mass)
    heavy = BackgroundGas.from_dict({**BASE, "mass": "40 u"})
    assert heavy.mass == pytest.approx(40 * 1.66053906892e-27, rel=1e-8, abs=0)
    assert "mass" in heavy.to_dict()
    assert BackgroundGas.from_dict(GASES["molecule"]).particle_data is None
    assert gas.drift == (0.0, 0.0, 0.0)


# -- the density on a grid -------------------------------------------------------------


def test_the_density_on_a_grid_is_the_profile_times_the_density():
    x = np.linspace(0.0, 0.02, 5)
    gas = BackgroundGas(
        "Ar", temperature="300 K", number_density=1e20, profile="1 - x / 0.02"
    )
    np.testing.assert_allclose(
        gas.density_on(GRID), 1e20 * (1 - x / 0.02), rtol=1e-12, atol=0
    )
    for profile, factor in ((None, 1.0), (0.3, 0.3), ("2 * 0.5", 1.0)):
        flat = dataclasses.replace(gas, pressure=None, profile=profile)
        np.testing.assert_allclose(flat.density_on(GRID), np.full(5, factor * 1e20))


def test_the_density_in_two_dimensions_and_on_a_periodic_axis():
    grid = UniformGrid(ndim=2, upper_bound=[1.0, 2.0], num_gridpoints=[4, 3])
    gas = BackgroundGas("Ar", temperature="300 K", number_density=2.0, profile="x + y")
    x, y = np.meshgrid(np.arange(4) / 4, [0.0, 1.0, 2.0], indexing="ij")
    periodic = FieldBCs(x=Periodic(), y=(Dirichlet(0.0), Dirichlet(0.0)))
    np.testing.assert_allclose(gas.density_on(grid, periodic), 2 * (x + y))
    assert gas.density_on(grid)[-1, -1] == 6.0
    along_x = dataclasses.replace(gas, pressure=None, profile="x")
    assert along_x.density_on(grid).shape == (4, 3)


@pytest.mark.parametrize(
    ("profile", "text"),
    [
        ("0.012 - x", r"finite and >= 0, got -0.00.* at \{'x': 0\.015\} m"),
        ("1 / x", "finite and >= 0, got inf at {'x': 0.0} m"),
        ("sqrt(0.01 - x)", "background 'Ar'"),
        ("[1, 2][int(x > 0.01) * 2]", "cannot be evaluated"),
        ("math.factorial(x)", "cannot be evaluated"),
        ("1j * x", "cannot be evaluated"),
        ("1e300 * x", "finite and >= 0"),
        ("y", r"profile uses \['y'\]"),
    ],
)
def test_a_profile_that_is_no_density_on_a_node_is_refused(profile, text):
    gas = BackgroundGas("Ar", temperature="300 K", number_density=1e20, profile=profile)
    with pytest.raises(ValueError, match=text):
        gas.density_on(GRID)


# -- the case and the code -------------------------------------------------------------


def test_backgrounds_are_a_list_and_absent_ones_are_not_written():
    assert _case().backgrounds == ()
    assert "backgrounds" not in _case().to_dict()
    gas = BackgroundGas.from_dict(BASE)
    assert _case(gas, GASES["density"]).backgrounds[0] is gas
    for value in (gas, BASE, None, "Ar"):
        with pytest.raises(TypeError, match="backgrounds is a list"):
            Case(domain=GRID, backgrounds=value)
    for item in (None, "Ar"):
        with pytest.raises(TypeError, match="background"):
            _case(item)
        data = {**_case().to_dict(), "backgrounds": [item]}
        assert validation_errors(data)


def test_names_differ_among_gases_but_may_be_those_of_species():
    with pytest.raises(ValueError, match=r"background names .* repeated: \['Ar'\]"):
        _case(BASE, BASE)
    _case(BASE, {**BASE, "name": "hot argon"})
    case = _case(BASE, species=[Species("Ar", number_density=1e18, temperature=1e-21)])
    assert case.species[0].name == case.backgrounds[0].name == "Ar"


def test_a_profile_of_an_axis_the_domain_lacks_is_a_problem():
    gas = {**BASE, "profile": "1 + x * z"}
    for ndim in (1, 2):
        with pytest.raises(ValueError, match=r"'Ar': profile uses \['z'\]"):
            _case(gas, domain=Domain(ndim=ndim))
    _case(gas, domain=Domain(ndim=3))


def test_replace_and_scan_change_the_given_one_of_the_pair():
    case = _case(BASE, GASES["density"], GASES["both"] | {"name": "both"})
    twice = case.replace("backgrounds.Ar.pressure", "2 Pa").backgrounds[0]
    assert twice.number_density == pytest.approx(2 * DENSITY_1PA_300K, rel=1e-12, abs=0)
    hot = case.replace("backgrounds.0.temperature", "600 K").backgrounds[0]
    assert hot.pressure == 1.0
    assert hot.number_density == pytest.approx(DENSITY_1PA_300K / 2, rel=1e-12, abs=0)
    dense = case.replace("backgrounds.He.number_density", 1e21).backgrounds[1]
    assert dense.pressure == pytest.approx(1e21 * dense.temperature, rel=1e-12, abs=0)
    scan = Scan(case, {"backgrounds.Ar.pressure": ["1 Pa", "3 Pa"]})
    assert [c.backgrounds[0].number_density for c in scan] == pytest.approx(
        [DENSITY_1PA_300K, 3 * DENSITY_1PA_300K], rel=1e-12, abs=0
    )
    drifting = case.replace("backgrounds.Ar.drift.2", "5 m/s").backgrounds[0]
    assert drifting.drift == (0.0, 0.0, 5.0)
    for path, given in (
        ("backgrounds.Ar.number_density", "pressure"),
        ("backgrounds.0.number_density", "pressure"),
        ("backgrounds.He.pressure", "number_density"),
    ):
        text = f"given by its {given}.*pressure = number_density"
        with pytest.raises(ValueError, match=text):
            case.replace(path, 1.0)
        with pytest.raises(ValueError, match=text):
            Scan(case, {path: [1.0]})
    with pytest.raises(ValueError, match="pressure.*number_density.*disagree"):
        case.replace("backgrounds.both.number_density", 1e19)
    with pytest.raises(KeyError, match="no key 'mass'"):
        case.replace("backgrounds.Ar.mass", 1.0)


def test_capabilities_switch_the_gases_and_their_profiles():
    plain, shaped = _case(BASE), _case(GASES["profile"], GASES["constant profile"])
    for case in (plain, shaped):
        case.check(Capabilities("all"))
        with pytest.raises(UnsupportedError, match="a background gas"):
            case.check(Capabilities("none", backgrounds=False))
        _case().check(Capabilities("none", backgrounds=False))
    uniform = Capabilities("uniform", background_profiles=False)
    assert uniform.problems(plain) == []
    assert uniform.problems(shaped) == [
        "background 'argon': a density profile",
        "background 'Ar': a density profile",
    ]
    assert Capabilities("none", backgrounds=False, background_profiles=False).problems(
        shaped
    ) == [
        "background 'argon': a background gas",
        "background 'Ar': a background gas",
    ]


# -- normalized units ------------------------------------------------------------------


def test_a_normalized_gas_scales_and_its_profile_does_not():
    normalization = Normalization(number_density="1e16 m^-3", temperature="2 eV")
    n0, t0 = 1e16, 2 * 1.602176634e-19
    v0 = math.sqrt(t0 / ELECTRON_MASS)
    assert normalization.pressure == pytest.approx(n0 * t0, rel=1e-12, abs=0)
    gases = [
        {
            "particle": "Ar",
            "temperature": 0.01,
            "pressure": 50.0,
            "profile": "x / 0.02",
            "drift": [0.5, "10 m/s", 0.0],
        },
        {"particle": "He", "temperature": "300 K", "number_density": 1e5},
        {
            "name": "H2",
            "mass": 3674.0,
            "temperature": "300 K",
            "pressure": "1 Pa",
            "number_density": DENSITY_1PA_300K / n0,
            "profile": 0.5,
        },
    ]
    data = {
        "schema_version": 1,
        "normalization": normalization.to_dict(),
        "domain": {"ndim": 1, "upper_bound": 20.0},
        "backgrounds": gases,
    }
    validate(data)
    case = Case.from_dict(json.loads(json.dumps(data)))
    argon, helium, hydrogen = case.backgrounds
    assert argon.temperature == pytest.approx(0.01 * t0, rel=1e-12, abs=0)
    assert argon.pressure == pytest.approx(50 * n0 * t0, rel=1e-12, abs=0)
    assert argon.number_density == pytest.approx(5000 * n0, rel=1e-12, abs=0)
    assert argon.drift == pytest.approx((0.5 * v0, 10.0, 0.0), rel=1e-9, abs=0)
    assert argon.profile == SpaceFunction("x / 0.02", unit="")
    assert helium.number_density == pytest.approx(1e21, rel=1e-12, abs=0)
    assert helium.temperature == pytest.approx(
        300 * BOLTZMANN_CONSTANT, rel=1e-12, abs=0
    )
    assert hydrogen.mass == pytest.approx(3674 * ELECTRON_MASS, rel=1e-12, abs=0)
    assert hydrogen.profile == 0.5

    written = case.to_dict()
    validate(written)
    first, second, third = written["backgrounds"]
    assert first["pressure"] == pytest.approx(50.0, rel=1e-12, abs=0)
    assert first["temperature"] == pytest.approx(0.01, rel=1e-12, abs=0)
    assert first["drift"] == pytest.approx([0.5, 10 / v0, 0.0], rel=1e-9, abs=0)
    assert first["profile"] == argon.profile.to_dict()
    assert "number_density" not in first
    assert second["number_density"] == pytest.approx(1e5, rel=1e-12, abs=0)
    assert "pressure" not in second
    assert third["mass"] == pytest.approx(3674.0, rel=1e-12, abs=0)
    assert third["profile"] == 0.5
    for gas, again in zip(
        case.backgrounds, Case.from_dict(written).backgrounds, strict=True
    ):
        assert again.derived == gas.derived
        for key in ("temperature", "pressure", "number_density", "mass", "drift"):
            assert getattr(again, key) == pytest.approx(
                getattr(gas, key), rel=1e-12, abs=0
            )


def test_a_bad_normalization_is_reported_once_with_backgrounds():
    data = {
        **_case(BASE).to_dict(),
        "normalization": {"number_density": 1e16, "temperature": -1.0},
    }
    problems = validation_errors(data)
    assert problems
    assert all("backgrounds" not in problem for problem in problems)


def test_periodic_boundaries_and_gases_go_together():
    bcs = {
        "field_bcs": FieldBCs(x=Periodic()),
        "particle_bcs": ParticleBCs(x=Periodic()),
    }
    case = _case(BASE, **bcs)
    assert case.backgrounds[0].density_on(case.domain, case.field_bcs).shape == (5,)
