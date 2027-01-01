"""Normalized units: the reference scales and the conversion of a case to and from SI."""

import dataclasses

import pytest
import yaml

from plasma_params import (
    RF,
    SCHEMA_VERSION,
    Beam,
    Case,
    Dirichlet,
    Domain,
    FaceProfile,
    FieldBCs,
    InitialLoading,
    LossCone,
    MultiFrequency,
    Neumann,
    Normalization,
    ParticleBCs,
    Pulse,
    Ramp,
    Species,
    Tabulated,
    Timing,
    UniformGrid,
    validate,
)
from plasma_params.cases import case_file
from plasma_params.constants import (
    ELECTRON_MASS,
    ELECTRON_VOLT,
    ELEMENTARY_CHARGE,
)
from plasma_params.scales import debye_length, plasma_frequency
from plasma_params.schema import SchemaError, validation_errors
from plasma_params.units import to_unit


def _cols(values):
    return pytest.approx(list(values), rel=1e-12, abs=0.0)


def _assert_same_si(actual: Case, expected: Case) -> None:
    assert actual.domain.lower_bound == _cols(expected.domain.lower_bound)
    assert actual.domain.upper_bound == _cols(expected.domain.upper_bound)
    assert actual.domain.coordinates == expected.domain.coordinates
    assert isinstance(actual.domain, type(expected.domain))
    if isinstance(expected.domain, UniformGrid):
        assert actual.domain.num_gridpoints == expected.domain.num_gridpoints
    assert actual.timing.dt == pytest.approx(expected.timing.dt, rel=1e-12, abs=0.0)
    assert actual.timing.t_start == pytest.approx(
        expected.timing.t_start, rel=1e-12, abs=0.0
    )
    assert actual.timing.t_end == pytest.approx(
        expected.timing.t_end, rel=1e-12, abs=0.0
    )
    assert actual.timing.num_steps == expected.timing.num_steps
    assert actual.nvel == expected.nvel
    assert len(actual.species) == len(expected.species)
    for got, want in zip(actual.species, expected.species, strict=True):
        assert got.name == want.name
        assert got.number_density == pytest.approx(
            want.number_density, rel=1e-12, abs=0.0
        )
        assert got.temperature == pytest.approx(want.temperature, rel=1e-12, abs=0.0)
        assert got.weight == want.weight
        assert got.particles_per_cell == want.particles_per_cell
        assert (got.loading is None) == (want.loading is None)
        if want.loading is None:
            continue
        assert got.loading.drift == _cols(want.loading.drift)
        if want.loading.temperatures is None:
            assert got.loading.temperatures is None
        else:
            assert got.loading.temperatures == _cols(want.loading.temperatures)
        assert got.loading.quiet == want.loading.quiet
        assert got.loading.jitter == pytest.approx(
            want.loading.jitter, rel=1e-12, abs=0.0
        )
        assert got.loading.velocity_bases == want.loading.velocity_bases
        assert (got.loading.region is None) == (want.loading.region is None)
        if want.loading.region is not None:
            for side in ("lower_bound", "upper_bound"):
                assert getattr(got.loading.region, side) == _cols(
                    getattr(want.loading.region, side)
                )
        assert isinstance(got.loading.distribution, type(want.loading.distribution))
    if expected.random is not None:
        assert actual.random.seed == expected.random.seed
    if expected.output is not None:
        assert actual.output.every == expected.output.every
        assert actual.output.products == expected.output.products


def test_the_reference_pairs_derive_each_other():
    density = 1.97e13
    temperature = 1.42 * ELECTRON_VOLT
    norm = Normalization(number_density=density, temperature=temperature)
    assert norm.length == pytest.approx(
        debye_length(density, temperature, ELEMENTARY_CHARGE), rel=1e-12, abs=0.0
    )
    assert norm.time == pytest.approx(
        1.0 / plasma_frequency(density, ELEMENTARY_CHARGE, ELECTRON_MASS),
        rel=1e-12,
        abs=0.0,
    )
    assert norm.debye_length == norm.length
    assert norm.plasma_period == norm.time
    assert norm.plasma_frequency == pytest.approx(1.0 / norm.time, rel=1e-12, abs=0.0)
    assert norm.frequency == norm.plasma_frequency
    assert norm.velocity == pytest.approx(norm.length / norm.time, rel=1e-12, abs=0.0)
    assert norm.potential == pytest.approx(
        norm.temperature / ELEMENTARY_CHARGE, rel=1e-12, abs=0.0
    )
    assert norm.electric_field == pytest.approx(
        norm.potential / norm.length, rel=1e-12, abs=0.0
    )
    reverse = Normalization(length=norm.length, time=norm.time)
    assert reverse.number_density == pytest.approx(density, rel=1e-12, abs=0.0)
    assert reverse.temperature == pytest.approx(temperature, rel=1e-12, abs=0.0)
    with_units = Normalization(number_density="1.97e13 m^-3", temperature="1.42 eV")
    assert with_units.length == pytest.approx(norm.length, rel=1e-12, abs=0.0)
    assert with_units.time == pytest.approx(norm.time, rel=1e-12, abs=0.0)
    both = Normalization(
        number_density=norm.number_density,
        temperature=norm.temperature,
        length=norm.length,
        time=norm.time,
    )
    assert both == norm
    assert Normalization.from_dict(norm.to_dict()) == norm


@pytest.mark.parametrize(
    "kwargs",
    [
        {"number_density": 1e19},
        {"temperature": "1 eV"},
        {"length": 1e-3},
        {"time": 1e-9},
        {"number_density": 1e19, "length": 1e-3},
        {"temperature": "1 eV", "time": 1e-9},
        {"number_density": 0.0, "temperature": "1 eV"},
        {"number_density": -1e19, "temperature": "1 eV"},
        {"number_density": 1e19, "temperature": 0.0},
        {"number_density": 1e19, "temperature": "-1 eV"},
        {"number_density": True, "temperature": 1.0},
        {"number_density": 1.0, "temperature": True},
        {"length": True, "time": 1.0},
        {"length": 1.0, "time": False},
        {"number_density": 1e308, "temperature": 1e-308},
        {"length": 1.0, "time": 1e200},
        {"length": 1e200, "time": 1.0},
        {"length": 0.0, "time": 1e-9},
        {"length": -1e-3, "time": 1e-9},
        {"length": 1e-3, "time": 0.0},
        {"length": 1e-3, "time": -1e-9},
    ],
)
def test_malformed_reference_pairs_raise(kwargs):
    with pytest.raises(ValueError):
        Normalization(**kwargs)


def test_booleans_are_refused_by_unit_fields():
    with pytest.raises(ValueError, match="number or a quantity"):
        to_unit(True, "m")
    with pytest.raises(ValueError, match="number or a quantity"):
        Case.from_dict(
            {
                "schema_version": SCHEMA_VERSION,
                "domain": {"ndim": 1, "upper_bound": True},
            }
        )


def test_the_reference_pairs_accept_quantities_and_units():
    astropy_units = pytest.importorskip("astropy.units")
    from plasma_params.constants import BOLTZMANN_CONSTANT

    from_quantities = Normalization(
        length=1.0 * astropy_units.mm, time=2.0 * astropy_units.ns
    )
    assert from_quantities.length == pytest.approx(1e-3, rel=1e-12, abs=0.0)
    assert from_quantities.time == pytest.approx(2e-9, rel=1e-12, abs=0.0)
    from_strings = Normalization(length="1 mm", time="2 ns")
    assert from_strings.length == pytest.approx(1e-3, rel=1e-12, abs=0.0)
    assert from_strings.time == pytest.approx(2e-9, rel=1e-12, abs=0.0)
    kelvin = Normalization(
        number_density=1e19 * astropy_units.m**-3, temperature=300 * astropy_units.K
    )
    assert kelvin.temperature == pytest.approx(
        300 * BOLTZMANN_CONSTANT, rel=1e-12, abs=0.0
    )
    assert kelvin.length > 0.0 and kelvin.time > 0.0
    joules = Normalization(number_density="1e19 m^-3", temperature="1 J")
    assert joules.temperature == 1.0
    assert joules.length == pytest.approx(
        debye_length(1e19, 1.0, ELEMENTARY_CHARGE), rel=1e-12, abs=0.0
    )


def test_contradicting_pairs_and_unknown_keys_raise():
    norm = Normalization(number_density=1e19, temperature="5 eV")
    with pytest.raises(ValueError, match="contradicts"):
        Normalization(
            number_density=1e19,
            temperature="5 eV",
            length=2.0 * norm.length,
            time=norm.time,
        )
    with pytest.raises(ValueError, match="contradicts"):
        Normalization(
            number_density=1e19,
            temperature="5 eV",
            length=norm.length,
            time=2.0 * norm.time,
        )
    with pytest.raises(ValueError, match="unknown"):
        Normalization.from_dict(
            {"number_density": "1e19 m^-3", "temperature": "5 eV", "reference": 1}
        )


def test_the_schema_accepts_a_valid_normalization_and_rejects_malformed_ones():
    norm = Normalization(number_density=1e19, temperature="5 eV")
    validate(norm.to_dict(), Normalization)
    assert (
        Normalization.from_dict(
            {"number_density": "1e19 m^-3", "temperature": "5 eV"}
        ).number_density
        == norm.number_density
    )
    bad = [
        {"number_density": "1e19 m^-3"},
        {"length": "1 mm"},
        {"number_density": 1, "temperature": 1, "length": 1},
        {"length": 1, "time": 1, "number_density": 1},
        {"number_density": -1, "temperature": 1},
        {"number_density": "1e19 m^-3", "temperature": "-1 eV"},
        {"length": "-1 mm", "time": "1 ns"},
        {"length": "1 mm", "time": "0 s"},
        {"length": ".0 m", "time": "1 s"},
        {"length": ".000 m", "time": "1 s"},
        {"length": "1e-999 m", "time": "1 s"},
        {"number_density": "0 m^-3", "temperature": "1 eV"},
        {"number_density": 1, "temperature": 1, "bogus": 2},
        {"number_density": True, "temperature": 1},
        {"length": [1.0], "time": 1.0},
    ]
    for data in bad:
        assert validation_errors(data, Normalization), data
        with pytest.raises(SchemaError):
            validate(data, Normalization)


def test_the_two_stream_case_in_normalized_units_equals_its_si_form(tmp_path):
    si = Case.from_dict(yaml.safe_load(case_file("two_stream").read_text()))
    assert "normalization" not in si.to_dict()
    norm = Normalization(number_density="1.97e13 m^-3", temperature="1.42 eV")
    normalized_case = dataclasses.replace(si, normalization=norm)
    data = normalized_case.to_dict()
    assert data["normalization"] == norm.to_dict()
    assert validation_errors(data, Case) == []
    validate(data, Case)
    # the file is written in normalized units: 1 m is many Debye lengths
    assert data["domain"]["upper_bound"] == pytest.approx(
        [1.0 / norm.length, 1.0 / norm.length], rel=1e-12, abs=0.0
    )
    assert data["timing"]["dt"] == pytest.approx(0.4e-9 / norm.time, rel=1e-12, abs=0.0)
    # species density, temperature and drift are written in normalized units
    beam = data["species"][0]
    assert beam["number_density"] == pytest.approx(
        9.85e12 / norm.number_density, rel=1e-12, abs=0.0
    )
    assert beam["temperature"] == pytest.approx(
        1.42 * ELECTRON_VOLT / norm.temperature, rel=1e-12, abs=0.0
    )
    assert beam["loading"]["drift"] == pytest.approx(
        [1e7 / norm.velocity, 0.0], rel=1e-12, abs=0.0
    )
    # dimensionless fields are unchanged
    assert data["domain"]["num_gridpoints"] == [64, 64]
    assert data["timing"]["num_steps"] == 500
    assert data["species"][0]["particles_per_cell"] == 16
    assert data["random"]["seed"] == 42
    assert data["nvel"] == 2
    back = Case.from_dict(data)
    _assert_same_si(back, si)
    assert back.normalization == norm
    # through YAML text and a YAML file
    from_text = Case.from_dict(yaml.safe_load(yaml.safe_dump(data)))
    _assert_same_si(from_text, si)
    path = tmp_path / "two_stream_normalized.yaml"
    back.to_file(path)
    from_file = Case.from_file(path)
    _assert_same_si(from_file, si)
    assert from_file.normalization == norm
    # and the normalized form round-trips through Case.to_dict
    again = Case.from_dict(from_file.to_dict())
    _assert_same_si(again, si)


def test_fields_frequencies_and_waveforms_convert_consistently():
    norm = Normalization(number_density=1e19, temperature="5 eV")
    case = Case(
        domain=Domain(ndim=1, upper_bound="1 cm"),
        timing=Timing(dt="1 ns", num_steps=10),
        field_bcs=FieldBCs(
            x=(
                Dirichlet(
                    MultiFrequency(
                        [
                            RF(amplitude=100.0, frequency=1e7, phase=0.2),
                            RF(amplitude=50.0, frequency=2e7),
                        ]
                    )
                ),
                Neumann(Pulse(amplitude=2000.0, t_start=2e-9, t_end=6e-9)),
            )
        ),
        particle_bcs=ParticleBCs.absorbing(1),
    )
    normalized_case = dataclasses.replace(case, normalization=norm)
    data = normalized_case.to_dict()
    assert validation_errors(data, Case) == []
    waveform = data["field_bcs"]["x"]["min"]["waveform"]
    assert waveform["kind"] == "multi_frequency"
    component = waveform["components"][0]
    assert component["amplitude"] == pytest.approx(
        100.0 / norm.potential, rel=1e-12, abs=0.0
    )
    assert component["frequency"] == pytest.approx(
        1e7 / norm.frequency, rel=1e-12, abs=0.0
    )
    assert component["phase"] == 0.2
    pulse = data["field_bcs"]["x"]["max"]["waveform"]
    assert pulse["amplitude"] == pytest.approx(
        2000.0 / norm.electric_field, rel=1e-12, abs=0.0
    )
    assert pulse["t_start"] == pytest.approx(2e-9 / norm.time, rel=1e-12, abs=0.0)
    back = Case.from_dict(data)
    front = back.field_bcs.get_bc("x", "min").value
    assert isinstance(front, MultiFrequency)
    assert front.components[0].amplitude == pytest.approx(100.0, rel=1e-12, abs=0.0)
    assert front.components[0].frequency == pytest.approx(1e7, rel=1e-12, abs=0.0)
    assert front.components[0].phase == 0.2
    assert front.components[1].amplitude == pytest.approx(50.0, rel=1e-12, abs=0.0)
    assert front.components[1].frequency == pytest.approx(2e7, rel=1e-12, abs=0.0)
    back_pulse = back.field_bcs.get_bc("x", "max").value
    assert isinstance(back_pulse, Pulse)
    assert back_pulse.amplitude == pytest.approx(2000.0, rel=1e-12, abs=0.0)
    assert back_pulse.t_start == pytest.approx(2e-9, rel=1e-12, abs=0.0)
    assert back_pulse.t_end == pytest.approx(6e-9, rel=1e-12, abs=0.0)


def test_scalar_face_values_and_ramp_and_dc_convert():
    norm = Normalization(length=2e-4, time=1e-9)
    case = Case(
        domain=Domain(ndim=1, upper_bound="1 cm"),
        timing=Timing(dt="1 ns", num_steps=10),
        field_bcs=FieldBCs(
            x=(
                Dirichlet("5 kV"),
                Dirichlet(Ramp(start=1.0, end=3.0, t_start=0.0, t_end=2e-8)),
            )
        ),
        particle_bcs=ParticleBCs.absorbing(1),
    )
    data = dataclasses.replace(case, normalization=norm).to_dict()
    assert data["field_bcs"]["x"]["min"] == pytest.approx(
        5000.0 / norm.potential, rel=1e-12, abs=0.0
    )
    ramp = data["field_bcs"]["x"]["max"]["waveform"]
    assert ramp["start"] == pytest.approx(1.0 / norm.potential, rel=1e-12, abs=0.0)
    assert ramp["end"] == pytest.approx(3.0 / norm.potential, rel=1e-12, abs=0.0)
    assert ramp["t_end"] == pytest.approx(20.0, rel=1e-12, abs=0.0)
    back = Case.from_dict(data)
    assert back.field_bcs.get_bc("x", "min").value == pytest.approx(
        5000.0, rel=1e-12, abs=0.0
    )
    back_ramp = back.field_bcs.get_bc("x", "max").value
    assert isinstance(back_ramp, Ramp)
    assert back_ramp.end == pytest.approx(3.0, rel=1e-12, abs=0.0)
    assert back_ramp.t_end == pytest.approx(2e-8, rel=1e-12, abs=0.0)


def test_plain_numbers_scale_and_explicit_units_stay_si():
    norm = Normalization(number_density=1e19, temperature="5 eV")
    scaled = Case.from_dict(
        {
            "schema_version": SCHEMA_VERSION,
            "domain": {"ndim": 1, "upper_bound": 2.0},
            "timing": {"dt": 0.5, "num_steps": 10},
            "normalization": norm.to_dict(),
        }
    )
    assert scaled.domain.upper_bound == (2.0 * norm.length,)
    assert scaled.timing.dt == 0.5 * norm.time
    explicit = Case.from_dict(
        {
            "schema_version": SCHEMA_VERSION,
            "domain": {"ndim": 1, "upper_bound": "1 m"},
            "timing": {"dt": "1 ns", "num_steps": 10},
            "normalization": norm.to_dict(),
        }
    )
    assert explicit.domain.upper_bound == (1.0,)
    assert explicit.timing.dt == 1e-9
    with pytest.raises(ValueError):
        Case.from_dict(
            {
                "schema_version": SCHEMA_VERSION,
                "domain": {"ndim": 1, "upper_bound": 2.0},
                "normalization": {"number_density": "1e19 m^-3"},
            }
        )
    with pytest.raises(ValueError, match="unknown"):
        Case.from_dict(
            {
                "schema_version": SCHEMA_VERSION,
                "domain": {"ndim": 1, "upper_bound": 2.0},
                "normalization": {
                    **norm.to_dict(),
                    "bogus_key": 1,
                },
            }
        )


def test_the_other_distributions_round_trip_in_normalized_units():
    norm = Normalization(number_density=1e19, temperature="5 eV")
    distributions = [
        Beam(spread=2e5, drift=[1e6]),
        LossCone(temperature="2 eV", loss_angle=0.4, drift=[1e6]),
        Tabulated(knots=["0 m/s", "1e6 m/s"], values=[1e-6, 0.0]),
    ]
    for distribution in distributions:
        species = Species(
            "e-",
            number_density="1e16 m^-3",
            temperature="2 eV",
            loading=InitialLoading(distribution=distribution),
        )
        case = Case(
            domain=Domain(ndim=1, upper_bound="1 cm"),
            timing=Timing(dt="1 ns", num_steps=10),
            species=[species],
            particle_bcs=ParticleBCs.absorbing(1),
        )
        data = dataclasses.replace(case, normalization=norm).to_dict()
        assert validation_errors(data, Case) == []
        back = Case.from_dict(data)
        got = back.species[0]
        want = case.species[0]
        assert got.number_density == pytest.approx(
            want.number_density, rel=1e-12, abs=0.0
        )
        assert got.temperature == pytest.approx(want.temperature, rel=1e-12, abs=0.0)
        got_dist = got.loading.distribution
        want_dist = want.loading.distribution
        assert type(got_dist) is type(want_dist)
        if isinstance(want_dist, Beam):
            assert got_dist.spread == pytest.approx(
                want_dist.spread, rel=1e-12, abs=0.0
            )
        if isinstance(want_dist, LossCone):
            assert got_dist.temperature == pytest.approx(
                want_dist.temperature, rel=1e-12, abs=0.0
            )
            assert got_dist.loss_angle == pytest.approx(
                want_dist.loss_angle, rel=1e-12, abs=0.0
            )
        if isinstance(want_dist, Tabulated):
            assert got_dist.knots == _cols(want_dist.knots)
            assert got_dist.values == _cols(want_dist.values)
        assert got_dist.drift == _cols(want_dist.drift)


def test_a_normalized_source_expression_stays_si():
    from plasma_params import SpaceFunction

    norm = Normalization(number_density=1e19, temperature="5 eV")
    case = Case(
        domain=Domain(ndim=1, upper_bound="1 cm"),
        field_bcs=FieldBCs(x=Dirichlet("450 * sin(2 * pi * 1e6 * t)")),
    )
    assert isinstance(case.field_bcs.get_bc("x", "min").value, SpaceFunction)
    data = dataclasses.replace(case, normalization=norm).to_dict()
    back = Case.from_dict(data)
    assert isinstance(back.field_bcs.get_bc("x", "min").value, SpaceFunction)
    assert (
        back.field_bcs.get_bc("x", "min").value
        == case.field_bcs.get_bc("x", "min").value
    )


def test_plain_normalized_species_numbers_are_read_in_normalized_units():
    norm = Normalization(number_density=1e19, temperature="5 eV")
    data = {
        "schema_version": SCHEMA_VERSION,
        "domain": {"ndim": 1, "upper_bound": 2.0},
        "timing": {"dt": 0.5, "num_steps": 10},
        "normalization": norm.to_dict(),
        "nvel": 2,
        "species": [
            {
                "particle": "e-",
                "number_density": 0.25,
                "temperature": 2.0,
                "weight": 1234.0,
                "loading": {
                    "drift": [3.0, -1.0],
                    "temperatures": [1.5, 0.5],
                },
            }
        ],
        "particle_bcs": {"x": {"min": "kill", "max": "kill"}},
    }
    case = Case.from_dict(data)
    species = case.species[0]
    assert species.number_density == pytest.approx(
        0.25 * norm.number_density, rel=1e-12, abs=0.0
    )
    assert species.temperature == pytest.approx(
        2.0 * norm.temperature, rel=1e-12, abs=0.0
    )
    assert species.weight == 1234.0
    assert species.loading.drift == _cols([3.0 * norm.velocity, -norm.velocity])
    assert species.loading.temperatures == _cols(
        [1.5 * norm.temperature, 0.5 * norm.temperature]
    )
    written = case.to_dict()["species"][0]
    assert written["number_density"] == pytest.approx(0.25, rel=1e-12, abs=0.0)
    assert written["temperature"] == pytest.approx(2.0, rel=1e-12, abs=0.0)
    assert written["weight"] == 1234.0
    assert written["loading"]["drift"] == pytest.approx([3.0, -1.0], rel=1e-12, abs=0.0)
    assert written["loading"]["temperatures"] == pytest.approx(
        [1.5, 0.5], rel=1e-12, abs=0.0
    )


def test_face_profiles_convert_in_normalized_units():
    norm = Normalization(number_density=1e19, temperature="5 eV")
    dirichlet = FaceProfile(
        coordinate="x", points=[0.0, 0.005], values=[0.0, 100.0], unit="V"
    )
    neumann = FaceProfile(
        coordinate="x", points=[0.0, 0.005], values=[0.0, 200.0], unit="V/m"
    )
    case = Case(
        domain=Domain(ndim=1, upper_bound="1 cm"),
        timing=Timing(dt="1 ns", num_steps=10),
        field_bcs=FieldBCs(x=(Dirichlet(dirichlet), Neumann(neumann))),
        particle_bcs=ParticleBCs.absorbing(1),
    )
    data = dataclasses.replace(case, normalization=norm).to_dict()
    assert validation_errors(data, Case) == []
    dprofile = data["field_bcs"]["x"]["min"]["profile"]
    assert dprofile["points"] == pytest.approx(
        [0.0, 0.005 / norm.length], rel=1e-12, abs=0.0
    )
    assert dprofile["values"] == pytest.approx(
        [0.0, 100.0 / norm.potential], rel=1e-12, abs=0.0
    )
    nprofile = data["field_bcs"]["x"]["max"]["profile"]
    assert nprofile["points"] == pytest.approx(
        [0.0, 0.005 / norm.length], rel=1e-12, abs=0.0
    )
    assert nprofile["values"] == pytest.approx(
        [0.0, 200.0 / norm.electric_field], rel=1e-12, abs=0.0
    )
    back = Case.from_dict(data)
    got_d = back.field_bcs.get_bc("x", "min").value
    got_n = back.field_bcs.get_bc("x", "max").value
    assert isinstance(got_d, FaceProfile) and isinstance(got_n, FaceProfile)
    assert got_d.points == _cols([0.0, 0.005])
    assert got_d.values == _cols([0.0, 100.0])
    assert got_n.values == _cols([0.0, 200.0])
    assert got_d.evaluate(x=0.0025) == pytest.approx(
        dirichlet.evaluate(x=0.0025), rel=1e-12, abs=0.0
    )
    raw = {
        "schema_version": SCHEMA_VERSION,
        "domain": {"ndim": 1, "upper_bound": 10.0},
        "timing": {"dt": 0.1, "num_steps": 10},
        "normalization": norm.to_dict(),
        "field_bcs": {
            "x": {
                "type": "dirichlet",
                "min": {
                    "profile": {
                        "coordinate": "x",
                        "points": [0.0, 1.0],
                        "values": [0.0, 2.0],
                        "unit": "V",
                    }
                },
                "max": 0.0,
            }
        },
        "particle_bcs": {"x": {"min": "kill", "max": "kill"}},
    }
    handwritten = Case.from_dict(raw).field_bcs.get_bc("x", "min").value
    assert isinstance(handwritten, FaceProfile)
    assert handwritten.points == _cols([0.0, norm.length])
    assert handwritten.values == _cols([0.0, 2.0 * norm.potential])


def test_species_mass_and_charge_use_electron_units_for_plain_numbers():
    norm = Normalization(number_density=1e19, temperature="5 eV")

    def raw_species(mass, charge):
        return {
            "schema_version": SCHEMA_VERSION,
            "domain": {"ndim": 1, "upper_bound": 10.0},
            "timing": {"dt": 0.1, "num_steps": 10},
            "normalization": norm.to_dict(),
            "species": [
                {
                    "name": "x",
                    "mass": mass,
                    "charge": charge,
                    "number_density": 0.5,
                    "temperature": 1.0,
                }
            ],
            "particle_bcs": {"x": {"min": "kill", "max": "kill"}},
        }

    scaled = Case.from_dict(raw_species(2.0, -1.0))
    species = scaled.species[0]
    assert species.mass == pytest.approx(2.0 * ELECTRON_MASS, rel=1e-12, abs=0.0)
    assert species.charge == pytest.approx(-ELEMENTARY_CHARGE, rel=1e-12, abs=0.0)
    written = scaled.to_dict()["species"][0]
    assert written["mass"] == pytest.approx(2.0, rel=1e-12, abs=0.0)
    assert written["charge"] == pytest.approx(-1.0, rel=1e-12, abs=0.0)
    explicit = Case.from_dict(raw_species("2 kg", "1 C"))
    assert explicit.species[0].mass == pytest.approx(2.0, rel=1e-12, abs=0.0)
    assert explicit.species[0].charge == pytest.approx(1.0, rel=1e-12, abs=0.0)
    back = Case.from_dict(explicit.to_dict())
    assert back.species[0].mass == pytest.approx(2.0, rel=1e-12, abs=0.0)
    assert back.species[0].charge == pytest.approx(1.0, rel=1e-12, abs=0.0)


def test_a_non_mapping_normalization_is_a_value_error():
    for value in (5, [1, 2], "x"):
        data = {
            "schema_version": SCHEMA_VERSION,
            "domain": {"ndim": 1, "upper_bound": 1.0},
            "normalization": value,
        }
        assert validation_errors(data, Case), value
        with pytest.raises(ValueError, match="normalization"):
            Case.from_dict(data)
