"""Tests for the velocity distributions of `InitialLoading`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from plasma_params import (
    Beam,
    Case,
    Dirichlet,
    Domain,
    FieldBCs,
    InitialLoading,
    Kappa,
    Kill,
    LossCone,
    Maxwellian,
    ParticleBCs,
    Species,
    Tabulated,
    validate,
)
from plasma_params.constants import ELECTRON_MASS, ELECTRON_VOLT
from plasma_params.scales import resolution_report
from plasma_params.schema import SchemaError
from plasma_params.testing import assert_roundtrip

MASS = ELECTRON_MASS
TEMPERATURE = 2.0 * ELECTRON_VOLT


def _approx(value, rel: float = 1e-12):
    return pytest.approx(value, rel=rel, abs=0)


def _gaussian_speed_pdf(v, v_th: float, drift: float = 0.0):
    speeds = np.asarray(v, dtype=float)
    if drift == 0.0:
        return (
            math.sqrt(2.0 / math.pi)
            * speeds**2
            / v_th**3
            * np.exp(-(speeds**2) / (2.0 * v_th**2))
        )
    x = speeds * drift / v_th**2
    with np.errstate(invalid="ignore", over="ignore"):
        ratio = np.where(np.abs(x) < 1e-8, 1.0, np.sinh(x) / np.where(x == 0, 1, x))
        return (
            math.sqrt(2.0 / math.pi)
            * speeds**2
            / v_th**3
            * np.exp(-(speeds**2 + drift**2) / (2.0 * v_th**2))
            * ratio
        )


def _kappa_speed_pdf(v, v_th: float, kappa: float, drift: float = 0.0):
    speeds = np.asarray(v, dtype=float)
    if drift == 0.0:
        factor = (2.0 * kappa - 3.0) * v_th**2
        constant = (
            4.0
            * math.gamma(kappa + 1.0)
            / (
                math.sqrt(math.pi)
                * math.gamma(kappa - 0.5)
                * (2.0 * kappa - 3.0) ** 1.5
                * v_th**3
            )
        )
        return constant * speeds**2 * (1.0 + speeds**2 / factor) ** (-(kappa + 1.0))
    factor = (2.0 * kappa - 3.0) * v_th**2
    velocity_norm = (
        math.gamma(kappa + 1.0) / (math.pi * factor) ** 1.5 / math.gamma(kappa - 0.5)
    )
    b = factor + speeds**2 + drift**2
    x = 2.0 * speeds * drift / b
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(
            np.abs(x) < 1e-8,
            1.0,
            ((1.0 - x) ** (-kappa) - (1.0 + x) ** (-kappa))
            / np.where(x == 0, 1, 2.0 * kappa * x),
        )
        return (
            4.0
            * math.pi
            * speeds**2
            * velocity_norm
            * (factor / b) ** (kappa + 1.0)
            * ratio
        )


def test_maxwellian_moments_and_speed_pdf():
    distribution = Maxwellian(drift=["1e5 m/s"], temperatures=["2 eV", "2 eV", "2 eV"])
    moments = distribution.moments(MASS, nvel=3)
    v_th = math.sqrt(TEMPERATURE / MASS)
    assert moments.density == 1.0
    assert moments.drift == (1e5, 0.0, 0.0)
    assert moments.temperatures == _approx((TEMPERATURE,) * 3)
    assert moments.temperature == _approx(TEMPERATURE)
    assert moments.thermal_speed == _approx(v_th)
    assert moments.thermal_speeds == _approx((v_th,) * 3)
    speeds = np.array([0.0, 0.5 * v_th, v_th, 2.0 * v_th, 1e5])
    expected = _gaussian_speed_pdf(speeds, v_th, 1e5)
    np.testing.assert_allclose(
        distribution.evaluate(speeds, MASS), expected, rtol=1e-12, atol=0.0
    )
    assert distribution.evaluate(v_th, MASS) == _approx(expected[2])
    assert distribution.evaluate(0.0, MASS) == 0.0
    assert distribution.evaluate(math.nan, MASS) != distribution.evaluate(
        math.nan, MASS
    )
    zero = Maxwellian(temperatures=["2 eV"])
    np.testing.assert_allclose(
        zero.evaluate(speeds, MASS),
        _gaussian_speed_pdf(speeds, v_th),
        rtol=1e-12,
        atol=0.0,
    )
    # zero drift and a fallback species temperature
    plain = Maxwellian()
    assert plain.moments(MASS, nvel=2, temperature=TEMPERATURE).drift == (0.0, 0.0)
    assert plain.moments(MASS, nvel=2, temperature=TEMPERATURE).temperatures == _approx(
        (TEMPERATURE,) * 2
    )
    with pytest.raises(ValueError, match="fallback temperature"):
        plain.evaluate(1.0, MASS)


def test_kappa_moments_match_its_temperature_and_pdf_integrates_to_one():
    kappa = 4.0
    distribution = Kappa(kappa=kappa, temperatures=["2 eV", "2 eV", "2 eV"])
    moments = distribution.moments(MASS, nvel=3)
    v_th = math.sqrt(TEMPERATURE / MASS)
    assert moments.density == 1.0
    assert moments.drift == (0.0, 0.0, 0.0)
    assert moments.temperatures == _approx((TEMPERATURE,) * 3)
    assert moments.temperature == _approx(TEMPERATURE)
    assert moments.thermal_speed == _approx(v_th)
    speeds = np.array([0.0, 0.5 * v_th, v_th, 2.0 * v_th])
    expected = _kappa_speed_pdf(speeds, v_th, kappa)
    np.testing.assert_allclose(
        distribution.evaluate(speeds, MASS), expected, rtol=1e-12, atol=0.0
    )
    grid = np.linspace(0.0, 50.0 * v_th, 200001)
    density = np.trapezoid(distribution.evaluate(grid, MASS), grid)
    second = np.trapezoid(distribution.evaluate(grid, MASS) * grid**2, grid)
    assert density == _approx(1.0, rel=2e-3)
    assert second / density == _approx(3.0 * v_th**2, rel=2e-3)
    drifting = Kappa(
        kappa=kappa,
        drift=["5e5 m/s"],
        temperatures=["2 eV", "2 eV", "2 eV"],
    )
    assert drifting.moments(MASS).drift == (5e5, 0.0, 0.0)
    np.testing.assert_allclose(
        drifting.evaluate(speeds, MASS),
        _kappa_speed_pdf(speeds, v_th, kappa, 5e5),
        rtol=1e-12,
        atol=0.0,
    )
    drifting_density = np.trapezoid(drifting.evaluate(grid, MASS), grid)
    assert drifting_density == _approx(1.0, rel=2e-3)
    for bad in (1.5, 1.4, 0.0, -1.0, math.nan, math.inf, "5"):
        with pytest.raises(ValueError, match="kappa"):
            Kappa(kappa=bad)


def test_beam_moments_and_pdf():
    spread = 2.0e4
    distribution = Beam(spread=spread, drift=["1e5 m/s", "0 m/s", "0 m/s"])
    moments = distribution.moments(MASS, nvel=3)
    v_th = spread
    assert moments.density == 1.0
    assert moments.drift == (1e5, 0.0, 0.0)
    assert moments.thermal_speeds == _approx((spread,) * 3)
    assert moments.temperatures == _approx((MASS * spread**2,) * 3)
    assert moments.thermal_speed == _approx(spread)
    speeds = np.array([0.0, spread, 1e5, 2e5, 3.0 * spread])
    expected = _gaussian_speed_pdf(speeds, v_th, 1e5)
    np.testing.assert_allclose(
        distribution.evaluate(speeds), expected, rtol=1e-12, atol=0.0
    )
    assert distribution.evaluate(1e5) == _approx(expected[2])
    zero_drift = Beam(spread=spread)
    assert zero_drift.moments(MASS).drift == (0.0, 0.0, 0.0)
    np.testing.assert_allclose(
        zero_drift.evaluate(speeds),
        _gaussian_speed_pdf(speeds, v_th),
        rtol=1e-12,
        atol=0.0,
    )
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="spread"):
            Beam(spread=bad)


def test_loss_cone_moments_match_the_closed_form_anisotropy():
    angle = math.pi / 3.0
    distribution = LossCone(temperature="2 eV", loss_angle=angle)
    cos2 = math.cos(angle) ** 2
    parallel = TEMPERATURE * cos2
    perpendicular = TEMPERATURE * (3.0 - cos2) / 2.0
    assert perpendicular == _approx(TEMPERATURE * (3.0 - 0.25) / 2.0)
    moments = distribution.moments(MASS, nvel=3)
    assert moments.density == 1.0
    assert moments.drift == (0.0, 0.0, 0.0)
    assert moments.temperatures == _approx((perpendicular, perpendicular, parallel))
    assert moments.temperature == _approx(TEMPERATURE)
    assert moments.thermal_speed == _approx(math.sqrt(TEMPERATURE / MASS))
    assert moments.thermal_speeds == _approx(
        (
            math.sqrt(perpendicular / MASS),
            math.sqrt(perpendicular / MASS),
            math.sqrt(parallel / MASS),
        )
    )
    assert distribution.component_temperatures(2, MASS) == _approx(
        (perpendicular, parallel)
    )
    assert distribution.component_temperatures(1, MASS) == _approx((parallel,))
    v_th = math.sqrt(TEMPERATURE / MASS)
    speeds = np.array([0.0, v_th, 2.0 * v_th])
    expected = (
        math.sqrt(2.0 / math.pi)
        * speeds**2
        / v_th**3
        * np.exp(-(speeds**2) / (2.0 * v_th**2))
    )
    np.testing.assert_allclose(distribution.evaluate(speeds, MASS), expected)
    grid = np.linspace(0.0, 20.0 * v_th, 100001)
    density = np.trapezoid(distribution.evaluate(grid, MASS), grid)
    assert density == _approx(1.0, rel=1e-3)
    drifting = LossCone(temperature="2 eV", loss_angle=angle, drift=["1e5 m/s"])
    drifting_density = np.trapezoid(drifting.evaluate(grid, MASS), grid)
    assert drifting_density == _approx(1.0, rel=2e-3)
    for bad in (0.0, -0.1, math.pi / 2.0, math.pi, math.nan, math.inf):
        with pytest.raises(ValueError, match="loss_angle"):
            LossCone(temperature="2 eV", loss_angle=bad)
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="temperature"):
            LossCone(temperature=bad, loss_angle=0.5)


def test_tabulated_moments_against_piecewise_integrals():
    distribution = Tabulated(knots=["0 m/s", "1 m/s", "2 m/s"], values=[0.0, 1.0, 0.0])
    moments = distribution.moments(MASS, nvel=3)
    # triangle over [0, 2]: area 1, <v^2> = (7/6)/1, T = m <v^2>/3
    assert distribution.density == _approx(1.0)
    assert moments.density == _approx(1.0)
    assert moments.drift == (0.0, 0.0, 0.0)
    assert moments.thermal_speed == _approx(math.sqrt(7.0 / 18.0))
    assert moments.temperatures == _approx((MASS * 7.0 / 18.0,) * 3)
    assert moments.temperature == _approx(MASS * 7.0 / 18.0)
    assert distribution.evaluate(0.0) == 0.0
    assert distribution.evaluate(0.5) == _approx(0.5)
    assert distribution.evaluate(1.0) == _approx(1.0)
    assert distribution.evaluate(1.5) == _approx(0.5)
    assert distribution.evaluate(2.0) == 0.0
    assert distribution.evaluate(-1.0) == 0.0
    assert distribution.evaluate(3.0) == 0.0
    assert distribution.evaluate(np.array([0.25, 0.75])).shape == (2,)
    assert distribution.evaluate(np.array([[0.25, 0.75]])).shape == (1, 2)
    assert distribution.evaluate(np.array([])).shape == (0,)
    # scaling the table scales density but not the shape moments
    scaled = Tabulated(knots=[0.0, 1.0, 2.0], values=[0.0, 2.0, 0.0])
    assert scaled.density == _approx(2.0)
    assert scaled.moments(MASS).thermal_speed == _approx(math.sqrt(7.0 / 18.0))
    # a flat top gives the closed-form moments of uniform [0, 1]
    flat = Tabulated(knots=[0.0, 1.0], values=[1.0, 1.0])
    assert flat.density == _approx(1.0)
    assert flat.moments(MASS).thermal_speed == _approx(1.0 / 3.0)
    zero = Tabulated(knots=[0.0, 1.0], values=[0.0, 0.0])
    assert zero.density == 0.0 and zero.evaluate(0.5) == 0.0
    with pytest.raises(ValueError, match="positive integral"):
        zero.moments(MASS)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"knots": [], "values": []}, "at least two knots"),
        ({"knots": [0.0], "values": [1.0]}, "at least two knots"),
        ({"knots": [0.0, 1.0], "values": [1.0]}, "same length"),
        ({"knots": [0.0, 1.0, 1.0], "values": [1.0, 1.0, 1.0]}, "strictly increase"),
        ({"knots": [1.0, 0.5], "values": [1.0, 1.0]}, "strictly increase"),
        ({"knots": [-1.0, 1.0], "values": [1.0, 1.0]}, "knots must be finite"),
        ({"knots": [0.0, math.nan], "values": [1.0, 1.0]}, "knots must be finite"),
        ({"knots": [0.0, 1.0], "values": [-1.0, 1.0]}, "values must be finite"),
        ({"knots": [0.0, 1.0], "values": [1.0, math.inf]}, "values must be finite"),
        ({"knots": [0.0, 1.0], "values": "1, 2"}, "sequence of numbers"),
        ({"knots": [0.0, 1.0], "values": [True, 1.0]}, "finite number"),
    ],
)
def test_tabulated_rejects_invalid_tables(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Tabulated(**kwargs)


def test_evaluation_works_for_scalar_and_arrays_everywhere():
    distributions = [
        (Maxwellian(temperatures=["2 eV"]), {"mass": MASS}),
        (Kappa(kappa=4.0, temperatures=["2 eV"]), {"mass": MASS}),
        (Beam(spread=1.0e4), {}),
        (LossCone(temperature="2 eV", loss_angle=0.5), {"mass": MASS}),
        (Tabulated(knots=[0.0, 1.0, 2.0], values=[0.0, 1.0, 0.0]), {}),
    ]
    for distribution, kwargs in distributions:
        scalar = distribution.evaluate(0.5, **kwargs)
        assert isinstance(scalar, float)
        one = distribution.evaluate(np.array([0.0, 0.5, 1.0]), **kwargs)
        assert isinstance(one, np.ndarray) and one.shape == (3,)
        two = distribution.evaluate(np.array([[0.5], [1.0]]), **kwargs)
        assert two.shape == (2, 1)
        empty = distribution.evaluate(np.array([]), **kwargs)
        assert isinstance(empty, np.ndarray) and empty.shape == (0,)


def test_distributions_round_trip_through_dict_yaml_and_schema(tmp_path):
    distributions = [
        Maxwellian(drift=["1 km/s"], temperatures=["2 eV", "3 eV"]),
        Kappa(kappa=4.5, drift=["2 km/s"], temperatures=["2 eV"]),
        Beam(spread="1e4 m/s", drift=["2e5 m/s"]),
        LossCone(temperature="2 eV", loss_angle=0.5, drift=["1 km/s"]),
        Tabulated(knots=["0 m/s", "1 m/s", "2 m/s"], values=[0.0, 1.0, 0.0]),
    ]
    for distribution in distributions:
        assert_roundtrip(distribution)
        loading = InitialLoading(distribution=distribution)
        assert_roundtrip(loading)
        assert loading.distribution == distribution
        data = loading.to_dict()
        assert validate(data, InitialLoading) is None
    assert InitialLoading().distribution == Maxwellian()
    assert InitialLoading().to_dict() == {}
    assert (
        "distribution"
        not in InitialLoading(drift=["1 km/s"], temperatures=["2 eV"]).to_dict()
    )

    case = Case(
        domain=Domain(ndim=2, upper_bound="1 cm"),
        species=[
            Species(
                "e-",
                number_density="1e16 m^-3",
                temperature="2 eV",
                loading=InitialLoading(
                    distribution=Tabulated(
                        knots=["0 m/s", "1e6 m/s"], values=[1.0, 0.0]
                    )
                ),
            )
        ],
        field_bcs=FieldBCs(x=Dirichlet(0.0), y=Dirichlet(0.0)),
        particle_bcs=ParticleBCs(x=Kill(), y=Kill()),
    )
    path = tmp_path / "case.yaml"
    case.to_file(path)
    assert Case.from_file(path) == case


def test_distribution_errors_and_defaults():
    with pytest.raises(ValueError, match="unknown distribution kind 'sawtooth'"):
        InitialLoading(distribution={"kind": "sawtooth"})
    with pytest.raises(ValueError, match="unknown parameter"):
        InitialLoading(distribution={"kind": "kappa", "kappa": 4.0, "bogus": 1})
    with pytest.raises(ValueError, match=r"needs \['kappa'\]"):
        InitialLoading(distribution={"kind": "kappa"})
    with pytest.raises(ValueError, match="needs a kind"):
        InitialLoading(distribution={})
    for kind in ([], {}, 1, True):
        with pytest.raises(ValueError, match="kind"):
            InitialLoading(distribution={"kind": kind})
    with pytest.raises(TypeError, match="Distribution or its mapping"):
        InitialLoading(distribution=3)
    with pytest.raises(ValueError, match="non-Maxwellian"):
        InitialLoading(drift=["1 m/s"], distribution=Kappa(kappa=4.0, drift=["2 m/s"]))
    with pytest.raises(ValueError, match="not both"):
        InitialLoading(drift=["1 m/s"], distribution=Maxwellian(drift=["2 m/s"]))
    with pytest.raises(ValueError, match="not both"):
        InitialLoading(
            temperatures=["1 eV"],
            distribution=Maxwellian(temperatures=["2 eV"]),
        )
    with pytest.raises(ValueError, match="non-Maxwellian"):
        InitialLoading(drift=["1 m/s"], distribution=Beam(spread=1e4))
    with pytest.raises(SchemaError):
        validate({"distribution": {"kind": "sawtooth"}}, InitialLoading)
    with pytest.raises(SchemaError):
        validate(
            {"distribution": {"kind": "kappa", "kappa": 4.0, "bogus": 1}},
            InitialLoading,
        )
    with pytest.raises(SchemaError):
        validate({"distribution": {"kind": "kappa"}}, InitialLoading)
    for bad in (
        {"kind": "kappa", "kappa": 1.0},
        {"kind": "beam", "spread": 0.0},
        {"kind": "loss_cone", "temperature": "2 eV", "loss_angle": 3.0},
        {"kind": "tabulated", "knots": ["0 m/s", "1 m/s"], "values": [1.0, -1.0]},
        {"kind": "tabulated", "knots": ["1 m/s", "0 m/s"], "values": [1.0, 1.0]},
    ):
        with pytest.raises(SchemaError):
            validate({"distribution": bad}, InitialLoading)
    # scalar temperatures and units still pass the schema
    validate(
        {"distribution": {"kind": "maxwellian", "temperatures": "2 eV"}},
        InitialLoading,
    )


def test_species_and_resolution_use_the_distribution_moments():
    beam = Species(
        "e-",
        number_density="1e16 m^-3",
        temperature="2 eV",
        loading=InitialLoading(
            distribution=Beam(spread="2e4 m/s", drift=["1e6 m/s", "0 m/s", "0 m/s"])
        ),
    )
    assert beam.thermal_speed == _approx(2e4)
    assert beam.temperatures(3) == _approx((MASS * 4e8,) * 3)
    assert beam.thermal_speeds(3) == _approx((2e4,) * 3)
    results = resolution_report([beam], dx=1e-3, dt=1e-8, ndim=1, nvel=3)
    cfl = next(r for r in results if r.criterion == "particle_cfl")
    assert cfl.value == (1.0e6 + 2.0e4) * 1e-8 / 1e-3

    cone = Species(
        "e-",
        number_density="1e16 m^-3",
        temperature="2 eV",
        loading=InitialLoading(
            distribution=LossCone(temperature="2 eV", loss_angle=math.pi / 3.0)
        ),
    )
    assert cone.thermal_speed == _approx(math.sqrt(TEMPERATURE / MASS))
    perp = TEMPERATURE * (3.0 - 0.25) / 2.0
    par = TEMPERATURE * 0.25
    assert cone.temperatures(3) == _approx((perp, perp, par))
    assert cone.thermal_speeds(3) == _approx(
        (math.sqrt(perp / MASS), math.sqrt(perp / MASS), math.sqrt(par / MASS))
    )

    table = Species(
        "e-",
        number_density="1e16 m^-3",
        loading=InitialLoading(
            distribution=Tabulated(knots=[0.0, 1.0, 2.0], values=[0.0, 1.0, 0.0])
        ),
    )
    assert table.thermal_speed == _approx(math.sqrt(7.0 / 18.0))
    assert table.thermal_speeds(2) == _approx((math.sqrt(7.0 / 18.0),) * 2)
    with pytest.raises(ValueError, match="loading.temperatures"):
        Species(
            "e-",
            loading=InitialLoading(temperatures=["1 eV", "2 eV"]),
        ).temperatures(3)
