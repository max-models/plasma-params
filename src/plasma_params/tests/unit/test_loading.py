"""How markers are placed at the start: `InitialLoading`, its perturbations, `LoadingRegion`."""

import astropy.units as u
import pytest

from plasma_params import (
    Case,
    DensityPerturbation,
    Domain,
    InitialLoading,
    Kappa,
    LoadingRegion,
    Species,
    TemperaturePerturbation,
)
from plasma_params.constants import ELECTRON_VOLT
from plasma_params.testing import assert_roundtrip


def test_loading_with_units():
    loading = InitialLoading(
        drift=["1 km/s"],
        temperatures=["1 eV", 2 * u.eV, "11604.5 K"],
        quiet=True,
        velocity_bases=[3, 5, 7],
        perturbations=[
            {"amplitude": 0.01, "mode": 2},
            DensityPerturbation(0.02, axis=1, phase=0.5),
        ],
        jitter=1e-6,
    )
    assert loading.drift == (1000.0,)
    assert loading.temperatures == pytest.approx(
        (ELECTRON_VOLT, 2 * ELECTRON_VOLT, ELECTRON_VOLT), rel=1e-4
    )
    assert loading.drift_of(3) == (1000.0, 0.0, 0.0)
    assert loading.perturbations[0].wavenumber_factor == pytest.approx(
        4 * 3.141592653589793
    )
    assert loading.thermal_speeds(3, 0.0, 1.0)[1] == pytest.approx(
        (2 * ELECTRON_VOLT) ** 0.5
    )
    assert InitialLoading().thermal_speeds(2, 4.0, 1.0) == (2.0, 2.0)
    assert InitialLoading(
        drift="5 m/s", temperatures="1 eV"
    ).temperatures == pytest.approx((ELECTRON_VOLT,))
    assert InitialLoading(drift=None).drift == ()
    assert_roundtrip(loading)
    assert InitialLoading().to_dict() == {}
    loading.check("e", ndim=2, nvel=3)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"drift": [float("inf")]}, "drift must be finite"),
        ({"temperatures": [-1.0]}, "temperatures must be finite"),
        ({"velocity_bases": [2]}, "need a quiet start"),
        ({"jitter": -1.0}, "jitter must be finite"),
        ({"region": LoadingRegion([0.0, 1.0], [1.0, 1.0])}, "a distance apart"),
    ],
)
def test_invalid_loadings(kwargs, match):
    with pytest.raises(ValueError, match=match):
        InitialLoading(**kwargs)


def test_the_loading_must_fit_the_model():
    with pytest.raises(ValueError, match="drift has 2 components"):
        InitialLoading(drift=[1.0, 2.0]).check("e", ndim=1, nvel=1)
    with pytest.raises(ValueError, match="temperatures has 1 components"):
        InitialLoading(temperatures=["1 eV"]).check("e", ndim=1, nvel=3)
    with pytest.raises(ValueError, match="perturbation along axis 1"):
        InitialLoading(perturbations=[{"amplitude": 0.1, "axis": 1}]).check("e", 1, 1)
    with pytest.raises(ValueError, match="add up to"):
        InitialLoading(perturbations=[{"amplitude": 0.6}, {"amplitude": 0.5}]).check(
            "e", 1, 1
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"amplitude": 1.0}, r"\|amplitude\| < 1"),
        ({"amplitude": float("nan")}, "finite"),
        ({"amplitude": 0.1, "mode": 0}, "mode of a perturbation is >= 1"),
        ({"amplitude": 0.1, "axis": -1}, "axis of a perturbation is >= 0"),
        ({"amplitude": 0.1, "mode": 1.5}, "integer"),
    ],
)
@pytest.mark.parametrize("kind", [DensityPerturbation, TemperaturePerturbation])
def test_invalid_perturbations(kind, kwargs, match):
    with pytest.raises(ValueError, match=match) as error:
        kind(**kwargs)
    if "mode" not in kwargs and "axis" not in kwargs:
        assert f"a {kind.quantity} perturbation" in str(error.value)


def test_temperature_perturbations():
    loading = InitialLoading(
        temperatures=["1 eV", "2 eV"],
        perturbations=[{"amplitude": 0.1}],
        temperature_perturbations=[
            {"amplitude": -0.7, "mode": 2, "axis": 1, "phase": 0.5},
            TemperaturePerturbation(0.2),
        ],
    )
    first, second = loading.temperature_perturbations
    assert first == TemperaturePerturbation(-0.7, mode=2, axis=1, phase=0.5)
    assert first.wavenumber_factor == pytest.approx(4 * 3.141592653589793)
    assert loading.perturbations == (DensityPerturbation(0.1),)
    # the two kinds differ, also with the same numbers
    assert second != DensityPerturbation(0.2)
    assert loading.to_dict()["temperature_perturbations"] == [
        {"amplitude": -0.7, "mode": 2, "axis": 1, "phase": 0.5},
        {"amplitude": 0.2, "mode": 1},
    ]
    assert_roundtrip(loading)
    assert "temperature_perturbations" not in InitialLoading().to_dict()
    loading.check("e", ndim=2, nvel=2)


def test_temperature_perturbations_must_fit_the_model():
    with pytest.raises(ValueError, match="temperature perturbation along axis 1, the"):
        InitialLoading(temperature_perturbations=[{"amplitude": 0.1, "axis": 1}]).check(
            "e", 1, 1
        )
    loading = InitialLoading(
        temperature_perturbations=[{"amplitude": 0.6}, {"amplitude": -0.4, "mode": 2}]
    )
    with pytest.raises(ValueError, match=r"add up to .* 1.0 >= 1 \(negative temp"):
        loading.check("e", 1, 1)
    # each axis, and the density, counts on its own
    InitialLoading(
        perturbations=[{"amplitude": 0.6}],
        temperature_perturbations=[
            {"amplitude": 0.6},
            {"amplitude": 0.6, "axis": 1},
        ],
    ).check("e", 2, 1)


def test_a_temperature_profile_needs_a_maxwellian():
    with pytest.raises(ValueError, match="Maxwellian distribution, got Kappa"):
        InitialLoading(
            distribution=Kappa(kappa=4.0, temperatures=["1 eV"]),
            temperature_perturbations=[{"amplitude": 0.1}],
        )


def test_the_perturbations_are_not_mixed_up():
    with pytest.raises(TypeError, match="takes TemperaturePerturbation, got Density"):
        InitialLoading(temperature_perturbations=[DensityPerturbation(0.1)])
    with pytest.raises(TypeError, match="takes DensityPerturbation, got Temperature"):
        InitialLoading(perturbations=[TemperaturePerturbation(0.1)])


def test_loading_region():
    region = LoadingRegion(["1 mm", 0.0], [2e-3, "1 cm"])
    assert region.lower_bound == (0.001, 0.0) and region.upper_bound == (0.002, 0.01)
    assert not region.is_whole_domain
    assert_roundtrip(region)
    assert LoadingRegion().is_whole_domain and LoadingRegion().to_dict() == {}
    assert_roundtrip(LoadingRegion())
    assert LoadingRegion(1.0, 2.0).lower_bound == (1.0,)
    with pytest.raises(ValueError, match="both lower_bound and upper_bound"):
        LoadingRegion(lower_bound=[0.0])
    with pytest.raises(ValueError, match="as many values"):
        LoadingRegion([0.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="must not be below"):
        LoadingRegion([1.0], [0.0])


def test_a_loading_region_expands_its_bounds_per_axis():
    assert LoadingRegion(lower_bound=0.2, upper_bound=0.5).bounds(2) == (
        (0.2, 0.2),
        (0.5, 0.5),
    )
    assert LoadingRegion(["1 mm", 0.0], [2e-3, "1 cm"]).bounds(2) == (
        (0.001, 0.0),
        (0.002, 0.01),
    )
    assert LoadingRegion().bounds(2, [0.0, 1.0], [2.0, 3.0]) == (
        (0.0, 1.0),
        (2.0, 3.0),
    )
    assert LoadingRegion().bounds(2, ["1 mm", "2 mm"], ["3 mm", "4 mm"]) == (
        (0.001, 0.002),
        (0.003, 0.004),
    )
    with pytest.raises(ValueError, match="domain's lower and upper bounds"):
        LoadingRegion().bounds(2)
    assert LoadingRegion([0.5], [2.0]).bounds(2) == ((0.5, 0.5), (2.0, 2.0))
    with pytest.raises(ValueError, match="needs 2 values"):
        LoadingRegion([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]).bounds(2)


def test_a_loading_has_a_region_of_the_domain():
    loading = InitialLoading(
        region={"lower_bound": ["4 mm", 0.0], "upper_bound": ["6 mm", 0.1]}
    )
    assert loading.region == LoadingRegion([4e-3, 0.0], [6e-3, 0.1])
    assert_roundtrip(loading)
    # a region without bounds is the whole domain, as none is
    assert InitialLoading(region=LoadingRegion()) == InitialLoading()
    layer = Species("e-", number_density=1e15, temperature=0.0, loading=loading)
    Case(domain=Domain(ndim=2, upper_bound=[1e-2, 0.1]), species=[layer])
    with pytest.raises(ValueError, match="species 'e-': the region .* leaves"):
        Case(domain=Domain(ndim=2, upper_bound=[5e-3, 0.1]), species=[layer])
