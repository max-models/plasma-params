"""What a code supports: `Capabilities`."""

import pytest

from plasma_params import (
    Capabilities,
    Case,
    DensityPerturbation,
    Dirichlet,
    Domain,
    FaceProfile,
    FieldBCs,
    InitialLoading,
    LoadingRegion,
    Neumann,
    ParticleBCs,
    Periodic,
    Species,
    TemperaturePerturbation,
    UnsupportedError,
)


def _case(**kwargs):
    params = {
        "domain": Domain(ndim=2, upper_bound=1.0),
        "field_bcs": FieldBCs(x=Dirichlet(0.0), y=Periodic()),
        "particle_bcs": ParticleBCs(x="kill", y="periodic"),
        "species": [Species("e-")],
    }
    params.update(kwargs)
    return Case(**params)


def test_everything_is_supported_by_default():
    assert Capabilities(code="any").problems(_case()) == []
    Capabilities(code="any").check(_case())


def test_one_error_lists_every_problem():
    sapic = Capabilities(
        code="SAPIC", ndim=2, nvel=(2, 3), field_bcs="periodic", particle_bcs="periodic"
    )
    with pytest.raises(UnsupportedError) as caught:
        _case().check(sapic)
    error = caught.value
    assert error.code == "SAPIC"
    assert error.problems == [
        "field boundary x/min: dirichlet",
        "field boundary x/max: dirichlet",
        "particle boundary x/min: kill",
        "particle boundary x/max: kill",
    ]
    assert str(error).startswith("SAPIC does not support:\n  - field boundary x/min")
    assert isinstance(error, ValueError)


def test_the_particle_boundaries_of_a_species():
    own = ParticleBCs(x=(None, "reflect"))
    code = Capabilities(code="no reflection", particle_bcs=("kill", "periodic"))
    assert code.problems(_case(species=[Species("e-", particle_bcs=own)])) == [
        "species 'e-': particle boundary x/max: reflect"
    ]


def test_dimensions_and_coordinates():
    code = Capabilities(code="line", ndim=1, nvel=1, coordinates="cartesian")
    case = _case(
        domain=Domain(ndim=2, upper_bound=1.0, coordinates="cylindrical"), nvel=3
    )
    assert code.problems(case) == [
        "2 axes (supported: [1])",
        "3 velocity components (supported: [1])",
        "cylindrical coordinates",
    ]


def test_kinds_of_field_values():
    profile = FaceProfile(coordinate="y", points=[0.0, 1.0], values=[0.0, 1.0])
    bcs = FieldBCs(
        x=(Dirichlet("100 * sin(2 * pi * 1e6 * t)"), Neumann(profile)), y=Periodic()
    )
    code = Capabilities(
        code="static", field_values="constant", time_dependent_fields=False
    )
    assert code.problems(_case(field_bcs=bcs)) == [
        "field boundary x/min: a value given as expression",
        "field boundary x/min: a time-dependent value",
        "field boundary x/max: a value given as profile",
        "field boundary x/max: a time-dependent value",
    ]


def test_species_features():
    loading = InitialLoading(
        quiet=True,
        perturbations=[DensityPerturbation(amplitude=0.1)],
        temperature_perturbations=[TemperaturePerturbation(amplitude=0.1)],
        jitter=0.01,
        region=LoadingRegion(0.0, 0.01),
    )
    species = [
        Species("e-", loading=loading),
        Species(name="dust", mass="1e-15 kg", charge_number=-1000),
    ]
    code = Capabilities(
        code="plain",
        quiet_start=False,
        perturbations=False,
        temperature_perturbations=False,
        jitter=False,
        loading_region=False,
        custom_species=False,
    )
    assert code.problems(_case(species=species)) == [
        "species 'e-': a quiet start",
        "species 'e-': density perturbations",
        "species 'e-': temperature perturbations",
        "species 'e-': jitter",
        "species 'e-': a loading region",
        "species 'dust': a custom species (no particle)",
    ]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"field_bcs": ("robin",)}, r"field_bcs: unknown \['robin'\]"),
        ({"field_values": ("table",)}, r"field_values: unknown \['table'\]"),
        ({"waveforms": ("sawtooth",)}, r"waveforms: unknown \['sawtooth'\]"),
        ({"particle_bcs": ("absorb",)}, "absorb"),
    ],
)
def test_unknown_names(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Capabilities(code="x", **kwargs)
