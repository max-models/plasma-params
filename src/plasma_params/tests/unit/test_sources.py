"""Particle sources: their rates, what is refused, the case and normalized units."""

import dataclasses
import json
import math

import astropy.units as u
import pytest
import yaml

from plasma_params import (
    Axis,
    Beam,
    Capabilities,
    Case,
    Dirichlet,
    Domain,
    FieldBCs,
    InitialLoading,
    Kappa,
    Kill,
    LoadingRegion,
    LossCone,
    Maxwellian,
    Normalization,
    ParticleBC,
    ParticleBCs,
    Periodic,
    Scan,
    Source,
    Species,
    SurfaceSource,
    Tabulated,
    UniformGrid,
    VolumeSource,
    validate,
)
from plasma_params.capabilities import UnsupportedError
from plasma_params.constants import ELECTRON_MASS
from plasma_params.schema import SchemaError, validation_errors
from plasma_params.testing import assert_roundtrip

EV = 1.602176634e-19
ELECTRONS = Species("e-", number_density="1e15 m^-3", temperature="3 eV", name="e")
VOLUME = {"type": "volume", "species": "e", "rate_density": "1e22 m^-3 s^-1"}
SURFACE = {
    "type": "surface",
    "species": "e",
    "face": "x/min",
    "flux": "1e20 m^-2 s^-1",
}

SOURCES = {
    "volume": VOLUME,
    "region": {
        **VOLUME,
        "region": {"lower_bound": ["2 mm"], "upper_bound": ["1.5 cm"]},
        "temperature": "5 eV",
    },
    "drifting volume": {**VOLUME, "loading": {"drift": ["1e6 m/s", 0.0]}},
    "surface": SURFACE,
    "beam": {
        **SURFACE,
        "face": "x/max",
        "loading": {
            "distribution": {"kind": "beam", "spread": "1 km/s", "drift": ["-1e6 m/s"]}
        },
    },
    "temperatures": {
        **SURFACE,
        "loading": {"temperatures": ["1 eV", "2 eV", "0.1 eV"]},
    },
    "drift and temperature": {
        **SURFACE,
        "loading": {"drift": ["10 km/s"]},
        "temperature": "300 K",
    },
    "resting": {**VOLUME, "loading": {}, "temperature": 0.0},
    "off": {**VOLUME, "rate_density": 0},
    "closed": {**SURFACE, "flux": 0.0},
}


def _case(*sources, domain=None, species=(ELECTRONS,), **kwargs):
    domain = Domain(upper_bound="2 cm") if domain is None else domain
    return Case(domain=domain, species=list(species), sources=list(sources), **kwargs)


# -- the file form ---------------------------------------------------------------------


@pytest.mark.parametrize("name", SOURCES)
def test_a_source_round_trips_as_dict_yaml_and_case_file(name, tmp_path):
    source = Source.from_dict(SOURCES[name])
    assert_roundtrip(source)
    assert type(source).kind == SOURCES[name]["type"]
    written = yaml.safe_load(yaml.safe_dump(source.to_dict()))
    assert Source.from_dict(written) == type(source).from_dict(written) == source
    assert set(written) == set(SOURCES[name])
    assert validation_errors(SOURCES[name], Source) == []
    assert validation_errors(SOURCES[name], type(source)) == []
    case = _case(source)
    assert_roundtrip(case)
    assert Case.from_file(case.to_file(tmp_path / "case.yaml")) == case
    validate(yaml.safe_load((tmp_path / "case.yaml").read_text()))


def test_the_python_form_equals_the_file_form():
    assert Source.from_dict(SOURCES["region"]) == VolumeSource(
        "e",
        rate_density=1e22 / (u.m**3 * u.s),
        region=LoadingRegion(lower_bound=2e-3, upper_bound=1.5e-2),
        temperature=5 * u.eV,
    )
    surface = SurfaceSource("e", "x/min", 1e20)
    assert Source.from_dict(SURFACE) == surface
    assert (surface.axis, surface.side) == ("x", "min")
    # ``type`` may be left out where the class says it
    untyped = {key: value for key, value in SURFACE.items() if key != "type"}
    assert SurfaceSource.from_dict(untyped) == surface
    assert VolumeSource("e", 1.0, region=None).region.is_whole_domain
    with pytest.raises(dataclasses.FrozenInstanceError):
        surface.flux = 2.0


def test_an_empty_loading_is_not_the_loading_of_the_species():
    source = VolumeSource("e", 1.0, loading=InitialLoading())
    assert source.to_dict()["loading"] == {}
    assert Source.from_dict(source.to_dict()) == source != VolumeSource("e", 1.0)


# -- what is refused -------------------------------------------------------------------


REFUSED = {
    "no type": ({**VOLUME, "type": None}, "type.*volume.*surface.*None"),
    "unknown type": ({**VOLUME, "type": "object"}, "type.*'object'"),
    "list type": ({**VOLUME, "type": ["volume"]}, "type"),
    "unknown key": ({**VOLUME, "rate": 1.0}, r"unknown parameter.*\['rate'\]"),
    "flux of a volume": ({**VOLUME, "flux": 1.0}, r"unknown parameter.*\['flux'\]"),
    "region of a face": ({**SURFACE, "region": {}}, r"unknown.*\['region'\]"),
    "no species": ({**VOLUME, "species": ""}, "species"),
    "species number": ({**VOLUME, "species": 1}, "species"),
    "no rate": ({"type": "volume", "species": "e"}, "needs a rate_density"),
    "no flux": ({"type": "surface", "species": "e", "face": "x/min"}, "needs a flux"),
    "no face": ({"type": "surface", "species": "e", "flux": 1.0}, "face is one of"),
    "unknown face": ({**SURFACE, "face": "r/min"}, "face is one of.*'r/min'"),
    "face without a side": ({**SURFACE, "face": "x"}, "face is one of"),
    "face number": ({**SURFACE, "face": 0}, "face is one of"),
    "total rate": (
        {**VOLUME, "rate_density": "1e16 1/s"},
        "rate_density must be in units of m\\^-3 s\\^-1",
    ),
    "current density": (
        {**SURFACE, "flux": "1 A/m^2"},
        "flux must be in units of m\\^-2 s\\^-1",
    ),
    "temperature unit": ({**VOLUME, "temperature": "1 V"}, "temperature"),
    "region unit": (
        {**VOLUME, "region": {"lower_bound": "0 s", "upper_bound": "1 s"}},
        "lower_bound",
    ),
    "flat region": (
        {**VOLUME, "region": {"lower_bound": [0, 0.01], "upper_bound": [1, 0.01]}},
        "along y the region needs .*0.01 to 0.01 m",
    ),
    "nan region": (
        {**VOLUME, "region": {"lower_bound": 0.0, "upper_bound": math.nan}},
        "along x the region",
    ),
    "inf region": (
        {**VOLUME, "region": {"lower_bound": 0.0, "upper_bound": math.inf}},
        "along x the region",
    ),
    "reversed region": (
        {**VOLUME, "region": {"lower_bound": 0.02, "upper_bound": 0.01}},
        "must not be below",
    ),
    "half a region": ({**VOLUME, "region": {"lower_bound": 0.0}}, "both"),
    "quiet": ({**VOLUME, "loading": {"quiet": True}}, r"\['quiet'\].*initial state"),
    "perturbations": (
        {**VOLUME, "loading": {"perturbations": [{"amplitude": 0.1}]}},
        r"\['perturbations'\].*initial state",
    ),
    "temperature_perturbations": (
        {**VOLUME, "loading": {"temperature_perturbations": [{"amplitude": 0.1}]}},
        r"\['temperature_perturbations'\].*initial state",
    ),
    "jitter": (
        {**SURFACE, "loading": {"jitter": 0.01}},
        r"\['jitter'\].*initial state",
    ),
    "a region in the loading": (
        {**VOLUME, "loading": {"region": {"lower_bound": 0.0, "upper_bound": 0.01}}},
        r"\['region'\].*initial state",
    ),
    "two temperatures": (
        {**SURFACE, "loading": {"temperatures": "1 eV"}, "temperature": "1 eV"},
        "temperature of its own",
    ),
}
for _base, _key in (
    (VOLUME, "rate_density"),
    (SURFACE, "flux"),
    (VOLUME, "temperature"),
    (SURFACE, "temperature"),
):
    for _name, _value in {
        "negative": -1.0,
        "nan": math.nan,
        "inf": math.inf,
        "huge integer": 10**400,
        "bool": True,
        "list": [1.0, 2.0],
        "text": "much",
    }.items():
        _text = "source of 'e': cannot read 'much'" if _name == "text" else _key
        REFUSED[f"{_name} {_base['type']} {_key}"] = ({**_base, _key: _value}, _text)


@pytest.mark.parametrize("name", REFUSED)
def test_what_the_reader_refuses_the_schema_check_refuses_too(name):
    params, text = REFUSED[name]
    with pytest.raises(ValueError, match=text):
        Source.from_dict(params)
    with pytest.raises(ValueError, match=text):
        _case(params)
    assert validation_errors(params, Source)
    data = {**_case().to_dict(), "sources": [VOLUME, params]}
    with pytest.raises(SchemaError, match=r"sources\.1"):
        validate(data)


def test_a_mapping_of_the_other_kind_is_refused():
    with pytest.raises(ValueError, match="'volume', got 'surface'"):
        VolumeSource.from_dict(SURFACE)
    assert validation_errors(SURFACE, VolumeSource)
    with pytest.raises(ValueError, match="rate_density"):
        VolumeSource("e", 1j)


def test_sources_are_a_list_and_absent_ones_are_not_written():
    assert _case().sources == ()
    assert "sources" not in _case().to_dict()
    source = VolumeSource("e", 1.0)
    assert _case(source, SURFACE).sources[0] is source
    for value in (source, VOLUME, None, "e"):
        with pytest.raises(TypeError, match="sources is a list"):
            Case(domain=Domain(), species=[ELECTRONS], sources=value)
    for item in (None, "e", ELECTRONS):
        with pytest.raises(TypeError, match="ource"):
            _case(item)
    for params in ({**VOLUME, "region": 5}, {**VOLUME, "loading": "hot"}):
        with pytest.raises(TypeError):
            _case(params)
        assert validation_errors({**_case().to_dict(), "sources": [params]})


# -- the rate --------------------------------------------------------------------------


def _close(value):
    return pytest.approx(value, rel=1e-12, abs=0)


def test_the_rate_of_a_volume_by_hand():
    line = Domain(ndim=1, lower_bound=-1.0, upper_bound=3.0)
    plane = Domain(ndim=2, upper_bound=[4.0, 5.0])
    box = Domain(ndim=3, upper_bound=[4.0, 5.0, 6.0])
    source = VolumeSource("e", 10.0)
    assert source.rate(line) == _close(40.0)  # per s and m^2
    assert source.rate(plane) == _close(200.0)  # per s and m
    assert source.rate(box) == _close(1200.0)  # per s
    part = dataclasses.replace(source, region=LoadingRegion([1, 2, 3], [2, 4, 6]))
    assert part.rate(box) == _close(10.0 * 1 * 2 * 3)
    # one bound holds along every axis
    cube = dataclasses.replace(source, region=LoadingRegion(1.0, 3.0))
    assert [cube.rate(d) for d in (line, plane, box)] == _close([20.0, 40.0, 80.0])
    assert VolumeSource("e", 0.0).rate(box) == 0.0


def test_the_rate_of_a_face_by_hand():
    line = Domain(ndim=1, lower_bound=-1.0, upper_bound=3.0)
    plane = Domain(ndim=2, upper_bound=[4.0, 5.0])
    box = Domain(ndim=3, upper_bound=[4.0, 5.0, 6.0])

    def rates(domain):
        return [
            SurfaceSource("e", f"{axis}/{side}", 10.0).rate(domain)
            for axis in domain.axes
            for side in ("min", "max")
        ]

    assert rates(line) == [10.0, 10.0]
    assert rates(plane) == _close([50.0, 50.0, 40.0, 40.0])
    assert rates(box) == _close([300.0, 300.0, 240.0, 240.0, 200.0, 200.0])
    assert SurfaceSource("e", "x/min", 0.0).rate(box) == 0.0


def test_the_rates_in_a_cylinder():
    # an annulus of radii 2 and 3 m, 5 m long: z along x, r along y
    domain = Domain(
        ndim=2, lower_bound=[0, 2], upper_bound=[5, 3], coordinates="cylindrical"
    )
    volume, across = math.pi * (9 - 4) * 5, math.pi * (9 - 4)
    assert VolumeSource("e", 7.0).rate(domain, radial_axis=1) == _close(7 * volume)
    inner = VolumeSource("e", 7.0, region=LoadingRegion([1, 2], [3, 2.5]))
    assert inner.rate(domain, 1) == _close(7 * math.pi * (2.5**2 - 4) * 2)
    for face, area in {
        "x/min": across,
        "x/max": across,
        "y/min": 2 * math.pi * 2 * 5,
        "y/max": 2 * math.pi * 3 * 5,
    }.items():
        assert SurfaceSource("e", face, 7.0).rate(domain, 1) == _close(7 * area)
    # the radius alone: per metre of the length
    disc = Domain(ndim=1, upper_bound=2.0, coordinates="cylindrical")
    assert VolumeSource("e", 1.0).rate(disc, 0) == _close(math.pi * 4)
    assert SurfaceSource("e", "x/max", 1.0).rate(disc, 0) == _close(4 * math.pi)
    # r first, z second
    turned = Domain(ndim=2, upper_bound=[3, 5], coordinates="cylindrical")
    assert SurfaceSource("e", "x/max", 1.0).rate(turned, 0) == _close(30 * math.pi)
    assert SurfaceSource("e", "y/max", 1.0).rate(turned, 0) == _close(9 * math.pi)


def test_a_rate_that_cannot_be_given_is_refused():
    disc = Domain(ndim=1, upper_bound=2.0, coordinates="cylindrical")
    for source in (VolumeSource("e", 1.0), SurfaceSource("e", "x/max", 1.0)):
        with pytest.raises(ValueError, match="source of 'e'.*needs radial_axis"):
            source.rate(disc)
        with pytest.raises(ValueError, match="radial_axis is one of"):
            source.rate(disc, radial_axis=1)
        negative = dataclasses.replace(disc, lower_bound=-1.0)
        with pytest.raises(ValueError, match="a radius is >= 0"):
            source.rate(negative, radial_axis=0)
    with pytest.raises(ValueError, match="x/min is the axis r = 0"):
        SurfaceSource("e", "x/min", 1.0).rate(disc, radial_axis=0)
    with pytest.raises(ValueError, match="face y/min is on axis y"):
        SurfaceSource("e", "y/min", 1.0).rate(Domain())
    outside = VolumeSource("e", 1.0, region=LoadingRegion([0, 0], [1, 2]))
    with pytest.raises(ValueError, match=r"from .* leaves .* along \['y'\]"):
        outside.rate(Domain(ndim=2))
    with pytest.raises(ValueError, match="needs 3 values"):
        outside.rate(Domain(ndim=3))
    for strength, length in ((1e300, 1e30), (1e-300, 1e-30)):
        with pytest.raises(ValueError, match="out of range"):
            VolumeSource("e", strength).rate(Domain(upper_bound=length))
    huge = Domain(upper_bound=1e200, coordinates="cylindrical")
    with pytest.raises(ValueError, match="volume source of 'e'"):
        VolumeSource("e", 1.0).rate(huge, radial_axis=0)


def test_a_cylinder_with_an_angle_has_no_rate_here():
    # the full turn is in 2 pi already, a third axis would count it again
    domain = Domain(ndim=3, upper_bound=[2.0, 3.0, 5.0], coordinates="cylindrical")
    for source in (
        VolumeSource("e", 1.0),
        *(SurfaceSource("e", face, 1.0) for face in ("x/min", "y/max", "z/min")),
    ):
        with pytest.raises(ValueError, match="source of 'e'.*full turn.*got 3 axes"):
            source.rate(domain, radial_axis=1)
    with pytest.raises(ValueError, match="volume .*got 3 axes"):
        domain.volume(radial_axis=1)


def test_a_null_entry_is_one_not_given():
    for params in (
        {**VOLUME, "region": None, "loading": None, "temperature": None},
        {**SURFACE, "loading": None, "temperature": None},
    ):
        assert Source.from_dict(params) == Source.from_dict(
            {key: value for key, value in params.items() if value is not None}
        )
        assert validation_errors(params, Source) == []


def test_no_face_of_that_name():
    for axis, side in (("y", "min"), ("x", "left")):
        with pytest.raises(ValueError, match=f"no face {axis}/{side}"):
            Domain().face_area(axis, side)


# -- the velocities --------------------------------------------------------------------


def test_the_velocities_are_those_of_the_species_unless_given():
    drifting = dataclasses.replace(ELECTRONS, loading=InitialLoading(drift=1e5))
    own = InitialLoading(distribution=Kappa(kappa=4.0))
    for source, species, distribution, temperature in (
        (VolumeSource("e", 1.0), ELECTRONS, Maxwellian(), 3 * EV),
        (VolumeSource("e", 1.0), drifting, Maxwellian(1e5), 3 * EV),
        (VolumeSource("e", 1.0, temperature=EV), drifting, Maxwellian(1e5), EV),
        (VolumeSource("e", 1.0, loading=own), drifting, Kappa(4.0), 3 * EV),
        (VolumeSource("e", 1.0, None, own, EV), drifting, Kappa(4.0), EV),
        (
            VolumeSource("e", 1.0, None, InitialLoading()),
            drifting,
            Maxwellian(),
            3 * EV,
        ),
    ):
        found, fallback = source.distribution_over(species)
        assert found == distribution
        assert fallback == _close(temperature)
        assert found.component_temperatures(3, 1.0, fallback) == _close(
            (temperature,) * 3
        )
    with pytest.raises(ValueError, match="got the species 'e-'"):
        VolumeSource("e", 1.0).distribution_over(Species("e-"))


@pytest.mark.parametrize(
    "distribution",
    [
        Maxwellian(temperatures=[EV] * 3),
        Kappa(4.0, temperatures=[EV] * 3),
        Beam(spread=1e3),
        LossCone(temperature=EV, loss_angle=0.5),
        Tabulated(knots=[0.0, 1e3], values=[1.0, 1.0]),
    ],
)
def test_a_temperature_that_would_have_no_effect_is_refused(distribution):
    loading = InitialLoading(distribution=distribution)
    with pytest.raises(ValueError, match="not both"):
        VolumeSource("e", 1.0, loading=loading, temperature=EV)
    species = dataclasses.replace(ELECTRONS, loading=loading)
    _case(VOLUME, species=[species])
    text = r"sources\.0: volume source of 'e': temperature has no effect"
    with pytest.raises(ValueError, match=text):
        _case({**VOLUME, "temperature": EV}, species=[species])
    _case({**VOLUME, "temperature": EV, "loading": {}}, species=[species])


def test_a_quiet_start_of_the_species_does_not_stop_its_source():
    loading = InitialLoading(quiet=True, jitter=0.01)
    _case(VOLUME, SURFACE, species=[dataclasses.replace(ELECTRONS, loading=loading)])


# -- the case and the code -------------------------------------------------------------


def test_the_species_exists_and_may_have_several_sources():
    case = _case(VOLUME, VOLUME, SURFACE)
    assert len(case.sources) == 3
    with pytest.raises(
        ValueError, match=r"sources\.1: no species 'Ar\+' .* surface .*\['e'\]"
    ):
        _case(VOLUME, {**SURFACE, "species": "Ar+"})


def test_the_region_and_the_face_are_in_the_domain():
    for bounds in ((-1e-3, 0.01), (0.01, 0.03), (0.03, 0.04)):
        region = {"lower_bound": bounds[0], "upper_bound": bounds[1]}
        text = rf"sources\.0: .*from \({bounds[0]},\) to .*leaves the domain .* along \['x'\]"
        with pytest.raises(ValueError, match=text):
            _case({**VOLUME, "region": region})
    _case({**VOLUME, "region": {"lower_bound": 0.0, "upper_bound": "2 cm"}})
    with pytest.raises(ValueError, match="needs 1 values"):
        _case({**VOLUME, "region": {"lower_bound": [0, 0], "upper_bound": [1, 1]}})
    with pytest.raises(ValueError, match=r"face z/max is on axis z.*\['x', 'y'\]"):
        _case({**SURFACE, "face": "z/max"}, domain=Domain(ndim=2))
    _case({**SURFACE, "face": "z/max"}, domain=Domain(ndim=3))


def test_a_region_that_ends_on_the_face_up_to_rounding_is_in_the_domain():
    refused_exactly = 0
    for n in range(1, 200):
        domain = Domain(upper_bound=f"{n / 10} cm")
        source = VolumeSource("e", 1.0, region=LoadingRegion("0 mm", f"{n} mm"))
        refused_exactly += source.region.upper_bound > domain.upper_bound
        assert _case(source, domain=domain).sources[0] is source
        assert source.rate(domain) <= domain.volume()  # moved onto the face
        assert source.rate(domain) == _close(n * 1e-3)
    assert refused_exactly > 0  # some of them do differ in the last digit

    far = Domain(lower_bound=1000.0, upper_bound=1000.0 + 1e-6)
    lower, upper = 1000.0, math.nextafter(far.upper_bound[0], math.inf)
    assert far.region_bounds(LoadingRegion(lower, upper)) == (
        (1000.0,),
        far.upper_bound,
    )

    domain = Domain(ndim=2, lower_bound=-2.0, upper_bound=2.0)
    for excess, fits in ((3e-9, True), (5e-9, False)):  # 1e-9 of the 4 m
        for region in (
            LoadingRegion([-2 - excess, 0], [0, 1]),
            LoadingRegion([0, 0], [1, 2 + excess]),
        ):
            source = VolumeSource("e", 1.0, region=region)
            if fits:
                domain.check_region(region)
                assert source.problems(domain) == []
            else:
                with pytest.raises(ValueError, match="leaves the domain"):
                    domain.check_region(region)
    sliver = VolumeSource("e", 1.0, region=LoadingRegion([2.0, 0], [2 + 1e-9, 1]))
    with pytest.raises(ValueError, match=r"outside the domain along \['x'\]"):
        sliver.rate(domain)


def test_a_rounded_radius_below_zero_is_the_axis():
    domain = Domain(ndim=1, upper_bound=2.0, coordinates="cylindrical")
    source = VolumeSource("e", 1.0, region=LoadingRegion(-1e-12, 1.0))
    assert source.rate(domain, radial_axis=0) == _close(math.pi)


def test_the_loading_fits_the_velocity_components():
    with pytest.raises(ValueError, match=r"sources\.0: .*drift has 2 .*nvel = 1"):
        _case(SOURCES["drifting volume"], nvel=1)
    with pytest.raises(ValueError, match=r"sources\.0: .*temperatures has 3 "):
        _case(SOURCES["temperatures"], nvel=2)


def test_a_periodic_face_is_a_problem():
    walls = ParticleBCs(x=Kill())
    text = r"sources\.0: surface source of 'e': face x/min is periodic"
    for bcs in (
        {"field_bcs": FieldBCs(x=Periodic())},
        {"particle_bcs": ParticleBCs(x=Periodic())},
        {"particle_bcs": ParticleBCs((ParticleBC.PERIODIC, ParticleBC.KILL))},
    ):
        with pytest.raises(ValueError, match=text):
            _case(SURFACE, **bcs)
        _case(VOLUME, **bcs)
    one_side = ParticleBCs((ParticleBC.PERIODIC, ParticleBC.KILL))
    _case({**SURFACE, "face": "x/max"}, particle_bcs=one_side)
    # the species' own condition holds over that of the run
    periodic = dataclasses.replace(ELECTRONS, particle_bcs=one_side)
    with pytest.raises(ValueError, match=text):
        _case(SURFACE, species=[periodic], particle_bcs=walls)
    unset = ParticleBCs((None, ParticleBC.KILL))
    with pytest.raises(ValueError, match=text):
        _case(
            SURFACE,
            species=[dataclasses.replace(ELECTRONS, particle_bcs=unset)],
            particle_bcs=one_side,
        )
    absorbed = dataclasses.replace(
        ELECTRONS, particle_bcs=ParticleBCs((ParticleBC.KILL, None))
    )
    _case(SURFACE, species=[absorbed], particle_bcs=one_side)
    grounded = FieldBCs(x=(Dirichlet(0.0), Dirichlet(0.0)))
    _case(SURFACE, field_bcs=grounded, particle_bcs=walls)
    # another axis may be periodic
    mixed = FieldBCs(x=(Dirichlet(0.0), Dirichlet(0.0)), y=Periodic())
    _case(SURFACE, domain=Domain(ndim=2), field_bcs=mixed)


def test_the_face_at_the_axis_of_a_cylinder_is_a_problem():
    domain = Domain(ndim=2, upper_bound=[5.0, 3.0], coordinates="cylindrical")
    walls = (ParticleBC.KILL, ParticleBC.KILL)
    bcs = ParticleBCs(walls, (ParticleBC.AXIS, ParticleBC.KILL))
    with pytest.raises(ValueError, match=r"sources\.0: .*y/min is the axis r = 0"):
        _case({**SURFACE, "face": "y/min"}, domain=domain, particle_bcs=bcs)
    case = _case(
        *({**SURFACE, "face": face, "flux": 1.0} for face in ("y/max", "x/min")),
        {**VOLUME, "rate_density": 1.0},
        domain=domain,
        particle_bcs=bcs,
    )
    rates = [s.rate(case.domain, case.radial_axis) for s in case.sources]
    assert rates == _close([30 * math.pi, 9 * math.pi, 45 * math.pi])


def test_two_radial_axes_are_reported_with_a_source():
    domain = Domain(ndim=2, coordinates="cylindrical")
    with pytest.raises(ValueError, match="more than one radial axis"):
        _case(
            SURFACE,
            domain=domain,
            field_bcs=FieldBCs(
                x=(Axis(), Dirichlet(0.0)), y=(Dirichlet(0.0), Dirichlet(0.0))
            ),
            particle_bcs=ParticleBCs(
                (ParticleBC.KILL, ParticleBC.KILL), (ParticleBC.AXIS, ParticleBC.KILL)
            ),
        )


def test_replace_and_scan_change_a_source():
    ions = Species("Ar+", temperature="300 K", name="i")
    case = _case(VOLUME, {**SURFACE, "species": "i"}, VOLUME, species=[ELECTRONS, ions])
    assert case.replace("sources.0.rate_density", 5.0).sources[0].rate_density == 5.0
    assert case.replace("sources.i.flux", "2 m^-2 s^-1").sources[1].flux == 2.0
    assert case.replace("sources.i.face", "x/max").sources[1].side == "max"
    with pytest.raises(ValueError, match="'e' is ambiguous"):
        case.replace("sources.e.rate_density", 5.0)
    with pytest.raises(ValueError, match="path 'sources.i.flux'.*flux must be"):
        case.replace("sources.i.flux", -1.0)
    scan = Scan(case, {"sources.i.flux": [1.0, 3.0]})
    assert [c.sources[1].flux for c in scan] == [1.0, 3.0]


def test_capabilities_name_the_kinds_of_source():
    case = _case(VOLUME, SURFACE)
    case.check(Capabilities("all"))
    assert Capabilities("a", sources="volume").problems(case) == [
        "species 'e': a surface source"
    ]
    with pytest.raises(UnsupportedError, match="a volume source\n.*a surface source"):
        case.check(Capabilities("none", sources=()))
    _case().check(Capabilities("none", sources=()))
    with pytest.raises(ValueError, match=r"sources: unknown \['object'\]"):
        Capabilities("b", sources=["object"])


# -- normalized units ------------------------------------------------------------------


def test_normalized_sources_scale():
    normalization = Normalization(number_density="1e16 m^-3", temperature="2 eV")
    n0, t0 = 1e16, 2 * EV
    v0 = math.sqrt(t0 / ELECTRON_MASS)
    omega = math.sqrt(n0 * EV**2 / (8.8541878128e-12 * ELECTRON_MASS))
    length = v0 / omega
    assert normalization.rate_density == pytest.approx(n0 * omega, rel=1e-9, abs=0)
    assert normalization.flux == pytest.approx(n0 * v0, rel=1e-9, abs=0)
    data = {
        "schema_version": 1,
        "normalization": normalization.to_dict(),
        "domain": {"ndim": 1, "upper_bound": 20.0},
        "species": [{"particle": "e-", "number_density": 1.0, "temperature": 1.0}],
        "sources": [
            {
                "type": "volume",
                "species": "e-",
                "rate_density": 0.01,
                "region": {"lower_bound": 5.0, "upper_bound": 20.0},
                "temperature": 0.5,
            },
            {
                "type": "surface",
                "species": "e-",
                "face": "x/max",
                "flux": 0.4,
                "loading": {"drift": [-3.0], "temperatures": [0.1, "1 eV", 0.3]},
            },
            {
                "type": "surface",
                "species": "e-",
                "face": "x/min",
                "flux": "1e20 m^-2 s^-1",
            },
        ],
    }
    validate(data)
    case = Case.from_dict(json.loads(json.dumps(data)))
    volume, beam, plain = case.sources

    def near(value):
        return pytest.approx(value, rel=1e-9, abs=0)

    assert volume.rate_density == near(0.01 * n0 * omega)
    assert volume.region.lower_bound == near((5 * length,))
    assert volume.region.upper_bound == case.domain.upper_bound
    assert volume.temperature == near(0.5 * t0)
    assert volume.rate(case.domain) == near(0.01 * 15 * n0 * v0)
    assert beam.flux == near(0.4 * n0 * v0)
    assert beam.loading.drift == near((-3 * v0,))
    assert beam.loading.temperatures == near((0.1 * t0, EV, 0.3 * t0))
    assert plain.flux == 1e20

    written = case.to_dict()
    validate(written)
    first, second, third = written["sources"]
    assert first["rate_density"] == near(0.01)
    assert first["region"]["lower_bound"] == near([5.0])
    assert first["region"]["upper_bound"] == near([20.0])
    assert first["temperature"] == near(0.5)
    assert (second["flux"], second["face"]) == (near(0.4), "x/max")
    assert second["loading"]["drift"] == near([-3.0])
    assert third["flux"] == near(1e20 / (n0 * v0))
    again = Case.from_dict(written)
    assert again.sources[0].rate(again.domain) == near(volume.rate(case.domain))
    assert again.sources[1].flux == near(beam.flux)
    assert again.sources[1].loading.temperatures == near(beam.loading.temperatures)


@pytest.mark.parametrize(
    ("group", "entry"),
    [
        ("sources", {**VOLUME, "rate_density": 10**400}),
        ("backgrounds", {"particle": "Ar", "temperature": 1.0, "pressure": 10**400}),
    ],
)
def test_a_huge_normalized_integer_is_a_problem_and_no_crash(group, entry):
    data = {
        **_case().to_dict(),
        "normalization": {"number_density": 1e16, "temperature": "2 eV"},
        "species": [{"particle": "e-", "name": "e"}],
        group: [entry],
    }
    with pytest.raises(ValueError, match="out of range"):
        Case.from_dict(data)
    with pytest.raises(SchemaError, match=rf"{group}\.0: .*out of range"):
        validate(data)


def test_a_bad_normalization_is_reported_once_with_sources():
    data = {
        **_case(VOLUME).to_dict(),
        "normalization": {"number_density": 1e16, "temperature": -1.0},
    }
    problems = validation_errors(data)
    assert problems
    assert all("sources" not in problem for problem in problems)


def test_a_uniform_grid_takes_sources_too():
    grid = UniformGrid(ndim=1, upper_bound=2.0, num_gridpoints=5)
    assert VolumeSource("e", 3.0).rate(grid) == 6.0
    assert _case(VOLUME, domain=grid).sources[0].rate(grid) == 2e22


def test_a_source_on_the_axis_of_a_cylinder_in_one_dimension_is_refused():
    disc = Domain(ndim=1, upper_bound=2.0, coordinates="cylindrical")
    electrons = Species("e", mass=1.0, charge=-1.0)
    with pytest.raises(ValueError, match="x/min is the axis r = 0"):
        Case(
            domain=disc, species=[electrons], sources=[SurfaceSource("e", "x/min", 1.0)]
        )
