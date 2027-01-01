"""Every group survives its file form, for generated values (Hypothesis)."""

import dataclasses
import json
import os

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from plasma_params import (
    RF,
    BackgroundGas,
    Case,
    CaseObject,
    Circuit,
    Collision,
    CrossSectionTable,
    DensityPerturbation,
    Dirichlet,
    Domain,
    ElectricField,
    Electrode,
    ExternalField,
    FieldBCs,
    Generator,
    InitialLoading,
    LoadingRegion,
    MagneticField,
    Neumann,
    Output,
    ParticleBC,
    ParticleBCs,
    Periodic,
    RandomParams,
    SpaceFunction,
    Species,
    SurfaceSource,
    TemperaturePerturbation,
    Timing,
    UniformGrid,
    VolumeSource,
)
from plasma_params.collisions import COLLISION_TYPES, ENERGY_FRAMES
from plasma_params.shapes import (
    Aperture2D,
    Aperture3D,
    Circle,
    Cuboid,
    EmitterTip,
    Line,
    Polygon,
    Rectangle,
    Sphere,
    Triangle,
)
from plasma_params.testing import assert_roundtrip

pytestmark = pytest.mark.filterwarnings("ignore")
#: more examples for a deeper search: ROUNDTRIP_EXAMPLES=5000 uv run pytest -k roundtrip
SETTINGS = settings(
    max_examples=int(os.environ.get("ROUNDTRIP_EXAMPLES", "60")), deadline=None
)

#: positive magnitudes over the range a plasma run spans, and beyond
POSITIVE = st.floats(min_value=1e-30, max_value=1e30)
SIGNED = st.one_of(POSITIVE, POSITIVE.map(lambda v: -v), st.just(0.0))
NONNEGATIVE = st.one_of(st.just(0.0), POSITIVE)
#: kT [J]; a larger bare number is refused as one without its unit
TEMPERATURES = st.floats(min_value=1e-30, max_value=1e-9)
PARTICLES = ["e-", "e+", "p+", "D+", "Ar+", "Ar 2+", "He-4 2+", "Ar", "H-"]


def assert_file_roundtrip(obj):
    """Round-trip through ``to_dict`` and through JSON text, as a file holds it."""
    assert_roundtrip(obj)
    text = json.dumps(obj.to_dict())
    assert type(obj).from_dict(json.loads(text)) == obj


@st.composite
def domains(draw, ndim=None):
    ndim = draw(st.integers(1, 3)) if ndim is None else ndim
    lower = draw(st.lists(st.floats(-1e3, 1e3), min_size=ndim, max_size=ndim))
    lengths = draw(st.lists(st.floats(1e-9, 1e3), min_size=ndim, max_size=ndim))
    upper = [lo + length for lo, length in zip(lower, lengths, strict=True)]
    coordinates = draw(st.sampled_from(["cartesian", "cylindrical"]))
    return Domain(
        ndim=ndim, lower_bound=lower, upper_bound=upper, coordinates=coordinates
    )


@st.composite
def timings(draw):
    dt = draw(POSITIVE)
    num_steps = draw(st.integers(0, 10**7))
    t_start = draw(st.one_of(st.just(0.0), st.floats(0.0, 1e3).map(lambda v: v * dt)))
    given_ = draw(st.sampled_from(["dt_steps", "dt_end", "end_steps"]))
    timing = Timing(dt=dt, num_steps=num_steps, t_start=t_start)
    if given_ == "dt_end":
        return Timing(dt=dt, t_end=timing.t_end, t_start=t_start)
    if given_ == "end_steps" and num_steps:
        return Timing(t_end=timing.t_end, num_steps=num_steps, t_start=t_start)
    return timing


perturbations = st.builds(
    DensityPerturbation,
    amplitude=st.floats(-0.3, 0.3),
    mode=st.integers(1, 10),
    axis=st.integers(0, 2),
    phase=st.floats(-10.0, 10.0),
)

temperature_perturbations = st.builds(
    TemperaturePerturbation,
    amplitude=st.floats(-0.3, 0.3),
    mode=st.integers(1, 10),
    axis=st.integers(0, 2),
    phase=st.floats(-10.0, 10.0),
)


@st.composite
def loading_regions(draw, lower, upper):
    """Return a region with a thickness along every axis of the box from lower to upper."""
    parts = [
        (draw(st.floats(0.0, 0.4)), draw(st.floats(0.6, 1.0)))
        for _ in range(len(lower))
    ]
    box = list(zip(lower, upper, parts, strict=True))
    return LoadingRegion(
        lower_bound=[lo + a * (hi - lo) for lo, hi, (a, _) in box],
        upper_bound=[lo + b * (hi - lo) for lo, hi, (_, b) in box],
    )


@st.composite
def loadings(draw, ndim=3, box=None):
    lower, upper = box or ((0.0,) * ndim, (1.0,) * ndim)
    quiet = draw(st.booleans())
    return InitialLoading(
        drift=draw(st.lists(st.floats(-1e8, 1e8), max_size=3)),
        temperatures=draw(
            st.one_of(
                st.none(),
                st.lists(st.one_of(st.just(0.0), TEMPERATURES), min_size=3, max_size=3),
            )
        ),
        quiet=quiet,
        velocity_bases=draw(
            st.one_of(st.none(), st.lists(st.integers(2, 50), min_size=3, max_size=3))
        )
        if quiet
        else None,
        perturbations=draw(
            st.lists(perturbations.filter(lambda p: p.axis < ndim), max_size=3)
        ),
        temperature_perturbations=draw(
            st.lists(
                temperature_perturbations.filter(lambda p: p.axis < ndim), max_size=3
            )
        ),
        jitter=draw(st.one_of(st.just(0.0), st.floats(0.0, 0.5))),
        region=draw(st.one_of(st.none(), loading_regions(lower, upper))),
    )


faces = st.sampled_from([None, *(bc for bc in ParticleBC if bc is not ParticleBC.AXIS)])


@st.composite
def own_particle_bcs(draw):
    """Return a species' own conditions: some faces set, the others left to the run."""
    ndim = draw(st.integers(1, 3))
    axes = [(draw(faces), draw(faces)) for _ in range(ndim)]
    if all(face is None for pair in axes for face in pair):
        axes[0] = (ParticleBC.KILL, None)
    return ParticleBCs(*axes)


@st.composite
def species(draw, ndim=3, name=None, own_bcs=True, box=None):
    common = {
        "number_density": draw(NONNEGATIVE),
        "temperature": draw(st.one_of(st.just(0.0), TEMPERATURES)),
        "weight": draw(st.one_of(st.none(), POSITIVE)),
        "particles_per_cell": draw(st.one_of(st.none(), st.integers(1, 10**6))),
        "loading": draw(st.one_of(st.none(), loadings(ndim, box))),
        "particle_bcs": draw(st.one_of(st.none(), own_particle_bcs()))
        if own_bcs
        else None,
    }
    if draw(st.booleans()):
        particle = draw(st.sampled_from(PARTICLES))
        extra = draw(
            st.sampled_from(
                [{}, {"mass": draw(POSITIVE)}, {"charge_number": draw(SIGNED)}]
            )
        )
        return Species(particle, name=name or particle, **extra, **common)
    return Species(
        name=name or draw(st.text("abcdefgh", min_size=1, max_size=8)),
        mass=draw(POSITIVE),
        charge_number=draw(SIGNED),
        **common,
    )


@st.composite
def regions(draw):
    ndim = draw(st.integers(1, 3))
    if draw(st.booleans()):
        return LoadingRegion()
    lower = draw(st.lists(st.floats(-1e3, 1e3), min_size=ndim, max_size=ndim))
    lengths = draw(st.lists(st.floats(0.0, 1e3), min_size=ndim, max_size=ndim))
    upper = [lo + length for lo, length in zip(lower, lengths, strict=True)]
    return LoadingRegion(lower_bound=lower, upper_bound=upper)


constant_faces = st.one_of(
    st.floats(-1e6, 1e6).map(Dirichlet), st.floats(-1e6, 1e6).map(Neumann)
)


@st.composite
def boundaries(draw, ndim=None):
    """Return field and particle conditions on ``ndim`` axes, periodic on the same axes."""
    ndim = draw(st.integers(1, 3)) if ndim is None else ndim
    field_axes, particle_axes = [], []
    for _ in range(ndim):
        if draw(st.booleans()):
            field_axes.append(Periodic())
            particle_axes.append(ParticleBC.PERIODIC)
        else:
            field_axes.append((draw(constant_faces), draw(constant_faces)))
            walls = st.sampled_from(
                [ParticleBC.KILL, ParticleBC.REFLECT, ParticleBC.REINJECT]
            )
            particle_axes.append((draw(walls), draw(walls)))
    return FieldBCs(*field_axes), ParticleBCs(*particle_axes)


#: product names as a code might use them
product_names = st.text("abcdefgh_", min_size=1, max_size=8)


@st.composite
def outputs(draw):
    products = draw(
        st.one_of(st.none(), st.lists(product_names, max_size=4, unique=True))
    )
    intervals = {}
    if products:
        for product in draw(
            st.lists(st.sampled_from(products), max_size=len(products), unique=True)
        ):
            intervals[product] = draw(st.integers(1, 10**9))
    return Output(
        path=draw(st.one_of(st.none(), st.text("abc/_", min_size=1, max_size=8))),
        every=draw(st.integers(1, 10**9)),
        products=products,
        product_every=intervals,
    )


def vector_fields(cls):
    """Return fields of ``cls``: of numbers and expressions of x, or the file of a map."""
    expressions = SIGNED.map(lambda v: SpaceFunction(f"{v!r} * x + t", unit=cls.unit))
    component = st.one_of(SIGNED, expressions)
    return st.one_of(
        st.builds(cls, x=component, y=component, z=component),
        st.builds(cls, file=st.text("abc./", min_size=1, max_size=9)),
    )


external_fields = st.one_of(
    st.builds(ExternalField, magnetic=vector_fields(MagneticField)),
    st.builds(ExternalField, electric=vector_fields(ElectricField)),
    st.builds(
        ExternalField,
        magnetic=vector_fields(MagneticField),
        electric=vector_fields(ElectricField),
    ),
)


@st.composite
def background_gases(draw, name=None):
    """Return a gas given by its pressure, its density or both."""
    temperature = draw(st.floats(1e-25, 1e-15))
    amount = draw(st.one_of(st.just(0.0), st.floats(1e-10, 1e30)))
    given_ = draw(
        st.sampled_from(
            [
                {"pressure": amount},
                {"number_density": amount},
                {"pressure": amount * temperature, "number_density": amount},
            ]
        )
    )
    kind = draw(
        st.sampled_from(
            [{"particle": "Ar"}, {"particle": "He", "mass": 1e-26}, {"mass": 1e-26}]
        )
    )
    return BackgroundGas(
        name=name or draw(st.text("abcdefgh", min_size=1, max_size=8)),
        temperature=temperature,
        profile=draw(
            st.one_of(
                st.none(),
                NONNEGATIVE,
                POSITIVE.map(lambda v: SpaceFunction(f"{v!r} * x**2", unit="")),
            )
        ),
        drift=draw(st.lists(st.floats(-1e6, 1e6), min_size=3, max_size=3)),
        **given_,
        **kind,
    )


@st.composite
def collisions(draw, species, gas):
    """Return a collision of ``species`` with ``gas``."""
    sigma = st.floats(0.0, 1e-15)
    energy = sorted(
        draw(st.lists(st.floats(0.0, 1e5), min_size=2, max_size=4, unique=True))
    )
    table = CrossSectionTable(
        energy=energy, sigma=[draw(sigma) for _ in range(len(energy))]
    )
    return Collision(
        species,
        draw(st.sampled_from(COLLISION_TYPES)),
        gas,
        draw(st.one_of(sigma.map(CrossSectionTable), st.just(table))),
        threshold=draw(NONNEGATIVE),
        energy_loss=draw(POSITIVE),
        products=draw(st.sampled_from([{}, {"ion": species}])),
        energy_frame=draw(st.sampled_from(ENERGY_FRAMES)),
        sharing_energy=draw(st.one_of(st.none(), POSITIVE)),
    )


@st.composite
def sources(draw, domain, name, periodic=()):
    """Return a source of the species ``name`` in ``domain``, off its ``periodic`` axes."""
    drift = draw(st.lists(st.floats(-1e8, 1e8), max_size=3))
    common = {
        "species": name,
        "loading": draw(st.one_of(st.none(), st.just(InitialLoading(drift=drift)))),
    }
    walls = [axis for axis in domain.axes if axis not in periodic]
    if walls and draw(st.booleans()):
        face = f"{draw(st.sampled_from(walls))}/{draw(st.sampled_from(['min', 'max']))}"
        return SurfaceSource(face=face, flux=draw(NONNEGATIVE), **common)
    region = LoadingRegion()
    if draw(st.booleans()):
        middle = [
            lo + 0.5 * length
            for lo, length in zip(domain.lower_bound, domain.lengths, strict=True)
        ]
        if all(lo < m for lo, m in zip(domain.lower_bound, middle, strict=True)):
            region = LoadingRegion(lower_bound=domain.lower_bound, upper_bound=middle)
    return VolumeSource(rate_density=draw(NONNEGATIVE), region=region, **common)


def shapes(ndim=None):
    """Return the shapes of a domain with ``ndim`` axes, or of any."""
    x = st.floats(-1e6, 1e6)
    size = st.floats(1e-9, 1e6)
    angle = st.floats(1.0, 89.0)
    corner = st.tuples(x, x)
    solid = st.booleans()
    triples = {"midpoint": st.tuples(x, x, x), "inverted": solid}
    square = st.just([(0.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)])
    kinds = {
        1: [st.builds(Line, midpoint=st.tuples(x), side_lengths=st.tuples(size))],
        2: [
            st.builds(Circle, midpoint=corner, radius=size),
            st.builds(Rectangle, midpoint=corner, side_lengths=st.tuples(size, size)),
            st.builds(Triangle, vertices=square.map(lambda points: points[:3])),
            st.builds(Polygon, vertices=square),
            st.builds(
                Aperture2D, axis=st.sampled_from("xy"), position=x, vertices=square
            ),
            st.builds(
                EmitterTip,
                base=st.floats(-1e6, 0.0),
                apex=size,
                apex_radius=size,
                half_angle=angle,
                axis=st.sampled_from("xy"),
                position=x,
            ),
        ],
        3: [
            st.builds(Cuboid, side_lengths=st.tuples(size, size, size), **triples),
            st.builds(Sphere, radius=size, **triples),
            st.builds(
                Aperture3D,
                axis=st.sampled_from("xyz"),
                center_coords=corner,
                vertices=square.map(lambda points: points[:2]),
                lower_bound=st.just((0.0, 0.0, 0.0)),
                upper_bound=st.tuples(size, size, size),
            ),
            st.builds(
                EmitterTip,
                base=st.tuples(x, x, st.just(0.0)),
                apex=st.tuples(x, x, size),
                apex_radius=size,
                half_angle=angle,
            ),
        ],
    }
    return st.one_of(*(s for n in kinds if ndim in (None, n) for s in kinds[n]))


@st.composite
def case_objects(draw, name="object", ndim=None):
    """Return an object given by a shape or a file, with or without a potential."""
    volts = st.floats(-1e6, 1e6)
    return CaseObject(
        name,
        **draw(
            st.one_of(
                st.fixed_dictionaries({"shape": shapes(ndim)}),
                st.just({"file": "../a b/grid.stl"}),
            )
        ),
        material=draw(st.sampled_from([None, "Mo", "stainless steel"])),
        field_bc=draw(
            st.one_of(
                st.none(),
                volts,
                volts.map(lambda v: f"{v!r} * x"),
                st.builds(RF, amplitude=volts, frequency=st.floats(1.0, 1e10)),
            )
        ),
        particle_bc=draw(st.sampled_from(["kill", "reflect", "reinject"])),
    )


@st.composite
def circuits(draw):
    """Return a circuit with an area, with or without a capacitor and its bias."""
    capacitance = draw(st.one_of(st.none(), POSITIVE))
    bias = st.none() if capacitance is None else st.floats(-1e6, 1e6)
    return Circuit(
        capacitance=capacitance,
        resistance=draw(st.one_of(st.just(0.0), POSITIVE)),
        area=draw(POSITIVE),
        initial_bias=draw(st.one_of(st.none(), bias)),
    )


@st.composite
def electrodes(draw, name="electrode", **place):
    """Return an electrode on ``place``, with or without a circuit."""
    volts = st.floats(-1e6, 1e6)
    return Electrode(
        name,
        **(place or {"face": "x/min"}),
        voltage=draw(
            st.one_of(
                volts,
                st.builds(RF, amplitude=volts, frequency=st.floats(1.0, 1e10)),
            )
        ),
        circuit=draw(st.one_of(st.none(), circuits())),
    )


@st.composite
def cases(draw):
    domain = draw(domains())
    if draw(st.booleans()):  # a domain with nodes reads back as a UniformGrid
        counts = draw(
            st.lists(st.integers(2, 10**6), min_size=domain.ndim, max_size=domain.ndim)
        )
        domain = UniformGrid(**domain.to_dict(), num_gridpoints=counts)
    field_bcs, particle_bcs = draw(boundaries(domain.ndim))
    names = draw(
        st.lists(st.text("abcdefgh", min_size=1, max_size=6), max_size=3, unique=True)
    )
    periodic = [
        axis for axis in domain.axes if isinstance(field_bcs.pair(axis)[0], Periodic)
    ]
    objects = [draw(case_objects(name, domain.ndim)) for name in names[:2]]
    powered = []
    if objects and draw(st.booleans()):  # the first object is an electrode
        objects[0] = dataclasses.replace(objects[0], field_bc=None)
        powered = [draw(electrodes(object=objects[0].name))]
    return Case(
        domain=domain,
        electrodes=powered,
        sources=[draw(sources(domain, name, periodic)) for name in names[:2]],
        timing=draw(st.one_of(st.none(), timings())),
        species=[
            draw(
                species(
                    domain.ndim,
                    name,
                    own_bcs=False,
                    box=(domain.lower_bound, domain.upper_bound),
                )
            )
            for name in names
        ],
        field_bcs=draw(st.one_of(st.none(), st.just(field_bcs))),
        particle_bcs=draw(st.one_of(st.none(), st.just(particle_bcs))),
        external_field=draw(st.one_of(st.none(), external_fields)),
        backgrounds=[draw(background_gases(name)) for name in names[:2]],
        collisions=[draw(collisions(name, name)) for name in names[:2]],
        objects=objects,
        random=draw(
            st.one_of(
                st.none(),
                st.builds(
                    RandomParams,
                    seed=st.one_of(st.none(), st.integers(0, 2**63)),
                    generator=st.sampled_from(Generator),
                ),
            )
        ),
        output=draw(st.one_of(st.none(), outputs())),
    )


@SETTINGS
@given(background_gases())
def test_background_gas(gas):
    assert_file_roundtrip(gas)


@SETTINGS
@given(collisions("e", "Ar"))
def test_collision(collision):
    assert_file_roundtrip(collision)


@SETTINGS
@given(domains().flatmap(lambda domain: sources(domain, "e")), TEMPERATURES)
def test_source(source, temperature):
    assert_file_roundtrip(source)
    assert_file_roundtrip(dataclasses.replace(source, temperature=temperature))


@SETTINGS
@given(case_objects())
def test_case_object(item):
    assert_file_roundtrip(item)


@SETTINGS
@given(electrodes())
def test_electrode(item):
    assert_file_roundtrip(item)


@SETTINGS
@given(domains())
def test_domain(domain):
    assert_file_roundtrip(domain)


@SETTINGS
@given(domains(), st.data())
def test_uniform_grid(domain, data):
    counts = data.draw(
        st.lists(st.integers(2, 10**6), min_size=domain.ndim, max_size=domain.ndim)
    )
    grid = UniformGrid(**domain.to_dict(), num_gridpoints=counts)
    assert_file_roundtrip(grid)
    periodic = data.draw(
        st.lists(st.booleans(), min_size=domain.ndim, max_size=domain.ndim)
    )
    spacing = grid.node_spacing(periodic)
    assert all(h > 0.0 for h in spacing)
    # n nodes a spacing apart span the length on a bounded axis, one spacing more periodic
    for h, n, length, wraps in zip(
        spacing, grid.num_gridpoints, grid.lengths, periodic, strict=True
    ):
        assert (n if wraps else n - 1) * h == pytest.approx(length, rel=1e-12)


@SETTINGS
@given(timings())
def test_timing(timing):
    assert_file_roundtrip(timing)


@SETTINGS
@given(st.one_of(perturbations, temperature_perturbations))
def test_cosine_perturbation(perturbation):
    assert_file_roundtrip(perturbation)


@SETTINGS
@given(loadings())
def test_initial_loading(loading):
    assert_file_roundtrip(loading)


@SETTINGS
@given(regions())
def test_loading_region(region):
    assert_file_roundtrip(region)


@SETTINGS
@given(species())
def test_species(s):
    assert_file_roundtrip(s)


@SETTINGS
@given(
    st.builds(
        RandomParams,
        seed=st.one_of(st.none(), st.integers(0, 2**63)),
        generator=st.sampled_from(Generator),
    )
)
def test_random_params(random):
    assert_file_roundtrip(random)


@SETTINGS
@given(outputs())
def test_output(output):
    assert_file_roundtrip(output)


@SETTINGS
@given(boundaries())
def test_boundaries(bcs):
    for group in bcs:
        assert_file_roundtrip(group)


@SETTINGS
@given(cases())
def test_case(case):
    assert_file_roundtrip(case)
