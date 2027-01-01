"""One condition for every face of the box, and the conditions of the markers as classes."""

from __future__ import annotations

import pytest

from plasma_params import (
    Absorbing,
    Axis,
    Case,
    Dirichlet,
    FieldBCs,
    Kill,
    ParticleBC,
    ParticleBCs,
    Periodic,
    Reflect,
    Reinject,
)
from plasma_params.schema import validation_errors


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("periodic", [Periodic(), "periodic"])
def test_one_condition_holds_on_every_face(ndim, periodic):
    assert FieldBCs.for_box(periodic, ndim) == FieldBCs(*[Periodic()] * ndim)
    particles = ParticleBCs.for_box(periodic, ndim)
    assert particles == ParticleBCs(*["periodic"] * ndim)
    assert particles.ndim == ndim
    ground = FieldBCs.for_box(Dirichlet(0.0), ndim)
    assert ground == FieldBCs(*[(Dirichlet(0.0), Dirichlet(0.0))] * ndim)


@pytest.mark.parametrize("cls", [FieldBCs, ParticleBCs])
def test_conditions_per_axis_stay_as_they_are(cls):
    given = cls(x=Periodic())
    assert cls.for_box(given, 1) is given
    assert cls.for_box(given.to_dict(), 1) == given
    assert cls.for_box(None, 1) is None


def test_the_classes_of_the_markers_are_their_names():
    for condition, name in [
        (Kill(), "kill"),
        (Reflect(), "reflect"),
        (Reinject(), "reinject"),
        (Periodic(), "periodic"),
    ]:
        assert ParticleBCs(x=condition) == ParticleBCs(x=name)
        assert ParticleBCs(x=condition).get_bc("x", "max") is ParticleBC(name)
    bcs = ParticleBCs(x=(Axis(), Kill()), y=(None, Reflect()))
    assert bcs == ParticleBCs(x=("axis", "kill"), y=(None, "reflect"))


def test_a_field_condition_without_a_value_has_a_name():
    assert FieldBCs(x="absorbing", y="periodic") == FieldBCs(Absorbing(), Periodic())
    assert FieldBCs(x=("axis", Dirichlet(0.0))).radial_axis == 0


@pytest.mark.parametrize(
    ("make", "error", "match"),
    [
        (lambda: FieldBCs.for_box("dirichlet", 2), ValueError, "with its value"),
        (lambda: FieldBCs.for_box(Kill(), 1), TypeError, "a field condition at x"),
        (lambda: FieldBCs.for_box(ParticleBCs(x="kill"), 1), TypeError, "one cond"),
        (
            lambda: FieldBCs.for_box((Dirichlet(0.0), Dirichlet(1.0)), 2),
            TypeError,
            "x=",
        ),
        (lambda: FieldBCs.for_box(Axis(), 2), ValueError, "only on the lower face"),
        (lambda: ParticleBCs.for_box(Axis(), 2), ValueError, "only on the lower face"),
        (lambda: ParticleBCs.for_box(Absorbing(), 1), ValueError, r"is Kill\(\)"),
        (lambda: ParticleBCs.for_box("absorb", 1), ValueError, "unknown particle"),
        (
            lambda: ParticleBCs.for_box(Dirichlet(0.0), 1),
            ValueError,
            "unknown particle",
        ),
    ],
)
def test_what_cannot_be_on_every_face_is_refused(make, error, match):
    with pytest.raises(error, match=match):
        make()


def test_a_case_takes_one_condition(tmp_path):
    data = {
        "domain": {"ndim": 2, "num_gridpoints": 8, "upper_bound": "1 mm"},
        "field_bcs": "periodic",
        "particle_bcs": "periodic",
    }
    assert validation_errors(data, Case) == []
    case = Case.from_dict(data)
    same = Case(domain=data["domain"], field_bcs=Periodic(), particle_bcs=Periodic())
    assert case == same
    assert case.particle_bcs == ParticleBCs(Periodic(), Periodic())
    assert Case.from_dict(case.to_dict()) == case
    path = tmp_path / "case.yaml"
    path.write_text(
        "domain: {ndim: 2, num_gridpoints: 8, upper_bound: 1 mm}\n"
        "field_bcs: periodic\nparticle_bcs: periodic\n"
    )
    assert Case.from_file(path) == case


def test_a_normalized_case_takes_one_condition():
    data = {
        "normalization": {"number_density": "1e18 m^-3", "temperature": "2 eV"},
        "domain": {"ndim": 1, "upper_bound": 10},
        "field_bcs": "periodic",
        "particle_bcs": "periodic",
    }
    assert validation_errors(data, Case) == []
    assert Case.from_dict(data).field_bcs == FieldBCs(Periodic())


@pytest.mark.parametrize("name", ["axis", "grounded", "dirichlet"])
def test_a_file_with_another_name_is_refused(name):
    data = {"domain": {"ndim": 1, "upper_bound": 1}, "field_bcs": name}
    assert validation_errors(data, Case)
    with pytest.raises(ValueError, match="field boundary"):
        Case.from_dict(data)


def test_a_periodic_field_needs_periodic_markers():
    domain = {"ndim": 1, "upper_bound": 1}
    with pytest.raises(ValueError, match="the field is periodic, the particles are"):
        Case(domain=domain, field_bcs=Periodic(), particle_bcs=Kill())
