"""Tests of the shapes of the objects of a case."""

import dataclasses

import pytest

from plasma_params import Capabilities, Case, CaseObject, Domain, Normalization
from plasma_params.schema import validation_errors
from plasma_params.shapes import (
    SHAPE_TYPES,
    SHAPES,
    Aperture2D,
    Circle,
    EmitterTip,
    Line,
    Shape,
    Sphere,
)

SQUARE = [[0.0, 0.001], [0.001, 0.001], [0.001, 0.002], [0.0, 0.002]]
FORMS = {
    "line": {"midpoint": "5 mm", "side_lengths": "1 mm"},
    "rectangle": {"midpoint": ["5 mm", 0.005], "side_lengths": "[1, 2] mm"},
    "circle": {"midpoint": [0.005, 0.005], "radius": "1 mm"},
    "triangle": {"vertices": [["1 mm", "1 mm"], ["2 mm", "1 mm"], ["1 mm", "3 mm"]]},
    "polygon": {"vertices": SQUARE},
    "aperture2d": {"axis": "x", "position": "5 mm", "vertices": SQUARE},
    "cuboid": {"midpoint": [0.0, 0.0, 0.0], "side_lengths": [0.1, 0.1, 0.1]},
    "sphere": {"midpoint": [0.0, 0.0, 0.0], "radius": 0.01, "inverted": True},
    "aperture3d": {
        "axis": "z",
        "center_coords": ["5 mm", "5 mm"],
        "vertices": [[0.0, 0.001], [0.001, 0.002]],
        "lower_bound": [0.0, 0.0, 0.0],
        "upper_bound": [0.01, 0.01, 0.001],
    },
    "emitter_tip": {
        "base": "0 um",
        "apex": "150 um",
        "apex_radius": "15 um",
        "half_angle": "20 deg",
        "axis": "x",
        "position": "0 m",
    },
}


def case_of(shape, **groups):
    ndim = shape.ndim if isinstance(shape, Shape) else 2
    item = {"name": "a", "shape": shape, "field_bc": 0.0}
    return Case(domain=Domain(ndim=ndim, upper_bound="2 cm"), objects=[item], **groups)


def close(first, second):
    """Return whether two shapes agree up to the rounding of their numbers."""
    for entry in dataclasses.fields(first):
        a, b = (getattr(each, entry.name) for each in (first, second))
        if not isinstance(a, float | tuple):
            assert a == b
            continue
        flat = [a, b]
        while isinstance(flat[0], tuple) and isinstance(flat[0][0], tuple):
            flat = [sum(each, ()) for each in flat]
        assert flat[0] == pytest.approx(flat[1], rel=1e-12, abs=1e-18)


def test_there_is_a_form_of_every_shape():
    assert tuple(sorted(FORMS)) == tuple(sorted(SHAPE_TYPES))


@pytest.mark.parametrize("kind", SHAPE_TYPES)
def test_a_shape_reads_back_from_si_and_from_normalized_units(kind):
    given = {"type": kind, **FORMS[kind]}
    shape = Shape.from_dict(given)
    assert type(shape) is SHAPES[kind]
    assert Shape.from_dict(shape.to_dict()) == shape
    assert (
        validation_errors(given, Shape) == validation_errors(given, type(shape)) == []
    )
    normalization = Normalization(number_density="1e16 m^-3", temperature="2 eV")
    data = case_of(shape, normalization=normalization).to_dict()
    assert validation_errors(data) == []
    form = data["objects"][0]["shape"]
    texts = {"type", "axis", "half_angle", "inverted"}
    assert not any(isinstance(form[key], str) for key in set(form) - texts)
    close(Case.from_dict(data).objects[0].shape, shape)


def test_lengths_have_units():
    disk = Circle(midpoint=["5 mm", 0.005], radius="1 mm")
    assert disk == Circle(midpoint=(0.005, 0.005), radius=0.001)
    assert disk.to_dict() == {
        "type": "circle",
        "midpoint": ["0.005 m", "0.005 m"],
        "radius": "0.001 m",
    }
    assert Line(midpoint=1.0, side_lengths="1 cm").side_lengths == (0.01,)


def test_an_emitter_tip_is_in_two_or_three_dimensions():
    flat = Shape.from_dict({"type": "emitter_tip", **FORMS["emitter_tip"]})
    solid = EmitterTip(
        base=[0, 0, 0], apex=["1 mm", 0, 0], apex_radius="1 um", half_angle=20
    )
    assert (flat.ndim, solid.ndim) == (2, 3)
    assert solid.half_angle == 20.0
    assert Shape.from_dict(solid.to_dict()) == solid
    assert validation_errors(solid.to_dict(), Shape) == []


@pytest.mark.parametrize(
    ("kind", "change", "match"),
    [
        ("circle", {"radius": 0.0}, "circle: radius must be > 0"),
        ("circle", {"radius": "3 V"}, "circle: radius must be in units of m"),
        ("circle", {"radius": [1.0, 2.0]}, "circle: radius is one finite number"),
        ("circle", {"midpoint": [0.1]}, "circle: midpoint has 2 finite"),
        ("circle", {"midpoint": [0.1, float("nan")]}, "midpoint has 2 finite"),
        ("circle", {"size": 1.0}, r"unknown parameter\(s\) \['size'\]"),
        ("circle", {"type": "sphere"}, "midpoint has 3 finite"),
        ("circle", {"type": "Circle"}, "a shape has a type, one of"),
        ("rectangle", {"side_lengths": [1.0, 0.0]}, "side_lengths must be > 0"),
        ("triangle", {"vertices": SQUARE}, "vertices are 3 points"),
        ("triangle", {"vertices": [[0, 0], [1, 1], [3, 3]]}, "on one line"),
        ("polygon", {"vertices": SQUARE[:2]}, "at least 3 points"),
        ("polygon", {"vertices": [*SQUARE, SQUARE[0]]}, "first vertex is repeated"),
        ("polygon", {"vertices": [[0, 0], [1, 0], [2, 0]]}, "enclose no area"),
        ("aperture2d", {"axis": "z"}, r"axis is one of \['x', 'y'\]"),
        ("aperture2d", {"axis": 0}, "axis is one of"),
        ("aperture2d", {"vertices": [[0, 0], [1, 0], [2, 0]]}, "enclose no area"),
        ("sphere", {"inverted": "no"}, "inverted is true or false"),
        ("aperture3d", {"vertices": [[1, 1], [0, 1]]}, "rising coordinates"),
        ("aperture3d", {"upper_bound": [0.0, 1.0, 1.0]}, "must be above lower_bound"),
        ("emitter_tip", {"axis": None}, "both axis and position"),
        ("emitter_tip", {"apex": 0.0}, "base and apex must differ"),
        ("emitter_tip", {"half_angle": 90.0}, "half_angle must be < 90"),
    ],
)
def test_a_wrong_shape_is_refused_by_name(kind, change, match):
    given = {"type": kind, **FORMS[kind]} | change
    with pytest.raises(ValueError, match=match):
        Shape.from_dict(given)
    with pytest.raises(ValueError, match=f"object 'a': shape: .*{match}"):
        CaseObject("a", shape=given)
    data = case_of(Circle(midpoint=(0.0, 0.0), radius=1.0)).to_dict()
    data["objects"][0]["shape"] = given
    assert validation_errors(data)


def test_a_shape_lacks_nothing_and_is_of_its_class():
    with pytest.raises(
        ValueError, match=r"circle: missing parameter\(s\) \['radius'\]"
    ):
        Shape.from_dict({"type": "circle", "midpoint": [0.0, 0.0]})
    with pytest.raises(ValueError, match="a circle has type 'circle', got 'sphere'"):
        Circle.from_dict({"type": "sphere", **FORMS["sphere"]})


def test_a_shape_has_the_axes_of_the_domain():
    ball = Sphere(midpoint=(0.0, 0.0, 0.0), radius=0.01)
    with pytest.raises(
        ValueError, match=r"object 'a': a sphere in 3D, .* \['x', 'y'\]"
    ):
        Case(
            domain=Domain(ndim=2, upper_bound=1.0),
            objects=[CaseObject("a", shape=ball)],
        )


def test_replace_reaches_the_numbers_of_a_shape():
    case = case_of(Circle(midpoint=(0.01, 0.01), radius="1 mm"))
    assert (
        case.replace("objects.a.shape.radius", "2 mm").objects[0].shape.radius == 2e-3
    )


def test_a_code_names_the_shapes_it_has():
    case = case_of(Aperture2D(axis="y", position=0.0, vertices=SQUARE))
    assert Capabilities("all").problems(case) == []
    discs = Capabilities("discs", shapes=("circle",))
    assert discs.problems(case) == ["object 'a': the shape aperture2d"]
    with pytest.raises(ValueError, match="shapes: unknown"):
        Capabilities("no", shapes=("cone",))


def test_the_schema_check_reports_a_mistake_for_the_shape_of_that_type_only():
    data = case_of(Circle(midpoint=(0.0, 0.0), radius=1.0)).to_dict()
    data["objects"][0]["shape"]["radis"] = data["objects"][0]["shape"].pop("radius")
    problems = validation_errors(data)
    assert (
        len(problems) == 3
    )  # what is too much, what is missing, and that of the reader
    assert all("radi" in problem for problem in problems)
