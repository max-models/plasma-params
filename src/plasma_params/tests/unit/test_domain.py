"""The box of a run: `Domain`."""

import math
from dataclasses import dataclass

import pytest

from plasma_params import Domain
from plasma_params.testing import assert_roundtrip


def test_bounds_per_axis_from_scalars_and_strings():
    domain = Domain(ndim=2, upper_bound=["5 cm", "2 cm"])
    assert domain.lower_bound == (0.0, 0.0)
    assert domain.upper_bound == (0.05, 0.02)
    assert domain.lengths == pytest.approx((0.05, 0.02))
    assert domain.volume() == pytest.approx(1e-3)
    assert domain.axes == ("x", "y")
    assert domain.contains([0.01, 0.02]) and not domain.contains([0.06, 0.0])
    assert_roundtrip(domain)
    assert Domain(ndim=3, lower_bound=-1.0).lower_bound == (-1.0,) * 3


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"ndim": 4}, "1, 2 or 3"),
        ({"ndim": 1.5}, "integer"),
        ({"ndim": True}, "integer"),
        ({"ndim": 2, "upper_bound": [1.0]}, "needs 2 values"),
        ({"lower_bound": 1.0}, "must exceed"),
        ({"coordinates": "spherical"}, "coordinates are one of"),
    ],
)
def test_invalid_domains(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Domain(**kwargs)


def test_a_code_extends_the_domain_with_its_resolution():
    @dataclass
    class Grid(Domain):
        num_gridpoints: int = 64

    grid = Grid(ndim=2, upper_bound="1 mm", num_gridpoints=32)
    assert grid.upper_bound == (0.001, 0.001)
    assert grid.to_dict()["num_gridpoints"] == 32
    assert_roundtrip(grid)


def test_the_volume_of_a_cylindrical_domain():
    # picnic's (z, r): a hollow cylinder 2 m long between r = 1 m and r = 2 m
    domain = Domain(
        ndim=2,
        lower_bound=[0.0, 1.0],
        upper_bound=[2.0, 2.0],
        coordinates="cylindrical",
    )
    assert domain.volume(radial_axis=1) == pytest.approx(math.pi * 3.0 * 2.0)
    one_d = Domain(ndim=1, upper_bound=0.5, coordinates="cylindrical")
    assert one_d.volume(radial_axis=0) == pytest.approx(math.pi * 0.25)


@pytest.mark.parametrize(
    ("radial_axis", "match"),
    [(None, "needs radial_axis"), (2, "one of 0..1"), (True, "one of 0..1")],
)
def test_a_cylindrical_volume_needs_the_radial_axis(radial_axis, match):
    domain = Domain(ndim=2, upper_bound=1.0, coordinates="cylindrical")
    with pytest.raises(ValueError, match=match):
        domain.volume(radial_axis=radial_axis)


def test_a_radius_is_not_negative():
    domain = Domain(ndim=1, lower_bound=-1.0, coordinates="cylindrical")
    with pytest.raises(ValueError, match="a radius is >= 0"):
        domain.volume(radial_axis=0)
