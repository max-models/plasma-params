"""The box of a run: `Domain`."""

from dataclasses import dataclass

import pytest

from plasma_params import Domain
from plasma_params.testing import assert_roundtrip


def test_bounds_per_axis_from_scalars_and_strings():
    domain = Domain(ndim=2, upper_bound=["5 cm", "2 cm"])
    assert domain.lower_bound == (0.0, 0.0)
    assert domain.upper_bound == (0.05, 0.02)
    assert domain.lengths == pytest.approx((0.05, 0.02))
    assert domain.volume == pytest.approx(1e-3)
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
        ({"coordinates": "cylindrical", "lower_bound": -1.0}, "r >= 0"),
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
