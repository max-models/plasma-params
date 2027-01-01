"""The box of a run: `Domain`, and a uniform grid on it: `UniformGrid`."""

import math
from dataclasses import dataclass

import pytest

from plasma_params import Dirichlet, Domain, FieldBCs, Periodic, UniformGrid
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


def test_a_uniform_grid_spaces_its_nodes_by_the_periodic_axes():
    grid = UniformGrid(ndim=2, upper_bound=["5 cm", "2 cm"], num_gridpoints=[11, 41])
    assert isinstance(grid, Domain)
    assert grid.num_gridpoints == (11, 41)
    # anisotropic cells; all bounded by default
    assert grid.num_cells() == (10, 40)
    assert grid.node_spacing() == pytest.approx((0.005, 0.0005))
    walls = FieldBCs(x=Dirichlet(0.0), y=Periodic())
    assert grid.periodic_flags(walls) == (False, True)
    assert grid.num_cells(walls) == (10, 41)
    assert grid.node_spacing(walls) == pytest.approx((0.005, 0.02 / 41))
    assert grid.node_spacing([True, False]) == pytest.approx((0.05 / 11, 0.0005))
    assert_roundtrip(grid)
    assert UniformGrid.from_dict(grid.to_dict()) == grid


def test_a_scalar_node_count_applies_to_every_axis():
    grid = UniformGrid(ndim=3, lower_bound=-1.0, num_gridpoints=5)
    assert grid.num_gridpoints == (5, 5, 5)
    assert grid.node_spacing(
        FieldBCs(x=Periodic(), y=Periodic(), z=Periodic())
    ) == pytest.approx((0.4, 0.4, 0.4))


@pytest.mark.parametrize(
    ("counts", "match"),
    [
        (1, "at least 2"),
        ([2, 1], "at least 2"),
        ([4.5, 3], "integers"),
        (True, "integers"),
        ([3, 3, 3], "needs 2 values"),
    ],
)
def test_a_uniform_grid_refuses_degenerate_or_mismatched_counts(counts, match):
    with pytest.raises(ValueError, match=match):
        UniformGrid(ndim=2, num_gridpoints=counts)


def test_periodic_flags_must_match_the_axes():
    grid = UniformGrid(ndim=2)
    with pytest.raises(ValueError, match="2 axes, the periodic flags 1"):
        grid.node_spacing(FieldBCs(x=Periodic()))
    with pytest.raises(ValueError, match="2 axes, the periodic flags 3"):
        grid.num_cells([True, True, False])


def test_field_conditions_name_their_periodic_axes():
    walls = FieldBCs(x=(Dirichlet(0.0), Dirichlet("1 kV")), y=Periodic(), z=Periodic())
    assert walls.periodic_axes == (False, True, True)
    assert FieldBCs(x=Dirichlet(0.0), y=Dirichlet(0.0)).periodic_axes == (False, False)
