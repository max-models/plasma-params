"""Tests for the tabulated face condition, `FaceProfile`."""

from __future__ import annotations

import numpy as np
import pytest

from plasma_params import FaceProfile, FieldBCs, FieldBoundaryCondition


def test_profile_interpolates_along_its_coordinate() -> None:
    profile = FaceProfile("y", [0.0, 1.0e-3, 2.0e-3], [0.0, -2.0, -6.0], unit="kV")
    y = np.array([[0.0, 0.5e-3], [1.5e-3, 5.0e-3]])
    value = profile.evaluate(x=np.zeros_like(y), y=y, t=1.0)
    # linear between the points, the end value beyond them, in volts
    np.testing.assert_allclose(value, [[0.0, -1000.0], [-4000.0, -6000.0]])
    assert profile.is_time_dependent


def test_profile_update_replaces_the_values() -> None:
    profile = FaceProfile("y", [0.0, 1.0], [0.0, 0.0])
    profile.update([1.0, 3.0])
    np.testing.assert_allclose(profile.evaluate(y=np.array([0.5])), [2.0])
    with pytest.raises(ValueError, match="2 points needs as many values"):
        profile.update([1.0, 2.0, 3.0])


def test_profile_needs_a_valid_table() -> None:
    with pytest.raises(ValueError, match="x, y or z"):
        FaceProfile("r", [0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="increasing"):
        FaceProfile("y", [1.0, 0.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="needs the y coordinate"):
        FaceProfile("y", [0.0, 1.0], [0.0, 1.0]).evaluate(x=np.zeros(2))


def test_profile_round_trips_through_the_configuration_form() -> None:
    face = FieldBoundaryCondition.profile("y", [0.0, 1.0e-3], [0.0, -50.0])
    bcs = FieldBCs(
        x_lower=FieldBoundaryCondition.neumann(0.0),
        x_upper=face,
        y_lower=FieldBoundaryCondition.periodic(),
        y_upper=FieldBoundaryCondition.periodic(),
    )
    params = bcs.to_dict()
    assert params["x"]["max"] == {
        "type": "dirichlet",
        "profile": {
            "coordinate": "y",
            "points": [0.0, 1.0e-3],
            "values": [0.0, -50.0],
            "unit": "V",
        },
    }
    read = FieldBCs.from_dict(params).get_bc(dir="x", side="max")
    assert read.bc_type == "dirichlet"
    assert isinstance(read.value, FaceProfile)
    np.testing.assert_allclose(read.evaluate(x=0.0, y=0.5e-3), -25.0)
