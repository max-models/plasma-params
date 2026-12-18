"""Tests for the boundary-condition classes."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest

from plasma_params import (
    FaceProfile,
    FieldBCs,
    FieldBoundaryCondition,
    ParticleBCs,
    ParticleBoundaryCondition,
    SymbolicSpaceFunction,
)


def test_symbolic_function_number_expression_and_quantity() -> None:
    assert SymbolicSpaceFunction("5", "V").evaluate() == pytest.approx(5.0)
    assert SymbolicSpaceFunction(5 * u.kV).evaluate() == pytest.approx(5000.0)
    assert SymbolicSpaceFunction("2 * x", "V").evaluate(x=3.0) == pytest.approx(6.0)
    assert not SymbolicSpaceFunction("2 * x", "V").is_time_dependent
    assert SymbolicSpaceFunction("3").evaluate() == 3.0  # no unit: taken as given


def test_symbolic_function_time_dependence_and_variable_units() -> None:
    rf = SymbolicSpaceFunction("450 * sin(2 * pi * 1e6 * t)", "V")
    assert rf.is_time_dependent
    assert rf.evaluate(t=0.25e-6) == pytest.approx(450.0)
    # y given in mm: the expression sees millimetres, the call passes metres
    ramp = SymbolicSpaceFunction("y", "V", variables={"y": {"unit": "mm"}})
    assert ramp.evaluate(y=2e-3) == pytest.approx(2.0)


def test_symbolic_function_to_dict() -> None:
    assert SymbolicSpaceFunction("5", "V").to_dict() == {"value": "5 V"}
    func = SymbolicSpaceFunction("x", "V", variables={"x": {"unit": "mm"}}).to_dict()
    assert func == {
        "func": {"expression": "x", "unit": "V", "variables": {"x": {"unit": "mm"}}}
    }


def test_face_profile_rejects_bad_tables() -> None:
    with pytest.raises(ValueError, match="x, y or z"):
        FaceProfile("r", [0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="increasing"):
        FaceProfile("x", [0.0, 0.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="needs the y coordinate"):
        FaceProfile("y", [0.0, 1.0], [0.0, 1.0]).evaluate(x=np.array([0.5]))


def test_face_profile_round_trips_through_a_dict() -> None:
    profile = FaceProfile("y", [0.0, 1e-3], [0.0, -5.0], unit="kV")
    again = FaceProfile.from_dict(profile.to_dict()["profile"])
    np.testing.assert_allclose(again.points, profile.points)
    np.testing.assert_allclose(again.values, profile.values)
    assert again.unit == "kV"


def test_field_boundary_condition_factories() -> None:
    dirichlet = FieldBoundaryCondition.dirichlet(5 * u.kV)
    assert dirichlet.bc_type == "dirichlet"
    assert dirichlet.evaluate() == pytest.approx(5000.0)
    assert not dirichlet.is_time_dependent
    neumann = FieldBoundaryCondition.neumann(2.0)
    assert neumann.bc_type == "neumann"
    periodic = FieldBoundaryCondition.periodic()
    assert periodic.bc_type == "periodic"
    assert not periodic.is_time_dependent
    with pytest.raises(ValueError, match="no value"):
        periodic.value  # noqa: B018
    with pytest.raises(AssertionError):
        FieldBoundaryCondition("dirichlet")
    profile = FieldBoundaryCondition.profile("y", [0.0, 1.0], [0.0, 2.0], unit="V")
    assert profile.is_time_dependent
    assert profile.evaluate(y=np.array([0.5])) == pytest.approx([1.0])
    rf = FieldBoundaryCondition.dirichlet("sin(t)")
    assert rf.is_time_dependent


def test_field_bcs_factories_and_access() -> None:
    assert FieldBCs.periodic(2).ndim == 2
    grounded = FieldBCs.grounded(3)
    assert grounded.ndim == 3
    assert grounded.get_bc("z", "max").evaluate() == 0.0
    assert grounded.get_field_bc_type("y", "min") == "dirichlet"
    assert grounded.get_field_bc("x", "max").bc_type == "dirichlet"
    mixed = FieldBCs.uniform(
        1, FieldBoundaryCondition.dirichlet(1.0), FieldBoundaryCondition.neumann(0.0)
    )
    assert mixed.get_bc("x", "min").bc_type == "dirichlet"
    assert mixed.get_bc("x", "max").bc_type == "neumann"
    with pytest.raises(AssertionError):
        FieldBCs.periodic(1).get_bc("y", "min")


def test_field_bcs_construction_checks_axes() -> None:
    p = FieldBoundaryCondition.periodic()
    with pytest.raises(AssertionError):
        FieldBCs(p, p, y_lower=p)
    with pytest.raises(AssertionError):
        FieldBCs(p, p, z_lower=p, z_upper=p)
    with pytest.raises(AssertionError):
        FieldBCs(p, p, y_upper=p)


def test_field_bcs_dict_round_trip() -> None:
    bcs = FieldBCs(
        x_lower=FieldBoundaryCondition.dirichlet(0.0),
        x_upper=FieldBoundaryCondition.dirichlet(5 * u.kV),
        y_lower=FieldBoundaryCondition.periodic(),
        y_upper=FieldBoundaryCondition.periodic(),
    )
    params = bcs.to_dict()
    assert params["y"] == {"type": "periodic"}
    again = FieldBCs.from_dict(params)
    assert again.get_bc("x", "max").evaluate() == pytest.approx(5000.0)
    assert again.get_bc("y", "min").bc_type == "periodic"
    assert again.to_dict() == params


def test_field_bcs_from_dict_forms() -> None:
    bcs = FieldBCs.from_dict(
        {
            "x": {"type": "dirichlet", "min": "0 V", "max": "5 kV"},
            "y": {
                "type": "neumann",
                "min": {"value": 0.0},
                "max": {"func": {"expression": "t", "unit": "V/m"}},
            },
            "z": {
                "min": {
                    "type": "dirichlet",
                    "profile": {
                        "coordinate": "y",
                        "points": [0.0, 1.0],
                        "values": [0.0, 1.0],
                    },
                },
                "max": {"type": "neumann", "value": 1.0},
            },
        }
    )
    assert bcs.get_bc("x", "max").evaluate() == pytest.approx(5000.0)
    assert bcs.get_bc("y", "max").is_time_dependent
    assert bcs.get_bc("z", "min").bc_type == "dirichlet"
    assert bcs.get_bc("z", "max").bc_type == "neumann"
    # a side of another type survives the round trip
    again = FieldBCs.from_dict(bcs.to_dict())
    assert again.get_bc("z", "max").bc_type == "neumann"


def test_field_bcs_from_dict_errors() -> None:
    with pytest.raises(ValueError, match="needs a type"):
        FieldBCs.from_dict({"x": {"min": {"value": 0.0}, "max": {"value": 1.0}}})
    with pytest.raises(NotImplementedError):
        FieldBCs.from_dict({"x": {"type": "robin"}})
    with pytest.raises(ValueError, match="must be dirichlet or neumann"):
        FieldBCs.from_dict(
            {"x": {"type": "dirichlet", "min": {"value": 0.0, "type": "x"}, "max": 0}}
        )
    with pytest.raises(ValueError, match="with its unit"):
        FieldBCs.from_dict(
            {"x": {"type": "dirichlet", "min": {"value": 1.0, "unit": "V"}, "max": 0}}
        )
    with pytest.raises(ValueError, match="value or func"):
        FieldBCs.from_dict({"x": {"type": "dirichlet", "min": {}, "max": 0}})


def test_particle_bcs() -> None:
    assert ParticleBoundaryCondition("kill").bc_type == "kill"
    absorbing = ParticleBCs.absorbing(2)
    assert absorbing.ndim == 2
    assert absorbing.get_bc("y", "max").bc_type == "kill"
    mixed = ParticleBCs.uniform(2, "reflect", "periodic")
    assert mixed.get_bc("x", "min").bc_type == "reflect"
    assert mixed.get_bc("x", "max").bc_type == "periodic"
    assert ParticleBCs.periodic(1).to_dict() == {
        "x": {"min": "periodic", "max": "periodic"}
    }
    again = ParticleBCs.from_dict(mixed.to_dict())
    assert again.to_dict() == mixed.to_dict()
    with pytest.raises(AssertionError):
        ParticleBCs.periodic(1).get_bc("y", "min")
    p = ParticleBoundaryCondition("kill")
    with pytest.raises(AssertionError):
        ParticleBCs(p, p, y_upper=p)
    with pytest.raises(AssertionError):
        ParticleBCs(p, p, z_lower=p, z_upper=p)
    with pytest.raises(AssertionError):
        ParticleBCs(p, p, y_lower=p, y_upper=p, z_lower=p)
    assert ParticleBCs(p, p, y_lower=p, y_upper=p, z_lower=p, z_upper=p).ndim == 3


def test_package_exports_load_lazily() -> None:
    import plasma_params

    with pytest.raises(AttributeError, match="no attribute"):
        plasma_params.NotAClass  # noqa: B018
    assert plasma_params.__version__
