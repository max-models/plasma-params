"""The configuration-file form of the boundary conditions and its errors."""

import astropy.units as u
import numpy as np
import pytest

from plasma_params import (
    Dirichlet,
    FaceProfile,
    FieldBCs,
    Neumann,
    ParticleBC,
    ParticleBCs,
    Periodic,
    SymbolicSpaceFunction,
)


def test_field_roundtrip_with_mixed_sides_and_periodic_axis():
    bcs = FieldBCs(
        x=(Neumann(), Dirichlet("450 * sin(2 * pi * 13.56e6 * t)", unit="V")),
        y=Periodic(),
    )
    again = FieldBCs.from_dict(bcs.to_dict())
    assert again.to_dict() == bcs.to_dict()
    assert again.get_bc("x", "max").is_time_dependent
    assert not again.get_bc("x", "min").is_time_dependent


def test_from_dict_reads_values_profiles_and_functions():
    bcs = FieldBCs.from_dict(
        {
            "x": {"type": "dirichlet", "min": "0 V", "max": {"value": 5 * u.kV}},
            "y": {
                "type": "neumann",
                "min": {
                    "func": {"expression": "x", "unit": "V/m", "length_unit": "mm"}
                },
                "max": {
                    "profile": {
                        "coordinate": "x",
                        "points": [0.0, 1.0],
                        "values": [0.0, 2.0],
                        "unit": "V/m",
                    }
                },
            },
        }
    )
    assert bcs.get_bc("y", "min").evaluate(x=2.0) == pytest.approx(2000.0)
    assert isinstance(bcs.get_bc("y", "max").value, FaceProfile)
    assert bcs.ndim == 2


def test_from_dict_errors():
    with pytest.raises(ValueError, match="needs a type"):
        FieldBCs.from_dict({"x": {"min": 0, "max": 1}})
    with pytest.raises(NotImplementedError):
        FieldBCs.from_dict({"x": {"type": "robin", "min": 0, "max": 1}})
    with pytest.raises(ValueError, match="dirichlet or neumann"):
        FieldBCs.from_dict(
            {"x": {"type": "dirichlet", "min": {"type": "periodic"}, "max": 0}}
        )
    with pytest.raises(ValueError, match="with its unit"):
        FieldBCs.from_dict(
            {"x": {"type": "dirichlet", "min": {"value": 1, "unit": "V"}, "max": 0}}
        )
    with pytest.raises(ValueError, match="value or func"):
        FieldBCs.from_dict({"x": {"type": "dirichlet", "min": {}, "max": 0}})


def test_helpers_and_lookups():
    assert FieldBCs.grounded(2).get_bc("y", "min").evaluate(x=0.0) == 0.0
    assert "Dirichlet" in repr(Dirichlet(1.0)) and repr(Periodic()) == "Periodic()"
    with pytest.raises(ValueError, match="no value"):
        _ = Periodic().value
    bcs = FieldBCs.periodic(1)
    with pytest.raises(ValueError, match="no boundary conditions along"):
        bcs.get_bc("y", "min")
    with pytest.raises(ValueError, match="'min' or 'max'"):
        bcs.get_bc("x", "left")
    with pytest.raises(ValueError, match="z condition needs"):
        FieldBCs(x=Periodic(), z=Periodic())
    with pytest.raises(ValueError, match="pair"):
        FieldBCs(x=(Periodic(), Periodic(), Periodic()))
    changed = bcs.with_face("x", "min", Periodic())
    assert changed.axes == ("x",) and "x=" in repr(changed)


def test_particle_bcs():
    bcs = ParticleBCs(x=("reflect", ParticleBC.KILL), y=ParticleBC.PERIODIC)
    assert bcs.get_bc("x", "min") is ParticleBC.REFLECT
    assert bcs.get_bc("x", "min").bc_type == "reflect"
    assert ParticleBCs.from_dict(bcs.to_dict()).to_dict() == bcs.to_dict()
    assert ParticleBCs.absorbing(2).get_bc("y", "max") is ParticleBC.KILL
    with pytest.raises(ValueError, match="unknown particle boundary"):
        ParticleBCs(x="bounce")


def test_symbolic_function_array_and_quantity():
    f = SymbolicSpaceFunction(5 * u.kV)
    assert f.evaluate() == pytest.approx(5000.0)
    g = SymbolicSpaceFunction("x**2", unit="V")
    assert np.allclose(g.evaluate(x=np.array([1.0, 2.0])), [1.0, 4.0])
    assert g.to_dict() == {"func": {"expression": "x**2", "unit": "V"}}
