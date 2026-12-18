"""The boundary conditions: values, per-axis arguments, checks and the file form."""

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
from plasma_params.boundary import boundary_value
from plasma_params.testing import assert_roundtrip


def test_one_condition_covers_both_faces_and_a_pair_differs():
    bcs = FieldBCs(x=(Neumann(), Dirichlet(-1 * u.kV)), y=Periodic())
    assert bcs.ndim == 2 and bcs.axes == ("x", "y")
    assert bcs.get_bc("x", "min").bc_type == "neumann"
    assert bcs.get_bc("x", "max").value == -1000.0
    assert bcs.get_bc("y", "max").bc_type == "periodic"
    assert bcs == FieldBCs(x=[Neumann(0.0), Dirichlet("-1 kV")], y=Periodic())
    assert_roundtrip(bcs)


def test_values_are_stored_in_the_unit_of_the_condition():
    assert Dirichlet("5 kV").value == 5000.0
    assert Dirichlet("5").value == 5.0
    assert Neumann(2 * u.kV / u.m).value == 2000.0
    assert Dirichlet(3).evaluate(x=np.zeros(4)) == 3.0
    with pytest.raises(ValueError, match="in units of V"):
        Dirichlet(5 * u.m)
    with pytest.raises(TypeError, match="a boundary value is"):
        Dirichlet(True)
    with pytest.raises(TypeError, match="a boundary value is"):
        Dirichlet([1.0, 2.0])


def test_expressions_keep_their_unit_and_length_unit():
    wave = Dirichlet("cos((y / 20) * 2 * pi) + 9", unit="kV", length_unit="mm")
    assert wave.evaluate(y=np.array(0.010)) == pytest.approx(8000.0)
    assert not wave.is_time_dependent
    rf = Dirichlet("450 * sin(2 * pi * 13.56e6 * t)")
    assert rf.is_time_dependent
    assert rf.evaluate(t=1.0 / (4 * 13.56e6)) == pytest.approx(450.0)
    assert rf.to_dict() == {
        "func": {"expression": "450 * sin(2 * pi * 13.56e6 * t)", "unit": "V"}
    }
    assert_roundtrip(wave)


def test_an_expression_needs_its_coordinates_and_known_symbols():
    f = SymbolicSpaceFunction("x**2 + y", unit="V")
    assert np.allclose(f.evaluate(x=np.array([1.0, 2.0]), y=1.0), [2.0, 5.0])
    with pytest.raises(ValueError, match=r"needs the coordinate\(s\) \['y'\]"):
        f.evaluate(x=1.0)
    with pytest.raises(ValueError, match=r"uses \['a'\]"):
        SymbolicSpaceFunction("a * x")
    assert f == SymbolicSpaceFunction("x**2 + y", unit="V")
    assert f != SymbolicSpaceFunction("x**2 + y", unit="kV")
    assert f != "x**2 + y"
    assert hash(f) == hash(SymbolicSpaceFunction("x**2 + y", unit="V"))
    assert "length_unit='m'" in repr(f)
    with pytest.raises(ValueError, match="a func has an expression"):
        SymbolicSpaceFunction.from_dict({"unit": "V"})


def test_the_value_forms_of_a_mapping():
    assert boundary_value({"value": "2 kV"}, "V") == 2000.0
    func = boundary_value({"func": {"expression": "x", "length_unit": "mm"}}, "V/m")
    assert isinstance(func, SymbolicSpaceFunction) and func.unit == "V/m"
    assert func.evaluate(x=2.0) == pytest.approx(2000.0)
    with pytest.raises(ValueError, match="one of value, func or profile"):
        boundary_value({"value": 1, "func": {}}, "V")


def test_a_periodic_face_needs_a_periodic_partner_and_has_no_value():
    with pytest.raises(ValueError, match="periodic on both faces"):
        FieldBCs(x=(Periodic(), Dirichlet()))
    with pytest.raises(TypeError, match="Dirichlet, Neumann or Periodic"):
        FieldBCs(x="dirichlet")
    with pytest.raises(ValueError, match="needs a y"):
        FieldBCs(x=Dirichlet(), z=Dirichlet())
    with pytest.raises(ValueError, match="pair"):
        FieldBCs(x=(Periodic(), Periodic(), Periodic()))
    with pytest.raises(ValueError, match="no value"):
        Periodic().evaluate(x=0.0)
    assert not Periodic().is_time_dependent
    assert repr(Periodic()) == "Periodic()"


def test_helpers_lookups_and_with_face():
    bcs = FieldBCs.grounded(2)
    assert bcs.get_bc("y", "min").evaluate(x=0.0) == 0.0
    driven = bcs.with_face("y", "max", Dirichlet(5.0))
    assert driven.get_bc("y", "max").value == 5.0
    assert bcs.get_bc("y", "max").value == 0.0
    assert "x=" in repr(driven) and "Dirichlet(5.0)" in repr(driven)
    periodic = FieldBCs.periodic(1)
    with pytest.raises(ValueError, match="no boundary conditions along"):
        periodic.get_bc("y", "min")
    with pytest.raises(ValueError, match="no boundary conditions along"):
        periodic.get_bc("w", "min")
    with pytest.raises(ValueError, match="'min' or 'max'"):
        periodic.get_bc("x", "left")
    assert not bcs.is_time_dependent
    assert driven.with_face("x", "min", Dirichlet("t")).is_time_dependent


def test_field_file_form_with_mixed_faces_values_and_profiles():
    params = {
        "x": {"type": "dirichlet", "min": "0 V", "max": {"value": 5 * u.kV}},
        "y": {
            "min": {
                "type": "neumann",
                "func": {"expression": "x", "length_unit": "mm"},
            },
            "max": {
                "type": "neumann",
                "profile": {
                    "coordinate": "x",
                    "points": [0.0, 1.0],
                    "values": [0.0, 2.0],
                },
            },
        },
        "z": {"type": "periodic"},
    }
    bcs = FieldBCs.from_dict(params)
    assert bcs.get_bc("x", "max").value == 5000.0
    assert bcs.get_bc("y", "min").evaluate(x=2.0) == pytest.approx(2000.0)
    profile = bcs.get_bc("y", "max").value
    assert isinstance(profile, FaceProfile) and profile.unit == "V/m"
    assert_roundtrip(bcs)
    mixed = FieldBCs(x=(Neumann(), Dirichlet(1.0)))
    assert mixed.to_dict() == {
        "x": {
            "type": "neumann",
            "min": "0 V/m",
            "max": {"value": "1 V", "type": "dirichlet"},
        }
    }
    assert_roundtrip(mixed)


@pytest.mark.parametrize(
    ("params", "error", "match"),
    [
        ({"x": {"min": 0, "max": 1}}, ValueError, "needs a type"),
        (
            {"x": {"type": "robin", "min": 0, "max": 1}},
            ValueError,
            "dirichlet, neumann or periodic",
        ),
        ({"x": {"type": "dirichlet", "min": 0}}, ValueError, r"needs \['max'\]"),
        ({"w": {"type": "periodic"}}, ValueError, "along x, y and z"),
        (
            {"x": {"type": "dirichlet", "min": {"type": "periodic"}, "max": 0}},
            ValueError,
            "dirichlet or neumann",
        ),
        (
            {"x": {"type": "dirichlet", "min": {"value": 1, "unit": "V"}, "max": 0}},
            ValueError,
            "with its unit",
        ),
        (
            {"x": {"type": "dirichlet", "min": {}, "max": 0}},
            ValueError,
            "value, func or profile",
        ),
    ],
)
def test_field_file_form_errors(params, error, match):
    with pytest.raises(error, match=match):
        FieldBCs.from_dict(params)


def test_particle_conditions():
    bcs = ParticleBCs(x=("reflect", ParticleBC.KILL), y=ParticleBC.PERIODIC)
    assert bcs.get_bc("x", "min") is ParticleBC.REFLECT
    # simgeometry reads the name as ``bc_type``
    assert bcs.get_bc("y", "max").bc_type == "periodic"
    assert_roundtrip(bcs)
    assert ParticleBCs.from_dict({"x": "kill"}) == ParticleBCs.absorbing(1)
    assert ParticleBCs.absorbing(2).get_bc("y", "max") is ParticleBC.KILL
    assert ParticleBCs.periodic(3).ndim == 3
    assert ParticleBCs.uniform(2) == ParticleBCs.absorbing(2)
    with pytest.raises(ValueError, match="unknown particle boundary"):
        ParticleBCs(x="bounce")
    # a marker may wrap at one face and be mirrored at the other
    assert (
        ParticleBCs(x=("periodic", "reflect")).get_bc("x", "max") is ParticleBC.REFLECT
    )
    with pytest.raises(ValueError, match="has min and/or max"):
        ParticleBCs.from_dict({"x": {}})
    with pytest.raises(ValueError, match="has min and/or max"):
        ParticleBCs.from_dict({"x": {"low": "kill"}})
    with pytest.raises(ValueError, match="along x, y and z"):
        ParticleBCs.from_dict({"r": "kill"})


def test_particle_bcs_with_unset_faces_over_the_run_s():
    run = ParticleBCs(x="kill", y="periodic")
    own = ParticleBCs.from_dict({"x": {"max": "reflect"}})
    assert own.get_bc("x", "min") is None and not own.is_complete
    assert own.unset_faces == ["x min"]
    assert own.to_dict() == {"x": {"max": "reflect"}}
    assert_roundtrip(own)
    merged = own.over(run)
    assert merged == ParticleBCs(x=("kill", "reflect"), y="periodic")
    assert merged.is_complete
    merged.check_complete()
    assert run.over(run) == run
    with pytest.raises(ValueError, match="no condition at x min"):
        own.check_complete()
    with pytest.raises(ValueError, match="which the run's"):
        ParticleBCs(x="kill", y="kill").over(ParticleBCs(x="kill"))


def test_an_axis_with_both_faces_unset_reads_back():
    # found by the property-based round trips: y: {} was written and refused
    bcs = ParticleBCs(x=("kill", None), y=(None, None), z="reflect")
    assert bcs.to_dict()["y"] == {"min": None, "max": None}
    assert_roundtrip(bcs)
