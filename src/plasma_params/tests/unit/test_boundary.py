"""The boundary conditions: values, per-axis arguments, checks and the file form."""

import math

import astropy.units as u
import numpy as np
import pytest

from plasma_params import (
    Absorbing,
    Axis,
    Dirichlet,
    FaceProfile,
    FieldBCs,
    Neumann,
    ParticleBC,
    ParticleBCs,
    Periodic,
    SpaceFunction,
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
    assert rf.to_dict()["func"]["unit"] == "V"
    assert rf.to_dict()["func"]["source"].startswith(
        "def f(x: float, y: float, z: float, t: float) -> float:"
    )
    assert_roundtrip(wave)


def _rf_voltage(x: float, y: float, z: float, t: float) -> float:
    return 450.0 * math.sin(2.0 * math.pi * 13.56e6 * t)


def _static_profile(x: float, y: float, z: float, t: float) -> float:
    return 2.0 * x + y


_OUTSIDE = 5.0


def _reads_module_variable(x: float, y: float, z: float, t: float) -> float:
    return _OUTSIDE * x


def _wrong_names(x: float, y: float, z: float, time: float) -> float:
    return x


def test_a_python_function_is_stored_by_its_source():
    face = Dirichlet(_rf_voltage)
    assert face.is_time_dependent
    assert face.evaluate(t=1.0 / (4 * 13.56e6)) == pytest.approx(450.0)
    source = face.to_dict()["func"]["source"]
    assert "def _rf_voltage" in source and "_OUTSIDE" not in source
    assert_roundtrip(face)
    again = FieldBCs.from_dict(
        FieldBCs(x=(Dirichlet(_rf_voltage), Neumann())).to_dict()
    )
    assert again.get_bc("x", "min").value.source == source
    # arrays evaluate elementwise, also with math.sin
    waveform = Dirichlet(_rf_voltage)
    times = np.array([0.0, 1.0 / (4 * 13.56e6), 1.0 / (2 * 13.56e6)])
    np.testing.assert_allclose(waveform.evaluate(t=times), [0.0, 450.0, 0.0], atol=1e-9)
    static = FieldBCs(x=(Dirichlet(_static_profile), Dirichlet(0.0)))
    np.testing.assert_allclose(
        static.get_bc("x", "min").evaluate(x=np.array([1.0, 2.0]), y=2.0),
        [4.0, 6.0],
    )
    # equal functions compare by source, unit and length unit
    assert Dirichlet(_rf_voltage) == Dirichlet(_rf_voltage)
    assert Dirichlet(_rf_voltage) != Dirichlet(_static_profile)
    assert Dirichlet(_rf_voltage, unit="kV") != Dirichlet(_rf_voltage)
    assert hash(Dirichlet(_rf_voltage).value) == hash(Dirichlet(_rf_voltage).value)
    assert "SpaceFunction(" in repr(Dirichlet(_rf_voltage))


def test_a_function_must_be_self_contained_and_named():
    with pytest.raises(ValueError, match=r"outside name\(s\) \['_OUTSIDE'\]"):
        Dirichlet(_reads_module_variable)
    with pytest.raises(ValueError, match="parameters are some of x, y, z and t"):
        Dirichlet(_wrong_names)
    with pytest.raises(ValueError, match="not a lambda"):
        Dirichlet(lambda x, y, z, t: x)
    for signature in ("", "x, r", "x, y=0.0", "*x", "*, x", "x, /", "**x"):
        with pytest.raises(ValueError, match="parameters are some of x, y, z and t"):
            SpaceFunction.from_dict({"source": f"def f({signature}):\n    return 1.0"})
    with pytest.raises(ValueError, match="one function definition"):
        SpaceFunction.from_dict({"source": "x = 1"})


def _plain(x, y, z):
    return x + 2.0 * y + 3.0 * z


def _swapped(t, x: np.ndarray) -> "Anything":  # noqa: F821
    return x - t


def _branches(x):
    return 1.0 if x > 0.5 else 0.0


def test_a_function_takes_the_coordinates_it_needs_in_any_order():
    plain = Dirichlet(_plain)
    assert plain.evaluate(x=1.0, y=1.0, z=1.0) == 6.0
    np.testing.assert_array_equal(
        plain.evaluate(x=np.array([0.0, 1.0]), y=0.0, z=1.0), [3.0, 4.0]
    )
    swapped = SpaceFunction(_swapped, unit="kV", length_unit="mm")
    assert swapped.is_time_dependent and swapped.coordinates == ("x",)
    assert swapped.evaluate(x=0.005, t=2.0) == pytest.approx(3000.0)
    # a function of one number, which does not take arrays
    np.testing.assert_array_equal(
        SpaceFunction(_branches).evaluate(x=np.array([[0.0], [1.0]])), [[0.0], [1.0]]
    )
    with pytest.raises(ValueError, match=r"needs the coordinate\(s\) \['z'\]"):
        plain.evaluate(x=1.0, y=1.0)
    for function in (plain.value, swapped):
        again = SpaceFunction.from_dict(function.to_dict()["func"])
        assert again == function
        assert again.evaluate(x=1.0, y=2.0, z=3.0, t=4.0) == function.evaluate(
            x=1.0, y=2.0, z=3.0, t=4.0
        )


def test_an_expression_needs_its_coordinates_and_known_symbols():
    f = SpaceFunction("x**2 + y", unit="V")
    assert np.allclose(f.evaluate(x=np.array([1.0, 2.0]), y=1.0), [2.0, 5.0])
    with pytest.raises(ValueError, match=r"needs the coordinate\(s\) \['y'\]"):
        f.evaluate(x=1.0)
    with pytest.raises(ValueError, match=r"outside name\(s\) \['a'\]"):
        SpaceFunction("a * x")
    assert f == SpaceFunction("x**2 + y", unit="V")
    assert f != SpaceFunction("x**2 + y", unit="kV")
    assert f != "x**2 + y"
    assert hash(f) == hash(SpaceFunction("x**2 + y", unit="V"))
    assert "length_unit='m'" in repr(f)
    assert f.to_dict()["func"]["source"].endswith("return x ** 2 + y")
    with pytest.raises(ValueError, match="a func has a source"):
        SpaceFunction.from_dict({"unit": "V"})
    with pytest.raises(ValueError, match="a func has a source"):
        SpaceFunction.from_dict({"expression": "x", "unit": "V"})
    # a number expression becomes a constant function
    constant = SpaceFunction(100, unit="V")
    assert constant.evaluate() == pytest.approx(100.0)
    assert SpaceFunction(1, unit="kV").evaluate() == pytest.approx(1000.0)


def test_the_value_forms_of_a_mapping():
    assert boundary_value({"value": "2 kV"}, "V") == 2000.0
    func = boundary_value(
        {
            "func": {
                "source": "def f(x: float, y: float, z: float, t: float) -> float:\n    return x",
                "length_unit": "mm",
            }
        },
        "V/m",
    )
    assert isinstance(func, SpaceFunction) and func.unit == "V/m"
    assert func.evaluate(x=2.0) == pytest.approx(2000.0)
    with pytest.raises(ValueError, match="one of value, func, profile or waveform"):
        boundary_value({"value": 1, "func": {}}, "V")


def test_a_periodic_face_needs_a_periodic_partner_and_has_no_value():
    with pytest.raises(ValueError, match="periodic on both faces"):
        FieldBCs(x=(Periodic(), Dirichlet()))
    with pytest.raises(
        TypeError, match="Dirichlet, Neumann, Periodic, Axis or Absorbing"
    ):
        FieldBCs(x=5.0)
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
                "func": {
                    "source": "def f(x: float, y: float, z: float, t: float) -> float:\n    return x",
                    "unit": "V/m",
                    "length_unit": "mm",
                },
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
            "dirichlet, neumann, periodic, absorbing or axis",
        ),
        ({"x": {"type": "dirichlet", "min": 0}}, ValueError, r"needs \['max'\]"),
        ({"w": {"type": "periodic"}}, ValueError, "along x, y and z"),
        (
            {"x": {"type": "dirichlet", "min": {"type": "periodic"}, "max": 0}},
            ValueError,
            "dirichlet, neumann, absorbing or axis",
        ),
        (
            {"x": {"type": "dirichlet", "min": {"value": 1, "unit": "V"}, "max": 0}},
            ValueError,
            "with its unit",
        ),
        (
            {"x": {"type": "dirichlet", "min": {}, "max": 0}},
            ValueError,
            "value, func, profile or waveform",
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


# names that collide with the math/numpy namespace injected into boundary functions,
# aliased to other allowed objects so only name-to-object matching catches them
pi = math.e
sin = math.cos


def _reads_shadowed_pi(x: float, y: float, z: float, t: float) -> float:
    return pi * x


def _reads_shadowed_sin(x: float, y: float, z: float, t: float) -> float:
    return sin * x


def test_expressions_can_use_local_bindings_and_must_be_numeric():
    f = SpaceFunction("sum(i**2 for i in [1, 2, 3]) + x")
    assert f.evaluate(x=1.0) == pytest.approx(15.0)
    with pytest.raises(ValueError, match="not a numeric expression"):
        SpaceFunction("lambda t: t")
    with pytest.raises(ValueError, match="not a numeric expression"):
        SpaceFunction("[x for x in [1]]")
    with pytest.raises(ValueError, match="not a numeric expression"):
        SpaceFunction("True")
    with pytest.raises(ValueError, match="a func source is a string"):
        SpaceFunction.from_dict({"source": None})


def test_a_function_shadowing_an_injected_name_is_refused():
    with pytest.raises(ValueError, match=r"outside name\(s\) \['pi'\]"):
        Dirichlet(_reads_shadowed_pi)
    with pytest.raises(ValueError, match=r"outside name\(s\) \['sin'\]"):
        Dirichlet(_reads_shadowed_sin)


def test_an_axis_face_is_only_a_lower_field_face_without_a_value():
    bcs = FieldBCs(x=(Axis(), Dirichlet("5 V")), y=Periodic())
    assert bcs.get_bc("x", "min").bc_type == "axis"
    assert not bcs.get_bc("x", "min").is_time_dependent
    assert not bcs.is_time_dependent
    assert bcs.radial_axis == 0
    assert bcs.to_dict()["x"] == {
        "type": "dirichlet",
        "min": {"type": "axis"},
        "max": "5 V",
    }
    assert_roundtrip(bcs)
    assert FieldBCs.from_dict(bcs.to_dict()) == bcs
    assert (
        FieldBCs.from_dict(
            {
                "x": {
                    "type": "axis",
                    "max": {"type": "dirichlet", "value": "5 V"},
                },
                "y": {"type": "periodic"},
            }
        )
        == bcs
    )
    with pytest.raises(ValueError, match="no value"):
        bcs.get_bc("x", "min").evaluate(x=0.0)
    with pytest.raises(ValueError, match=r"field boundary x/max"):
        FieldBCs(x=(Dirichlet(0.0), Axis()))
    with pytest.raises(ValueError, match="only one axis face"):
        FieldBCs(x=(Axis(), Dirichlet(0.0)), y=(Axis(), Dirichlet(0.0)))
    with pytest.raises(ValueError, match="axis face has no value"):
        FieldBCs.from_dict(
            {
                "x": {
                    "type": "dirichlet",
                    "min": {"type": "axis", "value": "0 V"},
                    "max": "1 V",
                }
            }
        )
    with pytest.raises(ValueError, match="axis face is only on the lower face"):
        FieldBCs.from_dict(
            {"x": {"type": "dirichlet", "min": "0 V", "max": {"type": "axis"}}}
        )


def test_an_axis_particle_face_is_only_a_lower_face():
    bcs = ParticleBCs(x=("axis", "kill"), y="periodic")
    assert bcs.get_bc("x", "min") is ParticleBC.AXIS
    assert bcs.radial_axis == 0
    assert_roundtrip(bcs)
    assert (
        ParticleBCs.from_dict({"x": {"min": "axis", "max": "kill"}, "y": "periodic"})
        == bcs
    )
    with pytest.raises(ValueError, match=r"particle boundary x/max"):
        ParticleBCs(x=("kill", "axis"))
    with pytest.raises(ValueError, match="only one axis face"):
        ParticleBCs(x=("axis", "kill"), y=("axis", "kill"))
    with pytest.raises(ValueError, match="unknown particle boundary"):
        ParticleBCs(x="wall")


@pytest.mark.parametrize(
    ("pair", "form"),
    [
        ((Absorbing(), Absorbing()), {"type": "absorbing"}),
        (
            (Dirichlet(0.0), Absorbing()),
            {"type": "dirichlet", "min": "0 V", "max": {"type": "absorbing"}},
        ),
        (
            (Absorbing(), Neumann("1 V/m")),
            {"type": "neumann", "min": {"type": "absorbing"}, "max": "1 V/m"},
        ),
        (
            (Axis(), Absorbing()),
            {"type": "axis", "min": {"type": "axis"}, "max": {"type": "absorbing"}},
        ),
    ],
)
def test_an_absorbing_face_has_no_value(pair, form):
    bcs = FieldBCs(x=pair)
    assert bcs.to_dict() == {"x": form}
    assert FieldBCs.from_dict({"x": form}) == bcs
    assert_roundtrip(bcs)
    assert not bcs.is_time_dependent
    assert bcs.periodic_axes == (False,)
    with pytest.raises(ValueError, match="absorbing boundary condition has no value"):
        Absorbing().evaluate(x=0.0)


def test_the_type_of_an_absorbing_face_is_not_that_of_the_axis():
    faces = {"min": {"type": "absorbing"}, "max": {"type": "dirichlet", "value": "5 V"}}
    expected = FieldBCs(x=(Absorbing(), Dirichlet(5.0)))
    assert FieldBCs.from_dict({"x": faces}) == expected
    both = {"min": {"type": "absorbing"}, "max": {"type": "absorbing"}}
    assert FieldBCs.from_dict({"x": both}) == FieldBCs(x=Absorbing())
    with pytest.raises(ValueError, match="for one absorbing face"):
        FieldBCs.from_dict({"x": {"type": "absorbing", "min": "0 V"}})
    with pytest.raises(ValueError, match="x/max.*absorbing face has no value"):
        FieldBCs.from_dict(
            {
                "x": {
                    "type": "dirichlet",
                    "min": "0 V",
                    "max": {"type": "absorbing", "value": "0 V"},
                }
            }
        )
