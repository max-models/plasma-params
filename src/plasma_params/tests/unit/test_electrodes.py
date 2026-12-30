"""Tests of the electrodes of a case and their circuits."""

import json
import math

import pytest
import yaml

from plasma_params import (
    DC,
    RF,
    Axis,
    Capabilities,
    Case,
    CaseObject,
    Circuit,
    Dirichlet,
    Domain,
    Electrode,
    FaceProfile,
    FieldBCs,
    MultiFrequency,
    Neumann,
    Normalization,
    ParticleBCs,
    Periodic,
    Species,
)
from plasma_params.electrodes import same_voltage
from plasma_params.schema import validation_errors
from plasma_params.shapes import Line

WAVE = RF(450.0, 13.56e6)
CIRCUIT = Circuit(
    capacitance="1 nF", resistance="50 ohm", area="100 cm^2", initial_bias="-200 V"
)
POWERED = Electrode("rf", face="x/min", voltage=WAVE, circuit=CIRCUIT)
GROUND = Electrode("ground", face="x/max", voltage=0.0)
PROBE = Electrode("probe", object="tip", voltage="20 V")
SLAB = Line(midpoint="5 mm", side_lengths="1 mm")
TIP = CaseObject("tip", shape=SLAB)
NORMALIZATION = Normalization(number_density="1e16 m^-3", temperature="2 eV")


def make_case(*electrodes, ndim=1, **groups):
    domain = groups.pop("domain", Domain(ndim=ndim, upper_bound="2 cm"))
    return Case(domain=domain, electrodes=electrodes, **groups)


def test_the_stored_form():
    assert CIRCUIT.capacitance == pytest.approx(1e-9)
    assert CIRCUIT.resistance == 50.0
    assert CIRCUIT.area == pytest.approx(1e-2)
    assert CIRCUIT.initial_bias == -200.0
    assert PROBE.voltage == 20.0
    assert PROBE.circuit is None
    assert (POWERED.place, PROBE.place) == ("face x/min", "object 'tip'")
    assert PROBE.to_dict() == {"name": "probe", "object": "tip", "voltage": "20 V"}


def test_an_empty_circuit_is_a_wire():
    wire = Circuit()
    assert (wire.capacitance, wire.area, wire.initial_bias) == (None, None, None)
    assert wire.resistance == 0.0
    assert not wire.needs_area
    electrode = Electrode("a", face="x/min", voltage=1.0, circuit={})
    assert electrode.circuit == wire
    assert Electrode.from_dict(electrode.to_dict()) == electrode
    make_case(electrode)


def test_electrodes_round_trip_as_dict_and_yaml(tmp_path):
    case = make_case(POWERED, GROUND, PROBE, objects=[TIP])
    data = case.to_dict()
    assert validation_errors(data) == []
    assert Case.from_dict(json.loads(json.dumps(data))) == case
    assert Case.from_file(case.to_file(tmp_path / "case.yaml")) == case
    assert data["electrodes"][0]["voltage"]["waveform"]["kind"] == "rf"
    assert data["electrodes"][2]["voltage"] == "20 V"


def test_the_quantities_of_a_file_are_read():
    text = """
    name: rf
    face: x/min
    voltage: -1 kV
    circuit: {capacitance: 1 nF, resistance: 50 ohm, area: 100 cm^2}
    """
    item = yaml.safe_load(text)
    assert validation_errors(item, Electrode) == []
    read = Electrode.from_dict(item)
    assert read.voltage == -1000.0
    assert read.circuit == Circuit(capacitance=1e-9, resistance=50.0, area=1e-2)


def test_a_case_without_electrodes_does_not_write_them():
    assert make_case().electrodes == ()
    assert "electrodes" not in make_case().to_dict()


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"capacitance": 0.0}, "capacitance must be one finite number > 0"),
        ({"capacitance": -1e-9}, "capacitance must be one finite number > 0"),
        ({"capacitance": math.nan}, "capacitance must be one finite number > 0"),
        ({"capacitance": math.inf}, "capacitance must be one finite number > 0"),
        ({"capacitance": [1e-9, 2e-9]}, "capacitance"),
        ({"capacitance": True}, "capacitance is a number"),
        ({"capacitance": "1 ohm"}, "circuit:.*capacitance"),
        ({"capacitance": 10**400}, "circuit:"),
        ({"resistance": -1.0}, "resistance must be one finite number >= 0"),
        ({"resistance": math.nan}, "resistance must be one finite number >= 0"),
        ({"resistance": None}, "resistance must be one finite number >= 0"),
        ({"area": 0.0}, "area must be one finite number > 0"),
        ({"area": math.inf}, "area must be one finite number > 0"),
        ({"initial_bias": 1.0}, "initial_bias.*give a capacitance"),
        ({"initial_bias": 0.0}, "initial_bias.*give a capacitance"),
        ({"capacitance": 1e-9, "initial_bias": math.nan}, "initial_bias must be one"),
    ],
)
def test_circuit_refusals_name_the_electrode(given, message):
    with pytest.raises(ValueError, match=message):
        Circuit(**given)
    with pytest.raises(ValueError, match="electrode 'a': circuit:"):
        Electrode("a", face="x/min", voltage=1.0, circuit=given)


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({}, "'a': give either face or object"),
        ({"face": "x/min", "object": "tip"}, "'a': give either face or object"),
        ({"face": "x"}, "'a': face is one of"),
        ({"face": "r/min"}, "'a': face is one of"),
        ({"object": " "}, "'a': object is the name"),
        ({"object": 3}, "'a': object is the name"),
        ({"face": "x/min", "voltage": None}, "'a': an electrode needs a voltage"),
        ({"face": "x/min", "voltage": True}, "'a': voltage"),
        ({"face": "x/min", "voltage": math.nan}, "'a': voltage must be finite"),
        ({"face": "x/min", "voltage": 10**400}, "'a': voltage"),
        ({"face": "x/min", "voltage": "3 m"}, "'a': voltage"),
        ({"face": "x/min", "voltage": "5 * y"}, "'a': voltage.*the same everywhere"),
        ({"face": "x/min", "voltage": "5 * t"}, "'a': voltage"),
        ({"face": "x/min", "voltage": lambda x, y, z, t: x}, "'a': voltage"),
        ({"face": "x/min", "voltage": {"func": {"source": "x"}}}, "'a': voltage"),
        (
            {"face": "x/min", "voltage": FaceProfile("y", [0.0, 1.0], [0.0, 1.0])},
            "'a': voltage.*the same everywhere",
        ),
        ({"face": "x/min", "voltage": Dirichlet(1.0)}, "'a': voltage"),
    ],
)
def test_refusals_name_the_electrode(given, message):
    with pytest.raises(ValueError, match=message):
        Electrode("a", **{"voltage": 1.0, **given})


@pytest.mark.parametrize("name", ["", "  ", None, 3])
def test_an_electrode_needs_a_name(name):
    with pytest.raises(ValueError, match="name is a non-empty string"):
        Electrode(name, face="x/min", voltage=1.0)


@pytest.mark.parametrize("electrodes", [None, GROUND, GROUND.to_dict(), [None]])
def test_electrodes_is_a_list(electrodes):
    with pytest.raises(TypeError, match="electrodes"):
        Case(domain=Domain(ndim=1, upper_bound=1.0), electrodes=electrodes)


def test_names_and_places_differ():
    with pytest.raises(ValueError, match=r"electrode names must differ.*'rf'"):
        make_case(POWERED, Electrode("rf", face="x/max", voltage=0.0))
    with pytest.raises(ValueError, match=r"more than one electrode on face x/max"):
        make_case(GROUND, Electrode("b", face="x/max", voltage=0.0))
    with pytest.raises(ValueError, match=r"more than one electrode on object 'tip'"):
        make_case(PROBE, Electrode("b", object="tip", voltage=0.0), objects=[TIP])


def test_an_electrode_names_an_existing_face_or_object():
    with pytest.raises(ValueError, match=r"'a': face y/min is on axis y.*\['x'\]"):
        make_case(Electrode("a", face="y/min", voltage=1.0))
    with pytest.raises(ValueError, match=r"'probe': no object 'tip'.*\['wall'\]"):
        make_case(PROBE, objects=[CaseObject("wall", shape=SLAB)])


@pytest.mark.parametrize("value", [None, 5.0, DC(5.0), "5 V"])
def test_a_face_leaves_its_value_out_or_repeats_it(value):
    electrode = Electrode("a", face="x/min", voltage=5.0)
    case = make_case(electrode, field_bcs=FieldBCs(x=(Dirichlet(value), Neumann())))
    assert Case.from_dict(json.loads(json.dumps(case.to_dict()))) == case
    assert validation_errors(case.to_dict()) == []


@pytest.mark.parametrize(
    ("condition", "message"),
    [
        (Dirichlet(0.0), "'a': face x/min has the potential 0.0, the electrode 5.0"),
        (Dirichlet(WAVE), "'a': face x/min has the potential RF"),
        (Dirichlet("5 * y"), "'a': face x/min has the potential"),
        (Neumann(), "'a': face x/min has a neumann condition"),
    ],
)
def test_a_face_with_another_condition_is_a_problem(condition, message):
    with pytest.raises(ValueError, match=message):
        make_case(
            Electrode("a", face="x/min", voltage=5.0),
            ndim=2,
            field_bcs=FieldBCs(x=(condition, Dirichlet(0.0)), y=(Neumann(), Neumann())),
        )


def test_an_object_leaves_its_potential_out_or_repeats_it():
    make_case(PROBE, objects=[TIP])
    make_case(PROBE, objects=[CaseObject("tip", shape=SLAB, field_bc="20 V")])
    with pytest.raises(ValueError, match="object 'tip' has the potential 5.0"):
        make_case(PROBE, objects=[CaseObject("tip", shape=SLAB, field_bc=5.0)])


def test_a_dirichlet_face_without_a_value_needs_an_electrode():
    faces = FieldBCs(x=(Dirichlet(), Dirichlet()))
    with pytest.raises(
        ValueError, match="field boundary x/max: a dirichlet face needs"
    ):
        make_case(Electrode("a", face="x/min", voltage=5.0), field_bcs=faces)
    make_case(Electrode("a", face="x/min", voltage=5.0), GROUND, field_bcs=faces)


def test_a_dirichlet_face_without_a_value():
    face = Dirichlet()
    assert face.value is None
    assert not face.is_time_dependent
    assert face.to_dict() == {"type": "dirichlet"}
    assert Dirichlet.from_dict({"type": "dirichlet"}) == face
    for other in (face, Dirichlet(0.0), Neumann(), Neumann(2.0), Dirichlet(WAVE)):
        for pair in ((face, other), (other, face)):
            bcs = FieldBCs(x=pair)
            assert FieldBCs.from_dict(json.loads(json.dumps(bcs.to_dict()))) == bcs
    with pytest.raises(ValueError, match="needs"):
        FieldBCs.from_dict({"x": {"type": "dirichlet"}})
    with pytest.raises(ValueError, match="that of the electrode"):
        face.evaluate(0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "groups",
    [
        {"field_bcs": FieldBCs(x=Periodic())},
        {"particle_bcs": ParticleBCs(x="periodic")},
        {
            "species": [
                Species("e", mass=1.0, charge=-1.0, particle_bcs={"x": "periodic"})
            ]
        },
    ],
)
def test_a_periodic_face_is_refused(groups):
    with pytest.raises(ValueError, match="'ground': face x/max is periodic"):
        make_case(GROUND, **groups)


def cylinder(ndim=2, inner=0.0):
    lower = (inner, 0.0)[:ndim]
    return Domain(
        ndim=ndim,
        lower_bound=lower,
        upper_bound=(0.1, 0.2)[:ndim],
        coordinates="cylindrical",
    )


def test_the_axis_is_refused():
    with pytest.raises(ValueError, match=r"'a': face x/min is the axis r = 0"):
        make_case(
            Electrode("a", face="x/min", voltage=1.0),
            domain=cylinder(),
            field_bcs=FieldBCs(x=(Axis(), Neumann()), y=(Neumann(), Neumann())),
        )
    with pytest.raises(ValueError, match=r"'a': face x/min is the axis r = 0"):
        make_case(
            Electrode("a", face="x/min", voltage=1.0),
            domain=cylinder(1),
            particle_bcs=ParticleBCs(x=("axis", "kill")),
        )


def on(face, **circuit):
    return Electrode("a", face=face, voltage=1.0, circuit=circuit)


@pytest.mark.parametrize("ndim", [1, 2])
@pytest.mark.parametrize("circuit", [{"capacitance": 1e-9}, {"resistance": 50.0}])
def test_a_circuit_needs_the_area_in_one_and_two_dimensions(ndim, circuit):
    with pytest.raises(ValueError, match="'a': the circuit needs the area"):
        make_case(on("x/min", **circuit), ndim=ndim)
    make_case(on("x/min", **circuit, area=1.0), ndim=ndim)


def test_the_area_of_a_box_in_three_dimensions():
    domain = Domain(ndim=3, upper_bound=(0.1, 0.2, 0.3))
    make_case(on("x/min", capacitance=1e-9), domain=domain)
    make_case(on("x/min", capacitance=1e-9, area="600 cm^2"), domain=domain)
    with pytest.raises(
        ValueError, match=r"has an area of 0.05 m\^2, face x/min has 0.06"
    ):
        make_case(on("x/min", capacitance=1e-9, area=0.05), domain=domain)


def test_the_area_of_a_cylinder():
    faces = FieldBCs(x=(Axis(), Dirichlet(0.0)), y=(Dirichlet(), Dirichlet(0.0)))
    disk = math.pi * 0.1**2
    for area in (None, disk, round(disk, 9)):
        make_case(
            on("y/min", capacitance=1e-9, area=area),
            domain=cylinder(),
            field_bcs=faces,
        )
    with pytest.raises(ValueError, match="face y/min has 0.0314"):
        make_case(
            on("y/min", capacitance=1e-9, area=0.01), domain=cylinder(), field_bcs=faces
        )


def test_the_area_of_an_object_is_optional():
    electrode = Electrode(
        "probe", object="tip", voltage=1.0, circuit={"capacitance": 1e-9}
    )
    make_case(electrode, objects=[TIP])


@pytest.mark.parametrize("circuit", [CIRCUIT, Circuit()])
@pytest.mark.parametrize("as_mapping", [False, True])
def test_a_circuit_has_no_normalized_units(as_mapping, circuit):
    electrode = Electrode("rf", face="x/min", voltage=WAVE, circuit=circuit)
    given = electrode.to_dict() if as_mapping else electrode
    with pytest.raises(ValueError, match=r"'rf': a circuit has no normalized units"):
        make_case(given, normalization=NORMALIZATION)
    data = {**make_case(electrode).to_dict(), "normalization": NORMALIZATION.to_dict()}
    with pytest.raises(ValueError, match=r"'rf': a circuit has no normalized units"):
        Case.from_dict(data)


def test_normalized_voltages_scale_as_on_a_face():
    case = make_case(
        Electrode("rf", face="x/min", voltage=WAVE),
        Electrode("ground", face="x/max", voltage=1.0 / 3.0),
        field_bcs=FieldBCs(x=(Dirichlet(WAVE), Dirichlet(1.0 / 3.0))),
        normalization=NORMALIZATION,
    )
    data = yaml.safe_load(yaml.safe_dump(case.to_dict()))
    assert validation_errors(data) == []
    assert data["electrodes"][0]["voltage"]["waveform"]["amplitude"] == pytest.approx(
        225.0
    )
    assert data["electrodes"][1]["voltage"] == pytest.approx(1.0 / 6.0)
    back = Case.from_dict(data)
    assert back.electrodes[0].voltage.frequency == pytest.approx(13.56e6)
    assert back.electrodes[1].voltage == pytest.approx(1.0 / 3.0)
    # a normalized voltage and the same one in volts on the face agree up to rounding
    data["field_bcs"]["x"]["max"] = f"{1.0 / 3.0!r} V"
    assert Case.from_dict(data).electrodes[1].voltage == pytest.approx(1.0 / 3.0)


def test_same_voltage():
    rounded = RF(450.0 * (1 + 1e-15), 13.56e6)
    assert same_voltage(WAVE, rounded)
    assert not same_voltage(WAVE, RF(451.0, 13.56e6))
    assert not same_voltage(WAVE, 450.0)
    assert same_voltage(DC(5.0), 5.0)
    assert not same_voltage(0.0, 1e-12)
    two = MultiFrequency([RF(100.0, 1e6), RF(50.0, 2e6)])
    assert same_voltage(two, MultiFrequency([RF(100.0, 1e6), RF(50.0, 2e6)]))
    assert not same_voltage(two, MultiFrequency([RF(100.0, 1e6)]))


def test_replace_reaches_an_electrode_and_its_circuit():
    case = make_case(POWERED, GROUND)
    louder = case.replace("electrodes.ground.voltage", "5 V")
    assert louder.electrodes[1].voltage == 5.0
    changed = case.replace("electrodes.rf.circuit.capacitance", "2 nF")
    assert changed.electrodes[0].circuit.capacitance == pytest.approx(2e-9)
    assert changed.electrodes[0].circuit.resistance == 50.0


def test_capabilities():
    case = make_case(
        POWERED, GROUND, field_bcs=FieldBCs(x=(Dirichlet(), Dirichlet(0.0)))
    )
    assert Capabilities("all").problems(case) == []
    assert Capabilities("none", electrodes=False).problems(case) == [
        "electrode 'rf': an electrode",
        "electrode 'ground': an electrode",
    ]
    assert Capabilities("ideal", circuits=False).problems(case) == [
        "electrode 'rf': a circuit"
    ]
    assert Capabilities("dc", waveforms="dc").problems(case) == [
        "electrode 'rf': a rf waveform"
    ]
    assert Capabilities("static", time_dependent_fields=False).problems(case) == [
        "electrode 'rf': a time-dependent value"
    ]


@pytest.mark.parametrize(
    ("change", "found"),
    [
        ({"object": "tip"}, "electrodes.0"),
        ({"face": "r/min"}, "r/min"),
        ({"voltage": "3 m"}, "electrodes.0: electrode 'rf': voltage"),
        ({"voltage": "5 * x"}, "electrodes.0"),
        ({"colour": "red"}, "colour"),
        ({"circuit": {"initial_bias": "1 V"}}, "capacitance"),
        ({"circuit": {"capacitance": 0.0}}, "capacitance"),
        ({"circuit": {"inductance": 1.0}}, "inductance"),
    ],
)
def test_the_schema_check_names_a_wrong_entry(change, found):
    data = make_case(POWERED).to_dict()
    data["electrodes"][0].update(change)
    assert any(found in problem for problem in validation_errors(data))


def test_the_tolerances():
    assert same_voltage(300.0, 300.0 * (1 + 1e-10))
    assert not same_voltage(300.0, 300.0 * (1 + 1e-8))
    assert not same_voltage(WAVE, RF(450.0, 13.56e6 * (1 + 1e-8)))
    domain = Domain(ndim=3, upper_bound=(0.1, 0.2, 0.3))
    make_case(on("x/min", capacitance=1e-9, area=0.06 * (1 + 1e-7)), domain=domain)
    with pytest.raises(ValueError, match="'a': the circuit has an area"):
        make_case(on("x/min", capacitance=1e-9, area=0.06 * (1 + 1e-5)), domain=domain)


def test_the_area_of_the_side_of_a_cylinder():
    faces = FieldBCs(x=(Axis(), Dirichlet()), y=(Neumann(), Neumann()))
    side = 2.0 * math.pi * 0.1 * 0.2
    make_case(
        on("x/max", resistance=50.0, area=side), domain=cylinder(), field_bcs=faces
    )
    with pytest.raises(ValueError, match="face x/max has 0.1256"):
        make_case(
            on("x/max", resistance=50.0, area=0.02), domain=cylinder(), field_bcs=faces
        )


def test_the_axis_of_a_cylinder_in_one_dimension_needs_no_axis_face():
    for faces in (None, FieldBCs(x=(Dirichlet(), Dirichlet(0.0)))):
        with pytest.raises(ValueError, match=r"'a': face x/min is the axis r = 0"):
            make_case(
                on("x/min", capacitance=1e-9, area=1.0),
                domain=cylinder(1),
                field_bcs=faces,
            )
    make_case(on("x/max", capacitance=1e-9, area=1.0), domain=cylinder(1))
    make_case(on("x/min", capacitance=1e-9, area=1.0), domain=cylinder(1, inner=0.05))


@pytest.mark.parametrize(
    ("domain", "face", "faces"),
    [
        (cylinder(1), "x/max", None),  # its area is per metre of length
        (cylinder(1), "x/max", FieldBCs(x=(Axis(), Dirichlet()))),
        (cylinder(2, inner=0.05), "x/max", None),  # no axis face: r may be x or y
        (cylinder(2, inner=0.05), "y/min", None),
    ],
)
def test_a_circuit_needs_the_area_of_a_cylinder_that_does_not_give_it(
    domain, face, faces
):
    with pytest.raises(ValueError, match="'a': the circuit needs the area"):
        make_case(on(face, capacitance=1e-9), domain=domain, field_bcs=faces)
    make_case(on(face, capacitance=1e-9, area=1.0), domain=domain, field_bcs=faces)


def test_the_area_of_a_cylinder_with_the_radius_on_y():
    domain = Domain(ndim=2, upper_bound=(0.2, 0.1), coordinates="cylindrical")
    faces = FieldBCs(x=(Dirichlet(), Dirichlet(0.0)), y=(Axis(), Neumann()))
    for area in (None, math.pi * 0.1**2):
        make_case(
            on("x/min", capacitance=1e-9, area=area), domain=domain, field_bcs=faces
        )
    with pytest.raises(ValueError, match="face x/min has 0.0314"):
        make_case(
            on("x/min", capacitance=1e-9, area=math.pi * 0.2**2),
            domain=domain,
            field_bcs=faces,
        )


def test_the_schema_check_scales_a_normalized_electrode():
    case = make_case(
        Electrode("a", face="x/min", voltage=5.0), normalization=NORMALIZATION
    )
    data = case.to_dict()
    assert validation_errors(data) == []
    data["electrodes"][0]["voltage"] = 1e308  # finite here, not in volts
    problems = validation_errors(data)
    assert any(p.startswith("electrodes.0: ") and "finite" in p for p in problems)
