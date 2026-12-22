"""Tests for typed waveforms (`DC`, `RF`, `DCRF`, `MultiFrequency`, `Pulse`, `Ramp`)."""

from __future__ import annotations

import math

import astropy.units as u
import numpy as np
import pytest

from plasma_params import (
    DC,
    DCRF,
    RF,
    Capabilities,
    Case,
    Dirichlet,
    Domain,
    FieldBCs,
    MultiFrequency,
    Neumann,
    ParticleBCs,
    Periodic,
    Pulse,
    Ramp,
    Species,
    Waveform,
)
from plasma_params.capabilities import value_kind
from plasma_params.testing import assert_roundtrip


def test_rf_matches_the_closed_form():
    rf = RF(amplitude=450.0, frequency=13.56e6, phase=0.3)
    frequency, phase = 13.56e6, 0.3
    times = np.array([-1e-7, 0.0, 0.5 / frequency, 1.0 / frequency, 2.5 / frequency])
    expected = 450.0 * np.sin(2 * np.pi * frequency * times + phase)
    np.testing.assert_allclose(rf.evaluate(t=times), expected)
    assert rf.evaluate(t=0.0) == pytest.approx(450.0 * math.sin(phase))
    assert rf.evaluate() == pytest.approx(rf.evaluate(t=0.0))
    assert rf.evaluate(t=1.0 / (4 * frequency)) == pytest.approx(
        450.0 * math.sin(math.pi / 2 + phase)
    )


def test_dc_and_dcrf_match_the_closed_form():
    dc = DC(level=-50.0)
    assert not dc.is_time_dependent
    assert dc.evaluate() == -50.0
    np.testing.assert_allclose(dc.evaluate(t=[-1.0, 0.0, 2.0]), [-50.0, -50.0, -50.0])
    assert not Dirichlet(dc).is_time_dependent
    assert dc.evaluate(t=0.0) == -50.0

    dcrf = DCRF(level=100.0, amplitude=50.0, frequency=2.0e6, phase=0.25)
    times = np.array([0.0, 1.0 / (8 * 2.0e6), 1.0 / 2.0e6])
    expected = 100.0 + 50.0 * np.sin(2 * np.pi * 2.0e6 * times + 0.25)
    np.testing.assert_allclose(dcrf.evaluate(t=times), expected)
    assert dcrf.is_time_dependent
    assert Dirichlet(dcrf).is_time_dependent


def test_multifrequency_sums_its_components():
    wave = MultiFrequency(
        components=[
            RF(amplitude=100.0, frequency=1e6, phase=0.0),
            {"amplitude": 50.0, "frequency": 2e6, "phase": math.pi / 2},
            {"amplitude": -20.0, "frequency": 3e6},
        ]
    )
    times = np.linspace(-1e-6, 2e-6, 7)
    expected = (
        100.0 * np.sin(2 * np.pi * 1e6 * times)
        + 50.0 * np.sin(2 * np.pi * 2e6 * times + math.pi / 2)
        - 20.0 * np.sin(2 * np.pi * 3e6 * times)
    )
    np.testing.assert_allclose(wave.evaluate(t=times), expected)
    assert wave.evaluate() == pytest.approx(0.0 + 50.0 + 0.0)
    assert wave.is_time_dependent
    # constructed from mappings or RFs, compared and hashed by fields
    same = MultiFrequency(
        components=[
            {"amplitude": 100.0, "frequency": 1e6, "phase": 0.0},
            {"amplitude": 50.0, "frequency": 2e6, "phase": math.pi / 2},
            RF(amplitude=-20.0, frequency=3e6),
        ]
    )
    assert wave == same and hash(wave) == hash(same)
    assert wave != MultiFrequency(components=[RF(amplitude=100.0, frequency=1e6)])


def test_pulse_is_half_open():
    pulse = Pulse(amplitude=7.0, t_start=-1e-6, t_end=2e-6)
    times = np.array([-2e-6, -1e-6, 0.0, 2e-6 - 1e-18, 2e-6, 3e-6])
    np.testing.assert_allclose(pulse.evaluate(t=times), [0.0, 7.0, 7.0, 7.0, 0.0, 0.0])
    assert pulse.evaluate(t=-1e-6) == 7.0
    assert pulse.evaluate(t=2e-6) == 0.0
    assert pulse.is_time_dependent
    negative = Pulse(amplitude=-3.0, t_start=-2.0, t_end=-1.0)
    assert negative.evaluate(t=-1.5) == -3.0
    assert negative.evaluate() == 0.0


def test_ramp_holds_and_interpolates():
    ramp = Ramp(start=1.0, end=5.0, t_start=-2.0, t_end=4.0)
    times = np.array([-3.0, -2.0, -0.5, 1.0, 4.0, 5.0])
    np.testing.assert_allclose(ramp.evaluate(t=times), [1.0, 1.0, 2.0, 3.0, 5.0, 5.0])
    assert ramp.evaluate(t=-2.0) == 1.0
    assert ramp.evaluate(t=4.0) == 5.0
    assert ramp.evaluate(t=1.0) == pytest.approx(3.0)
    assert ramp.is_time_dependent
    # a flat ramp is allowed
    assert Ramp(start=1.0, end=1.0, t_start=0.0, t_end=1.0).evaluate(t=0.5) == 1.0


def test_evaluate_shapes_and_non_finite_times():
    rf = RF(amplitude=2.0, frequency=1.0, phase=0.0)
    assert isinstance(rf.evaluate(t=0.0), float)
    assert rf.evaluate(t=[0.0]) == pytest.approx([0.0])
    one = rf.evaluate(t=np.array([0.0, 0.25]))
    assert isinstance(one, np.ndarray) and one.shape == (2,)
    grid = np.array([[0.0, 0.25], [0.5, 0.75]])
    two = rf.evaluate(t=grid)
    assert two.shape == (2, 2)
    np.testing.assert_allclose(two, 2.0 * np.sin(2 * np.pi * grid))
    empty = rf.evaluate(t=np.array([]))
    assert isinstance(empty, np.ndarray) and empty.shape == (0,)
    # negative and zero times
    assert rf.evaluate(t=-0.25) == pytest.approx(-2.0)
    # non-finite times propagate NaN/inf
    assert math.isnan(rf.evaluate(t=math.nan))
    assert math.isnan(rf.evaluate(t=math.inf))
    mixed = rf.evaluate(t=np.array([0.0, math.nan, math.inf]))
    assert mixed[0] == 0.0 and math.isnan(mixed[1]) and math.isnan(mixed[2])
    assert math.isnan(MultiFrequency([RF(1.0, 1.0)]).evaluate(t=math.nan))
    assert math.isnan(Ramp(0.0, 1.0, 0.0, 1.0).evaluate(t=math.nan))
    assert Pulse(1.0, 0.0, 1.0).evaluate(t=math.inf) == 0.0
    assert math.isnan(Pulse(1.0, 0.0, 1.0).evaluate(t=math.nan))
    pulse_mixed = Pulse(7.0, 0.0, 1.0).evaluate(t=np.array([0.5, math.nan, -1.0]))
    assert pulse_mixed[0] == 7.0 and math.isnan(pulse_mixed[1])
    assert pulse_mixed[2] == 0.0
    assert Ramp(0.0, 1.0, 0.0, 1.0).evaluate(t=math.inf) == 1.0
    # t=None evaluates at 0
    assert DCRF(1.0, 2.0, 1.0, 0.0).evaluate() == pytest.approx(1.0)
    assert Pulse(1.0, 0.0, 1.0).evaluate() == 1.0
    assert Pulse(1.0, 1.0, 2.0).evaluate() == 0.0


@pytest.mark.parametrize(
    ("waveform", "time_dependent"),
    [
        (DC(level=1.0), False),
        (RF(amplitude=2.0, frequency=3.0, phase=0.5), True),
        (DCRF(level=1.0, amplitude=2.0, frequency=3.0), True),
        (MultiFrequency([RF(amplitude=2.0, frequency=3.0)]), True),
        (Pulse(amplitude=2.0, t_start=0.0, t_end=1.0), True),
        (Ramp(start=0.0, end=1.0, t_start=0.0, t_end=1.0), True),
    ],
)
def test_time_dependence(waveform, time_dependent):
    assert waveform.is_time_dependent is time_dependent
    assert Dirichlet(waveform).is_time_dependent is time_dependent
    assert Neumann(waveform).is_time_dependent is time_dependent
    if not time_dependent:
        assert not Dirichlet(waveform).is_time_dependent


@pytest.mark.parametrize("cls", [DC, RF, DCRF, MultiFrequency, Pulse, Ramp])
def test_equality_and_hash_compare_by_fields(cls):
    sample = {
        DC: DC(level=1.0),
        RF: RF(amplitude=2.0, frequency=3.0, phase=0.5),
        DCRF: DCRF(level=1.0, amplitude=2.0, frequency=3.0, phase=0.5),
        MultiFrequency: MultiFrequency([RF(amplitude=2.0, frequency=3.0, phase=0.5)]),
        Pulse: Pulse(amplitude=2.0, t_start=0.0, t_end=1.0),
        Ramp: Ramp(start=0.0, end=1.0, t_start=0.0, t_end=1.0),
    }[cls]
    other = type(sample).from_dict(sample.to_dict())
    assert sample == other and hash(sample) == hash(other)
    assert len({sample, other}) == 1
    assert sample != object()


def test_equality_and_hash_compare_each_field():
    samples = [
        (DC(level=1.0), [DC(level=2.0)], (1.0,)),
        (
            RF(amplitude=2.0, frequency=3.0, phase=0.5),
            [
                RF(amplitude=2.5, frequency=3.0, phase=0.5),
                RF(amplitude=2.0, frequency=4.0, phase=0.5),
                RF(amplitude=2.0, frequency=3.0, phase=0.6),
            ],
            (2.0, 3.0, 0.5),
        ),
        (
            DCRF(level=1.0, amplitude=2.0, frequency=3.0, phase=0.5),
            [
                DCRF(level=1.5, amplitude=2.0, frequency=3.0, phase=0.5),
                DCRF(level=1.0, amplitude=2.5, frequency=3.0, phase=0.5),
                DCRF(level=1.0, amplitude=2.0, frequency=4.0, phase=0.5),
                DCRF(level=1.0, amplitude=2.0, frequency=3.0, phase=0.6),
            ],
            (1.0, 2.0, 3.0, 0.5),
        ),
        (
            Pulse(amplitude=2.0, t_start=0.0, t_end=1.0),
            [
                Pulse(amplitude=2.5, t_start=0.0, t_end=1.0),
                Pulse(amplitude=2.0, t_start=-0.5, t_end=1.0),
                Pulse(amplitude=2.0, t_start=0.0, t_end=2.0),
            ],
            (2.0, 0.0, 1.0),
        ),
        (
            Ramp(start=0.0, end=1.0, t_start=0.0, t_end=1.0),
            [
                Ramp(start=0.5, end=1.0, t_start=0.0, t_end=1.0),
                Ramp(start=0.0, end=2.0, t_start=0.0, t_end=1.0),
                Ramp(start=0.0, end=1.0, t_start=-0.5, t_end=1.0),
                Ramp(start=0.0, end=1.0, t_start=0.0, t_end=2.0),
            ],
            (0.0, 1.0, 0.0, 1.0),
        ),
    ]
    for sample, different, fields in samples:
        assert hash(sample) == hash(fields)
        assert sample == type(sample)(**sample.__dict__)
        for other in different:
            assert sample != other
            assert hash(sample) != hash(other)
    multi = MultiFrequency([RF(1.0, 2.0, 3.0), RF(4.0, 5.0)])
    assert hash(multi) == hash((multi.components,))
    changed = [
        MultiFrequency([RF(1.5, 2.0, 3.0), RF(4.0, 5.0)]),
        MultiFrequency([RF(1.0, 2.5, 3.0), RF(4.0, 5.0)]),
        MultiFrequency([RF(1.0, 2.0, 3.5), RF(4.0, 5.0)]),
        MultiFrequency([RF(1.0, 2.0, 3.0), RF(4.5, 5.0)]),
        MultiFrequency([RF(1.0, 2.0, 3.0)]),
    ]
    for other in changed:
        assert multi != other and hash(multi) != hash(other)


def test_waveforms_round_trip_through_the_file_form():
    cases = [
        (DC(level=1.5), {"kind": "dc", "level": 1.5}),
        (
            RF(amplitude=450.0, frequency=13.56e6, phase=0.4),
            {
                "kind": "rf",
                "amplitude": 450.0,
                "frequency": 13.56e6,
                "phase": 0.4,
            },
        ),
        (
            DCRF(level=2.0, amplitude=3.0, frequency=4.0, phase=5.0),
            {
                "kind": "dcrf",
                "level": 2.0,
                "amplitude": 3.0,
                "frequency": 4.0,
                "phase": 5.0,
            },
        ),
        (
            MultiFrequency([RF(1.0, 2.0, 3.0), RF(4.0, 5.0)]),
            {
                "kind": "multi_frequency",
                "components": [
                    {"amplitude": 1.0, "frequency": 2.0, "phase": 3.0},
                    {"amplitude": 4.0, "frequency": 5.0, "phase": 0.0},
                ],
            },
        ),
        (
            Pulse(amplitude=1.0, t_start=-1.0, t_end=2.0),
            {"kind": "pulse", "amplitude": 1.0, "t_start": -1.0, "t_end": 2.0},
        ),
        (
            Ramp(start=1.0, end=3.0, t_start=0.0, t_end=2.0),
            {
                "kind": "ramp",
                "start": 1.0,
                "end": 3.0,
                "t_start": 0.0,
                "t_end": 2.0,
            },
        ),
    ]
    for waveform, file_form in cases:
        assert waveform.to_dict() == file_form
        assert Waveform.from_dict(file_form) == waveform
        face = Dirichlet(waveform)
        assert face.to_dict() == {"waveform": file_form}
        assert_roundtrip(face)
        assert face.evaluate(t=1.0) == pytest.approx(waveform.evaluate(t=1.0))
        assert face.is_time_dependent == waveform.is_time_dependent

    bcs = FieldBCs(
        x=(Dirichlet(RF(450.0, 13.56e6)), Neumann(Ramp(0.0, 100.0, 0.0, 1e-6))),
        y=Periodic(),
    )
    read = FieldBCs.from_dict(bcs.to_dict())
    assert read == bcs
    assert_roundtrip(bcs)
    assert read.get_bc("x", "min").evaluate(t=1.0 / 54.24e6) == pytest.approx(450.0)
    assert read.get_bc("x", "max").evaluate(t=0.5e-6) == pytest.approx(50.0)


def test_waveform_file_form_errors():
    with pytest.raises(ValueError, match="needs a kind"):
        Waveform.from_dict({"amplitude": 1.0, "frequency": 1.0})
    for kind in ([], {}, 1, True):
        with pytest.raises(ValueError, match="kind"):
            Waveform.from_dict({"kind": kind})
    with pytest.raises(ValueError, match="kind"):
        RF.from_dict({"kind": [], "amplitude": 1.0, "frequency": 1.0})
    with pytest.raises(ValueError, match="unknown waveform kind 'sawtooth'"):
        Waveform.from_dict({"kind": "sawtooth"})
    with pytest.raises(ValueError, match="unknown parameter"):
        Waveform.from_dict({"kind": "rf", "amplitude": 1.0, "frequency": 1.0, "x": 1})
    with pytest.raises(ValueError, match=r"needs \['frequency'\]"):
        Waveform.from_dict({"kind": "rf", "amplitude": 1.0})
    with pytest.raises(ValueError, match="kind 'rf'"):
        RF.from_dict({"kind": "dc", "level": 1.0})
    with pytest.raises(TypeError, match="a waveform is a mapping"):
        Waveform.from_dict(["not", "a", "mapping"])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"frequency": 0.0}, "frequency"),
        ({"frequency": -1.0}, "frequency"),
        ({"frequency": math.inf}, "finite"),
        ({"frequency": math.nan}, "finite"),
        ({"amplitude": math.inf}, "finite"),
        ({"phase": math.nan}, "finite"),
    ],
)
def test_rf_validation(kwargs, match):
    values = {"amplitude": 1.0, "frequency": 1.0, "phase": 0.0, **kwargs}
    with pytest.raises(ValueError, match=match):
        RF(**values)


@pytest.mark.parametrize(
    "bad",
    [5 * u.V, "5 V", True, [5.0], None, 1 + 2j],
)
@pytest.mark.parametrize(
    "cls, kwargs",
    [
        (DC, {"level": 1.0}),
        (RF, {"amplitude": 1.0, "frequency": 1.0}),
        (DCRF, {"level": 1.0, "amplitude": 1.0, "frequency": 1.0}),
        (Pulse, {"amplitude": 1.0, "t_start": 0.0, "t_end": 1.0}),
        (Ramp, {"start": 0.0, "end": 1.0, "t_start": 0.0, "t_end": 1.0}),
    ],
)
def test_waveform_parameters_are_plain_numbers(cls, kwargs, bad):
    for field in list(kwargs):
        with pytest.raises((TypeError, ValueError)):
            cls(**{**kwargs, field: bad})


def test_waveform_parameter_ranges_and_multi_frequency_errors():
    with pytest.raises(ValueError, match="frequency"):
        DCRF(level=0.0, amplitude=1.0, frequency=0.0)
    with pytest.raises(ValueError, match="frequency"):
        MultiFrequency([{"amplitude": 1.0, "frequency": 0.0}])
    for t_start, t_end in [(1.0, 1.0), (2.0, 1.0)]:
        with pytest.raises(ValueError, match="t_end > t_start"):
            Pulse(amplitude=1.0, t_start=t_start, t_end=t_end)
        with pytest.raises(ValueError, match="t_end > t_start"):
            Ramp(start=0.0, end=1.0, t_start=t_start, t_end=t_end)
    with pytest.raises(ValueError, match="at least one component"):
        MultiFrequency([])
    with pytest.raises(ValueError, match="unknown parameter"):
        MultiFrequency([{"amplitude": 1.0, "frequency": 1.0, "bogus": 2}])
    with pytest.raises(ValueError, match="empty"):
        MultiFrequency([{}])
    with pytest.raises(ValueError, match=r"needs \['amplitude'\]"):
        MultiFrequency([{"frequency": 1.0}])
    with pytest.raises(TypeError, match="component 0"):
        MultiFrequency(["amplitude=1"])
    with pytest.raises(TypeError, match="sequence"):
        MultiFrequency({"amplitude": 1.0, "frequency": 1.0})
    with pytest.raises(TypeError, match="plain number"):
        Waveform.from_dict(
            {
                "kind": "multi_frequency",
                "components": [{"amplitude": "1", "frequency": 1.0}],
            }
        )
    # negative amplitudes and times are allowed
    assert RF(-1.0, 1.0, -0.5).amplitude == -1.0
    assert Pulse(-1.0, -3.0, -2.0).t_start == -3.0
    assert Ramp(-2.0, -1.0, -3.0, -2.0).end == -1.0


def test_waveform_levels_are_in_the_unit_of_the_condition():
    wave = RF(amplitude=1.0, frequency=1.0, phase=0.0)
    assert Dirichlet(wave).evaluate(t=0.25) == pytest.approx(1.0)
    assert Dirichlet(wave, unit="kV").evaluate(t=0.25) == pytest.approx(1000.0)
    assert Neumann(wave).evaluate(t=0.25) == pytest.approx(1.0)
    dcrf = DCRF(level=1.0, amplitude=1.0, frequency=1.0)
    assert Dirichlet(dcrf, unit="kV").evaluate(t=0.0) == pytest.approx(1000.0)
    assert Dirichlet(dcrf, unit="kV").evaluate(t=0.25) == pytest.approx(2000.0)
    ramp = Ramp(start=1.0, end=3.0, t_start=0.0, t_end=1.0)
    assert Dirichlet(ramp, unit="kV").evaluate(t=0.5) == pytest.approx(2000.0)
    pulse = Pulse(amplitude=2.0, t_start=0.0, t_end=1.0)
    assert Dirichlet(pulse, unit="kV").evaluate(t=0.5) == pytest.approx(2000.0)
    assert Dirichlet(pulse, unit="kV").evaluate(t=2.0) == 0.0


def _waveform_case(face):
    return Case(
        domain=Domain(ndim=2, upper_bound=1.0),
        field_bcs=FieldBCs(x=face, y=Periodic()),
        particle_bcs=ParticleBCs(x="kill", y="periodic"),
        species=[Species("e-")],
    )


@pytest.mark.parametrize(
    ("waveform", "kind"),
    [
        (DC(1.0), "dc"),
        (RF(amplitude=1.0, frequency=1.0), "rf"),
        (DCRF(level=1.0, amplitude=1.0, frequency=1.0), "dcrf"),
        (MultiFrequency([RF(1.0, 1.0)]), "multi_frequency"),
        (Pulse(1.0, 0.0, 1.0), "pulse"),
        (Ramp(0.0, 1.0, 0.0, 1.0), "ramp"),
    ],
)
def test_capabilities_name_the_supported_waveforms(waveform, kind):
    wave = Dirichlet(waveform)
    assert value_kind(waveform) == "waveform"
    default = Capabilities(code="any")
    assert "waveform" in default.field_values
    assert default.waveforms == (
        "dc",
        "rf",
        "dcrf",
        "multi_frequency",
        "pulse",
        "ramp",
    )
    assert default.problems(_waveform_case(wave)) == []

    code = Capabilities(code="rf only", waveforms=("dc", "rf"))
    assert code.waveforms == ("dc", "rf")
    if kind in ("dc", "rf"):
        assert code.problems(_waveform_case(wave)) == []
    else:
        assert code.problems(_waveform_case(wave)) == [
            f"field boundary x/min: a {kind} waveform",
            f"field boundary x/max: a {kind} waveform",
        ]

    no_waveform = Capabilities(code="static", field_values="constant")
    assert no_waveform.problems(_waveform_case(wave)) == [
        "field boundary x/min: a value given as waveform",
        "field boundary x/max: a value given as waveform",
    ]


def test_capabilities_refuse_unknown_and_non_string_names():
    with pytest.raises(ValueError, match=r"waveforms: unknown \['sawtooth'\]"):
        Capabilities(code="x", waveforms=("sawtooth",))
    for kwargs in [
        {"waveforms": None},
        {"waveforms": {}},
        {"waveforms": ("dc", 1)},
        {"waveforms": "sawtooth"},
        {"field_values": None},
        {"field_values": {}},
        {"coordinates": 1},
        {"particle_bcs": None},
        {"ndim": None},
        {"ndim": {"x": 2}},
    ]:
        with pytest.raises(ValueError):
            Capabilities(code="x", **kwargs)
