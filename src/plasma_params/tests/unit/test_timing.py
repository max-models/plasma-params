"""The time axis of a run: two of dt, t_end and num_steps."""

import numpy as np
import pytest

from plasma_params import Timing
from plasma_params.testing import assert_roundtrip
from plasma_params.timing import steps_to_reach


def test_any_two_give_the_third():
    assert Timing(dt="1 ps", t_end="10 ns").num_steps == 10000
    assert Timing(t_end="10 ns", num_steps=1000).dt == pytest.approx(1e-11)
    assert Timing(dt="1 ps", num_steps=500).t_end == pytest.approx(5e-10)
    # the last step passes t_end when dt does not divide it
    assert Timing(dt=3.0, t_end=10.0).num_steps == 4
    assert Timing(dt=1e-12, t_end=0.0).num_steps == 0
    timing = Timing(dt=0.1, num_steps=3)
    assert timing.times() == pytest.approx([0.1, 0.2, 0.3])
    assert_roundtrip(Timing(t_end="10 ns", num_steps=7))


def test_all_three_must_agree():
    assert Timing(dt=1.0, t_end=10.0, num_steps=10).num_steps == 10
    with pytest.raises(ValueError, match="takes 10 steps, not num_steps = 9"):
        Timing(dt=1.0, t_end=10.0, num_steps=9)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "two of dt, t_end and num_steps, got none"),
        ({"dt": 1.0}, r"got \['dt'\]"),
        ({"dt": 0.0, "num_steps": 1}, "dt must be > 0"),
        ({"t_end": -1.0, "num_steps": 1}, "t_end must be >= t_start"),
        (
            {"t_start": -1.0, "dt": 1.0, "num_steps": 1},
            "t_start must be finite and >= 0",
        ),
        ({"t_start": 2.0, "t_end": 1.0, "dt": 1.0}, "t_end must be >= t_start = 2.0"),
        ({"dt": 1.0, "num_steps": -1}, "num_steps must be >= 0"),
        ({"dt": 1.0, "num_steps": 1.5}, "integer"),
        ({"t_end": 1.0, "num_steps": 0}, "zero steps"),
    ],
)
def test_invalid_timings(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Timing(**kwargs)


def test_rounding_of_the_number_of_steps():
    assert steps_to_reach(0.3, 0.1) == 3  # 2.9999999999999996
    assert steps_to_reach(0.31, 0.1) == 4


def test_a_restart_starts_at_t_start():
    timing = Timing(dt="1 ps", t_start="5 ns", t_end="10 ns")
    assert timing.num_steps == 5000
    assert timing.duration == pytest.approx(5e-9)
    assert timing.times()[0] == pytest.approx(5e-9 + 1e-12)
    assert timing.times()[-1] == pytest.approx(1e-8)
    assert Timing(t_start=1.0, t_end=3.0, num_steps=4).dt == pytest.approx(0.5)
    assert Timing(t_start=1.0, dt=0.5, num_steps=4).t_end == pytest.approx(3.0)
    assert Timing(t_start=1.0, t_end=1.0, dt=0.5).num_steps == 0
    assert_roundtrip(timing)
    assert "t_start" in timing.to_dict()
    assert "t_start" not in Timing(dt=1.0, num_steps=2).to_dict()


def test_times_is_an_array():
    times = Timing(dt=0.1, num_steps=3).times()
    assert isinstance(times, np.ndarray) and times.shape == (3,)
    assert Timing(dt=0.1, num_steps=0).times().shape == (0,)


def test_steps_lost_in_floating_point_after_t_start():
    with pytest.raises(ValueError, match="lost in floating point: give t_end"):
        Timing(dt=1e-30, t_start=1.0, num_steps=5)
