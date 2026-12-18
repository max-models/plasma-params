"""The random numbers of a run: `RandomParams`."""

import pytest

from plasma_params import RandomParams
from plasma_params.testing import assert_roundtrip


def test_seeded_streams_repeat_and_offsets_differ():
    params = RandomParams(seed=7, generator="PCG64")
    assert params.rng().random() == params.rng().random()
    assert params.rng(1).random() != params.rng().random()
    assert_roundtrip(params)
    assert RandomParams(seed=None).seed is None
    assert RandomParams(seed=3.0).seed == 3


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"seed": -1}, ">= 0"),
        ({"seed": 1.5}, "integer"),
        ({"seed": True}, "integer"),
        ({"generator": "LCG"}, "generator is one of"),
    ],
)
def test_invalid_random_params(kwargs, match):
    with pytest.raises(ValueError, match=match):
        RandomParams(**kwargs)
