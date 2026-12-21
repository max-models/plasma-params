"""The random numbers of a run: `RandomParams`."""

import json

import pytest

from plasma_params import Case, Domain, Generator, RandomParams
from plasma_params.testing import assert_roundtrip


def test_seeded_streams_repeat_and_offsets_differ():
    params = RandomParams(seed=7, generator="PCG64")
    assert params.generator is Generator.PCG64
    assert params.rng().random() == params.rng().random()
    assert params.rng(1).random() != params.rng().random()
    assert_roundtrip(params)
    assert RandomParams(seed=None).seed is None
    assert RandomParams(seed=3.0).seed == 3


def test_generator_enum_round_trips_as_plain_names(tmp_path):
    params = RandomParams(generator=Generator.PCG64)
    data = params.to_dict()
    assert data["generator"] == "PCG64"
    assert type(data["generator"]) is str
    assert RandomParams.from_dict(data) == params
    assert RandomParams.from_dict(data).generator is Generator.PCG64
    assert RandomParams.from_dict(json.loads(json.dumps(data))) == params

    case = Case(domain=Domain(), random=params)
    path = case.to_file(tmp_path / "case.yml")
    assert "generator: PCG64" in path.read_text()
    loaded = Case.from_file(path)
    assert loaded == case
    assert loaded.random.generator is Generator.PCG64


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"seed": -1}, ">= 0"),
        ({"seed": 1.5}, "integer"),
        ({"seed": True}, "integer"),
        ({"generator": "LCG"}, "generator is one of"),
        ({"generator": 3}, "generator is one of"),
    ],
)
def test_invalid_random_params(kwargs, match):
    with pytest.raises(ValueError, match=match):
        RandomParams(**kwargs)
