"""What a run records: one interval, the product names and the place."""

import pytest

from plasma_params import Case, Domain, Output
from plasma_params.testing import assert_roundtrip


def test_the_defaults_record_everything_every_step_in_memory():
    output = Output()
    assert (output.path, output.every, output.products) == (None, 1, None)
    assert output.to_dict() == {"every": 1}
    assert_roundtrip(output)


def test_the_file_form_holds_the_given_settings():
    output = Output(path="run", every=10.0, products=["phi", "density"])
    assert output.every == 10
    assert output.products == ("phi", "density")
    assert output.to_dict() == {
        "every": 10,
        "path": "run",
        "products": ["phi", "density"],
    }
    assert_roundtrip(output)
    assert_roundtrip(Output(products=[]))


def test_records_at_the_start_the_interval_and_the_end():
    output = Output(every=4)
    assert [s for s in range(11) if output.records(s, 10)] == [0, 4, 8, 10]


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"every": 0}, ValueError, "every must be >= 1"),
        ({"every": 2.5}, ValueError, "whole number of steps"),
        ({"every": True}, ValueError, "whole number of steps"),
        ({"path": ""}, ValueError, "path is a directory"),
        ({"products": "phi"}, TypeError, "list of names"),
        ({"products": ["phi", ""]}, ValueError, "non-empty names"),
        ({"products": ["phi", "phi"]}, ValueError, r"named twice: \['phi'\]"),
    ],
)
def test_bad_settings_are_refused(kwargs, error, match):
    with pytest.raises(error, match=match):
        Output(**kwargs)


def test_a_case_holds_the_output_group():
    case = Case.from_dict(
        {"domain": {"ndim": 1}, "output": {"every": 5, "products": ["phi"]}}
    )
    assert case.output == Output(every=5, products=["phi"])
    assert case.to_dict()["output"] == {"every": 5, "products": ["phi"]}
    assert Case(domain=Domain()).output is None
    with pytest.raises(ValueError, match="unknown parameter"):
        Case.from_dict({"domain": {"ndim": 1}, "output": {"evry": 5}})
