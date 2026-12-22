"""Run metadata written next to a case file by ``Case.to_file(provenance=...)``."""

import pytest
import yaml

from plasma_params import Case, Domain, Timing

PROVENANCE = {
    "code": "picnic",
    "code_version": "0.3.0",
    "plasma_params_version": "0.2.0",
    "git_hash": "0123456789abcdef",
    "date": "2026-12-22T11:30:00Z",
}


def case():
    return Case(
        domain=Domain(ndim=1, upper_bound="1 cm"),
        timing=Timing(dt="1 ps", num_steps=10),
    )


def test_to_file_writes_the_provenance_next_to_the_case(tmp_path):
    path = tmp_path / "run.yaml"
    case().to_file(path, provenance=PROVENANCE)
    provenance_path = tmp_path / "run.provenance.yaml"
    assert provenance_path.is_file()
    assert yaml.safe_load(provenance_path.read_text()) == PROVENANCE
    assert Case.from_file(path) == case()
    # the provenance file does not alter the case's own validation or round trip
    assert Case.from_file(path).to_dict() == case().to_dict()
    assert Case.from_dict(case().to_dict()) == case()


def test_to_file_without_provenance_writes_no_provenance_file(tmp_path):
    path = tmp_path / "run.yaml"
    case().to_file(path)
    assert not (tmp_path / "run.provenance.yaml").exists()


def test_the_date_is_optional(tmp_path):
    provenance = {key: value for key, value in PROVENANCE.items() if key != "date"}
    path = tmp_path / "run.yaml"
    case().to_file(path, provenance=provenance)
    written = yaml.safe_load((tmp_path / "run.provenance.yaml").read_text())
    assert written == provenance
    assert "date" not in written


@pytest.mark.parametrize(
    ("date", "ok"),
    [
        ("2026-12-22T11:30:00Z", True),
        ("2026-12-22T11:30:00+00:00", True),
        ("2026-12-22T11:30:00.123Z", True),
        ("2026-12-22T11:30:00", False),
        ("2026-12-22T11:30:00+01:00", False),
        ("2026-12-22", True),
        ("yesterday", False),
    ],
)
def test_the_date_must_be_iso_8601_utc(tmp_path, date, ok):
    path = tmp_path / "run.yaml"
    provenance = {**PROVENANCE, "date": date}
    if ok:
        case().to_file(path, provenance=provenance)
        assert (
            yaml.safe_load((tmp_path / "run.provenance.yaml").read_text()) == provenance
        )
    else:
        with pytest.raises(ValueError, match="date"):
            case().to_file(path, provenance=provenance)


@pytest.mark.parametrize(
    ("provenance", "match"),
    [
        (["not", "a", "mapping"], "mapping"),
        ("not a mapping", "mapping"),
        ({**PROVENANCE, "extra": "no"}, "unknown provenance"),
        (
            {key: value for key, value in PROVENANCE.items() if key != "git_hash"},
            "git_hash",
        ),
        (
            {key: value for key, value in PROVENANCE.items() if key != "code"},
            "code",
        ),
        (
            {key: value for key, value in PROVENANCE.items() if key != "code_version"},
            "code_version",
        ),
        (
            {
                key: value
                for key, value in PROVENANCE.items()
                if key != "plasma_params_version"
            },
            "plasma_params_version",
        ),
        ({**PROVENANCE, "git_hash": 123}, "non-empty string"),
        ({**PROVENANCE, "git_hash": ""}, "non-empty string"),
        ({**PROVENANCE, "git_hash": object()}, "non-empty string"),
        ({**PROVENANCE, "date": ["2026-12-22T11:30:00Z"]}, "non-empty string"),
    ],
)
def test_invalid_provenance_is_refused_before_writing(tmp_path, provenance, match):
    path = tmp_path / "run.yaml"
    with pytest.raises(ValueError, match=match):
        case().to_file(path, provenance=provenance)
    assert not path.exists()
    assert not (tmp_path / "run.provenance.yaml").exists()


def test_a_failed_write_leaves_no_case_without_its_metadata(tmp_path):
    path = tmp_path / "run.yaml"
    (tmp_path / "run.provenance.yaml").mkdir()
    with pytest.raises(OSError):
        case().to_file(path, provenance=PROVENANCE)
    assert not path.exists()
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob(".*.tmp"))
