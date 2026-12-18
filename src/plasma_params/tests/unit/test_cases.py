"""The shared case files: each reads into a consistent Case and writes back the same."""

import pytest
import yaml

from plasma_params import Case, Output, UniformGrid
from plasma_params.cases import case_file
from plasma_params.scales import plasma_frequency


def read(name):
    return Case.from_dict(yaml.safe_load(case_file(name).read_text()))


def test_the_two_stream_case():
    case = read("two_stream")
    assert isinstance(case.domain, UniformGrid)
    assert case.domain.num_gridpoints == (64, 64)
    assert case.field_bcs.periodic_axes == (True, True)
    assert case.domain.node_spacing(case.field_bcs) == pytest.approx((1 / 64, 1 / 64))
    electrons = [s for s in case.species if s.is_electron]
    assert [s.name for s in electrons] == ["beam_right", "beam_left"]
    total = sum(s.number_density for s in electrons)
    omega_pe = plasma_frequency(total, electrons[0].charge, electrons[0].mass)
    assert omega_pe * case.timing.dt == pytest.approx(0.1, rel=2e-3)
    drifts = [s.loading.drift_of(2)[0] for s in electrons]
    assert drifts == pytest.approx([1e7, -1e7])
    assert case.output == Output(every=50, products=["potential", "number_density"])
    assert Case.from_dict(case.to_dict()) == case


def test_an_unknown_case_names_the_known_ones():
    with pytest.raises(FileNotFoundError, match=r"the cases are \['two_stream'\]"):
        case_file("three_stream")


def test_a_case_with_a_uniform_grid_reads_back():
    case = Case(domain=UniformGrid(ndim=2, upper_bound="1 cm", num_gridpoints=[9, 5]))
    assert Case.from_dict(case.to_dict()) == case
