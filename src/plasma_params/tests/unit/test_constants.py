"""The physical constants are defined once, in `plasma_params.constants`."""

import math
from pathlib import Path

import pytest

from plasma_params import constants

PACKAGE = Path(constants.__file__).parent


@pytest.mark.parametrize(
    "literal", ["1.602176634", "8.8541878188", "1.380649", "299792458"]
)
def test_no_module_has_its_own_copy_of_a_constant(literal):
    copies = [
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*.py")
        if "tests" not in path.parts and literal in path.read_text()
    ]
    assert copies == ["constants.py"]


def test_the_constants_agree_with_astropy():
    from astropy import constants as c

    assert constants.VACUUM_PERMITTIVITY == pytest.approx(c.eps0.si.value, rel=1e-9)
    assert constants.BOLTZMANN_CONSTANT == c.k_B.si.value
    assert constants.ELECTRON_MASS == pytest.approx(c.m_e.si.value, rel=1e-9)
    assert constants.SPEED_OF_LIGHT == c.c.si.value
    assert math.isclose(constants.ELECTRON_VOLT, c.e.si.value)
