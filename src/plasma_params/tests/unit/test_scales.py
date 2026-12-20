"""The plasma scales and the resolution criteria."""

import math

import pytest

from plasma_params import InitialLoading, Species
from plasma_params.constants import ELECTRON_MASS, ELECTRON_VOLT, ELEMENTARY_CHARGE
from plasma_params.scales import (
    ResolutionIssue,
    cyclotron_frequency,
    debye_length,
    plasma_frequency,
    resolution_issues,
    total_debye_length,
)

ELECTRONS = Species("e-", number_density="1e16 m^-3", temperature="2 eV")


#: PlasmaPy before 2025 (the one Python 3.10 gets) uses the CODATA 2018 constants, which differ
#: from ours (2022) by about 1e-9 relative
CODATA_REL = 1e-8


def test_the_scales_agree_with_plasmapy():
    plasmapy = pytest.importorskip("plasmapy")
    import astropy.units as u
    from plasmapy.formulary import Debye_length, gyrofrequency
    from plasmapy.formulary import plasma_frequency as pp_plasma_frequency

    n, temperature = 1e16 * u.m**-3, 2 * u.eV
    assert plasmapy
    assert ELECTRONS.debye_length == pytest.approx(
        Debye_length(temperature, n).si.value, rel=CODATA_REL
    )
    assert ELECTRONS.plasma_frequency == pytest.approx(
        pp_plasma_frequency(n, "e-").si.value, rel=CODATA_REL
    )
    ions = Species("Ar+")
    assert ions.cyclotron_frequency(0.1) == pytest.approx(
        gyrofrequency(0.1 * u.T, "Ar+").si.value, rel=CODATA_REL
    )
    assert ELECTRONS.cyclotron_frequency(-0.1) == pytest.approx(
        gyrofrequency(0.1 * u.T, "e-").si.value, rel=CODATA_REL
    )


def test_the_scales_of_numbers():
    assert debye_length(1e16, 2 * ELECTRON_VOLT) == pytest.approx(1.0513e-4, rel=1e-4)
    assert debye_length(0.0, ELECTRON_VOLT) == math.inf
    assert debye_length(1e16, 0.0) == 0.0
    assert plasma_frequency(1e16, -ELEMENTARY_CHARGE, ELECTRON_MASS) == pytest.approx(
        5.641e9, rel=1e-3
    )
    assert cyclotron_frequency(-ELEMENTARY_CHARGE, ELECTRON_MASS, 0.1) == pytest.approx(
        1.7588e10, rel=1e-4
    )


def test_the_total_debye_length_leaves_out_cold_and_neutral_species():
    ions = Species("Ar+", number_density="1e16 m^-3", temperature="2 eV")
    both = total_debye_length([ELECTRONS, ions])
    assert both == pytest.approx(ELECTRONS.debye_length / math.sqrt(2))
    cold = Species("Ar+", number_density="1e16 m^-3")
    neutral = Species("Ar", number_density="1e20 m^-3", temperature="0.03 eV")
    empty = Species("p+", temperature="1 eV")
    assert total_debye_length([ELECTRONS, cold, neutral, empty]) == pytest.approx(
        ELECTRONS.debye_length
    )
    assert total_debye_length([cold, neutral]) is None
    assert total_debye_length([]) is None


def _criteria(issues):
    return {(issue.criterion, issue.species) for issue in issues}


def test_a_resolved_run_has_no_issues():
    # lambda_D = 105 um, omega_pe = 5.6e9 rad/s, v_th = 5.9e5 m/s
    assert resolution_issues([ELECTRONS], dx=5e-5, dt=1e-11) == []


def test_each_criterion():
    issues = resolution_issues([ELECTRONS], dx=2e-4, dt=1e-10)
    assert _criteria(issues) == {("debye_length", ""), ("plasma_frequency", "e-")}
    debye = next(i for i in issues if i.criterion == "debye_length")
    assert debye.value == pytest.approx(2e-4 / ELECTRONS.debye_length)
    assert "debye_length" in debye.message and ">" in debye.message
    magnetised = resolution_issues([ELECTRONS], dx=5e-5, dt=1e-11, magnetic_field=0.2)
    assert _criteria(magnetised) == {("cyclotron_frequency", "e-")}
    em = resolution_issues([ELECTRONS], dx=1e-3, dt=1e-11, electromagnetic=True, ndim=2)
    courant = next(i for i in em if i.criterion == "light_cfl")
    assert courant.value == pytest.approx(299792458.0 * 1e-11 * math.sqrt(2) / 1e-3)


def test_the_particle_cfl_counts_the_drift():
    beam = Species(
        "e-",
        number_density="1e10 m^-3",
        temperature="1 eV",
        loading=InitialLoading(drift=["1e7 m/s"]),
    )
    issues = resolution_issues([beam], dx=1e-3, dt=1e-10)
    cfl = next(i for i in issues if i.criterion == "particle_cfl")
    assert cfl.value == pytest.approx((1e7 + beam.thermal_speed) * 1e-10 / 1e-3)
    neutral = Species("Ar", temperature="300 K")
    assert resolution_issues([neutral], dx=1e-9, dt=1e-6)[0].criterion == "particle_cfl"


def test_markers_per_debye_length():
    few = Species(
        "e-", number_density="1e16 m^-3", temperature="2 eV", particles_per_cell=4
    )
    issues = resolution_issues([few], dx=[1e-4, 1e-4], dt=1e-12, ndim=2)
    markers = next(i for i in issues if i.criterion == "debye_markers")
    assert markers.value == pytest.approx(4 * few.debye_length**2 / 1e-8)
    assert "<" in markers.message and "species 'e-'" in markers.message
    assert resolution_issues([few], dx=1e-5, dt=1e-12, debye_markers_limit=1.0) == []


def test_limits_are_arguments():
    issues = resolution_issues([ELECTRONS], dx=5e-5, dt=1e-11, frequency_limit=0.01)
    assert issues == [
        ResolutionIssue(
            "plasma_frequency", "e-", ELECTRONS.plasma_frequency * 1e-11, 0.01
        )
    ]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dx": 1e-4, "dt": 0.0}, "dt must be finite and > 0"),
        ({"dx": [1e-4, 1e-4], "dt": 1e-12}, "dx needs 1 or 1 values"),
        ({"dx": -1.0, "dt": 1e-12}, "dx must be finite and > 0"),
    ],
)
def test_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        resolution_issues([ELECTRONS], **kwargs)


def test_the_scales_take_arrays_elementwise():
    import numpy as np

    from plasma_params.constants import ELECTRON_MASS, ELECTRON_VOLT
    from plasma_params.scales import debye_length, plasma_frequency

    density = np.array([1e16, 0.0, 4e16])
    lengths = debye_length(density, 2 * ELECTRON_VOLT)
    assert lengths[0] == pytest.approx(debye_length(1e16, 2 * ELECTRON_VOLT))
    assert lengths[1] == np.inf
    assert lengths[2] == pytest.approx(lengths[0] / 2)
    frequencies = plasma_frequency(density, -ELEMENTARY_CHARGE, ELECTRON_MASS)
    assert frequencies[2] == pytest.approx(2 * frequencies[0])
    assert frequencies[1] == 0.0
    # numpy scalars stay numbers
    assert debye_length(np.float64(0.0), 1.0) == math.inf
    # species combine as 1 / lambda^2 = sum 1 / lambda_s^2
    hot, cold = debye_length(1e16, 2 * ELECTRON_VOLT), debye_length(1e16, ELECTRON_VOLT)
    combined = (hot**-2 + cold**-2) ** -0.5
    assert combined < cold


def test_the_scales_take_cupy_arrays():
    # CuPy 14 arrays have no __array_namespace__: the namespace is their module
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001  (no driver or no device)
        pytest.skip("no CUDA device")
    density = cupy.asarray([1e16, 0.0])
    lengths = debye_length(density, 2 * ELECTRON_VOLT)
    assert isinstance(lengths, cupy.ndarray)
    assert float(lengths[0]) == pytest.approx(debye_length(1e16, 2 * ELECTRON_VOLT))
    assert float(lengths[1]) == math.inf
