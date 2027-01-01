"""The plasma scales and the resolution criteria."""

import math

import pytest

from plasma_params import InitialLoading, Species
from plasma_params.constants import (
    ELECTRON_MASS,
    ELECTRON_VOLT,
    ELEMENTARY_CHARGE,
    SPEED_OF_LIGHT,
)
from plasma_params.scales import (
    ResolutionIssue,
    ResolutionResult,
    alfven_speed,
    beta,
    bohm_speed,
    coulomb_logarithm,
    cyclotron_frequency,
    debye_length,
    gyroradius,
    lower_hybrid_frequency,
    mean_free_path,
    plasma_frequency,
    plasma_parameter,
    resolution_issues,
    resolution_report,
    sheath_width,
    total_debye_length,
    upper_hybrid_frequency,
)

ELECTRONS = Species("e-", number_density="1e16 m^-3", temperature="2 eV")


#: PlasmaPy before 2025 (the one Python 3.10 gets) uses the CODATA 2018 constants, which differ
#: from ours (2022) by about 1e-9 relative
CODATA_REL = 1e-8


@pytest.mark.slow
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
    assert _criteria(magnetised) == {
        ("cyclotron_frequency", "e-"),
        ("gyroradius", "e-"),
    }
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


def test_the_report_lists_every_criterion_with_a_status():
    from plasma_params.scales import resolution_report

    # lambda_D = 105 um, omega_pe = 5.6e9 rad/s, v_th = 5.9e5 m/s: all resolved
    results = resolution_report([ELECTRONS], dx=5e-5, dt=1e-11)
    assert {(r.criterion, r.species) for r in results} == {
        ("debye_length", ""),
        ("plasma_frequency", "e-"),
        ("particle_cfl", "e-"),
    }
    assert all(r.status == "pass" for r in results)
    by_criterion = {r.criterion: r for r in results}
    assert by_criterion["debye_length"].value == pytest.approx(
        5e-5 / ELECTRONS.debye_length
    )
    assert by_criterion["debye_length"].limit == 1.0
    assert "pass" in by_criterion["debye_length"].message
    # the relation is the true one, also where the criterion holds
    assert " <= " in by_criterion["debye_length"].message
    assert isinstance(by_criterion["debye_length"], ResolutionResult)


def test_the_status_is_pass_warning_or_failure_at_the_limits():
    from plasma_params.scales import resolution_report

    omega_dt = ELECTRONS.plasma_frequency * 1e-11

    def status(frequency_limit: float) -> str:
        report = resolution_report(
            [ELECTRONS], dx=5e-5, dt=1e-11, frequency_limit=frequency_limit
        )
        return next(r for r in report if r.criterion == "plasma_frequency").status

    assert status(omega_dt / 0.5) == "pass"  # exactly half the limit: still a pass
    assert status(omega_dt / 0.6) == "warning"
    assert status(omega_dt) == "warning"  # exactly at the limit: not a failure
    assert status(omega_dt * 0.999) == "failure"


def test_the_markers_criterion_warns_up_to_twice_its_lower_limit():
    from plasma_params.scales import resolution_report

    def status(particles_per_cell: int) -> str:
        species = Species(
            "e-",
            number_density="1e16 m^-3",
            temperature="2 eV",
            particles_per_cell=particles_per_cell,
        )
        report = resolution_report([species], dx=[1e-4, 1e-4], dt=1e-12, ndim=2)
        return next(r for r in report if r.criterion == "debye_markers").status

    # 1.105 * particles_per_cell markers per Debye length^2
    assert status(4) == "failure"
    assert status(10) == "warning"
    assert status(18) == "warning"  # just below twice the limit of 10
    assert status(19) == "pass"


def test_the_report_adds_the_cyclotron_and_light_cfl_rows():
    from plasma_params.scales import resolution_report

    def row(report, criterion: str):
        return [r for r in report if r.criterion == criterion]

    magnetised = resolution_report([ELECTRONS], dx=5e-5, dt=1e-11, magnetic_field=0.1)
    cyclotron = row(magnetised, "cyclotron_frequency")
    assert len(cyclotron) == 1
    assert cyclotron[0].status == "warning"
    assert cyclotron[0].value == pytest.approx(
        ELECTRONS.cyclotron_frequency(0.1) * 1e-11
    )
    assert not row(
        resolution_report([ELECTRONS], dx=5e-5, dt=1e-11), "cyclotron_frequency"
    )
    em = resolution_report([ELECTRONS], dx=1e-3, dt=2e-12, electromagnetic=True, ndim=2)
    courant = row(em, "light_cfl")
    assert len(courant) == 1 and courant[0].status == "warning"
    assert courant[0].value == pytest.approx(299792458.0 * 2e-12 * math.sqrt(2) / 1e-3)
    assert (
        row(
            resolution_report(
                [ELECTRONS], dx=1e-3, dt=1e-12, electromagnetic=True, ndim=2
            ),
            "light_cfl",
        )[0].status
        == "pass"
    )


def test_resolution_issues_are_the_failures_of_the_report():
    from plasma_params.scales import resolution_report

    kwargs = {"dx": 2e-4, "dt": 1e-10}
    report = resolution_report([ELECTRONS], **kwargs)
    failures = [
        ResolutionIssue(r.criterion, r.species, r.value, r.limit)
        for r in report
        if r.status == "failure"
    ]
    assert resolution_issues([ELECTRONS], **kwargs) == failures
    assert failures


def test_the_warning_fraction_must_be_in_the_open_unit_interval():
    from plasma_params.scales import resolution_report

    for fraction in (0.0, 1.0, -0.5, 1.5):
        with pytest.raises(ValueError, match="warning_fraction"):
            resolution_report([ELECTRONS], dx=5e-5, dt=1e-11, warning_fraction=fraction)


def test_cylindrical_cell_volumes_use_the_radial_axis():
    from plasma_params.scales import cell_volume

    assert cell_volume([1.0, 2.0]) == pytest.approx(2.0)
    # shell from r=0 to r=1 over length 2 m: pi * 1^2 * 2
    assert cell_volume([0.5, 2.0], radial_axis=0, radial_bounds=(0.0, 0.5)) == (
        pytest.approx(math.pi * 0.25 * 2.0)
    )
    assert cell_volume(
        [2.0, 0.5], radial_axis=1, radial_bounds=(1.0, 1.5)
    ) == pytest.approx(math.pi * (1.5**2 - 1.0) * 2.0)
    with pytest.raises(ValueError, match=r"radial_axis is one of 0\.\.1"):
        cell_volume([1.0, 2.0], radial_axis=2, radial_bounds=(0.0, 1.0))
    with pytest.raises(ValueError, match="needs radial_bounds"):
        cell_volume([1.0, 2.0], radial_axis=0)
    with pytest.raises(ValueError, match="0 <= r_lo < r_hi"):
        cell_volume([1.0, 2.0], radial_axis=0, radial_bounds=(1.0, 1.0))
    with pytest.raises(ValueError, match="0 <= r_lo < r_hi"):
        cell_volume([1.0, 2.0], radial_axis=0, radial_bounds=(-1.0, 1.0))
    with pytest.raises(ValueError, match="spacings needs 2 values"):
        cell_volume([1.0, 2.0, 3.0], ndim=2)


def test_resolution_report_takes_a_cylindrical_cell_volume():
    species = Species(
        "e-",
        number_density="1e16 m^-3",
        temperature="2 eV",
        particles_per_cell=10,
    )
    cartesian = resolution_report([species], dx=[1e-4, 1e-4], dt=1e-12, ndim=2)
    cylindrical = resolution_report(
        [species],
        dx=[1e-4, 1e-4],
        dt=1e-12,
        ndim=2,
        radial_axis=1,
        radial_bounds=(1.0, 1.0001),
    )
    expected = math.pi * (1.0001**2 - 1.0**2) * 1e-4
    cart_value = next(r.value for r in cartesian if r.criterion == "debye_markers")
    cyl_value = next(r.value for r in cylindrical if r.criterion == "debye_markers")
    assert cyl_value / cart_value == pytest.approx(1e-8 / expected)
    with pytest.raises(ValueError, match=r"radial_axis is one of 0\.\.1"):
        resolution_report(
            [species],
            dx=[1e-4, 1e-4],
            dt=1e-12,
            ndim=2,
            radial_axis=2,
            radial_bounds=(0.0, 1.0),
        )
    with pytest.raises(ValueError, match="needs radial_bounds"):
        resolution_report([species], dx=[1e-4, 1e-4], dt=1e-12, ndim=2, radial_axis=0)


def test_the_new_scales_agree_with_plasmapy():
    plasmapy = pytest.importorskip("plasmapy")
    import astropy.units as u
    from astropy.constants import m_p
    from plasmapy.formulary import (
        Alfven_speed,
        Coulomb_logarithm,
        Debye_length,
        Debye_number,
        ion_sound_speed,
    )
    from plasmapy.formulary import beta as pp_beta
    from plasmapy.formulary import gyroradius as pp_gyroradius
    from plasmapy.formulary import lower_hybrid_frequency as pp_lower_hybrid
    from plasmapy.formulary import upper_hybrid_frequency as pp_upper_hybrid

    assert plasmapy
    temperature = 100 * ELECTRON_VOLT
    temperature_q = 100 * u.eV
    n = 1e19
    n_q = 1e19 * u.m**-3
    B = 0.1
    assert gyroradius(1e6, -ELEMENTARY_CHARGE, ELECTRON_MASS, B) == pytest.approx(
        pp_gyroradius(
            B * u.T, "e-", Vperp=1e6 * u.m / u.s, relativistic=False
        ).si.value,
        rel=1e-8,
        abs=0.0,
    )
    assert gyroradius(1e6, ELEMENTARY_CHARGE, m_p.si.value, B) == pytest.approx(
        pp_gyroradius(
            B * u.T, "p+", Vperp=1e6 * u.m / u.s, relativistic=False
        ).si.value,
        rel=1e-8,
        abs=0.0,
    )
    ln_lambda = coulomb_logarithm(
        temperature,
        n,
        ELEMENTARY_CHARGE,
        ELECTRON_MASS,
        ELEMENTARY_CHARGE,
        m_p.si.value,
    )
    assert ln_lambda == pytest.approx(
        Coulomb_logarithm(temperature_q, n_q, ("e-", "p+")), rel=1e-8, abs=0.0
    )
    assert coulomb_logarithm(temperature, n) == pytest.approx(
        Coulomb_logarithm(temperature_q, n_q, ("e-", "e-")), rel=1e-8, abs=0.0
    )
    assert plasma_parameter(n, temperature) == pytest.approx(
        Debye_number(temperature_q, n_q).si.value, rel=1e-8, abs=0.0
    )
    assert plasma_parameter(n, temperature, weight=2.0) == pytest.approx(
        Debye_number(temperature_q, n_q).si.value / 2.0, rel=1e-8, abs=0.0
    )
    assert mean_free_path(1e16, 1e-20) == pytest.approx(1e4, rel=1e-12, abs=0.0)
    assert mean_free_path(1e16, math.pi * 1e-10) == pytest.approx(
        1e-6 / math.pi, rel=1e-12, abs=0.0
    )
    assert bohm_speed(temperature, m_p.si.value) == pytest.approx(
        ion_sound_speed(T_e=temperature_q, T_i=0 * u.K, ion="p+", gamma_e=1).si.value,
        rel=1e-8,
        abs=0.0,
    )
    assert sheath_width(n, temperature) == pytest.approx(
        Debye_length(temperature_q, n_q).si.value, rel=1e-8, abs=0.0
    )
    mass_density = 1.6e-8 * u.kg / u.m**3
    assert alfven_speed(B, mass_density.si.value) == pytest.approx(
        Alfven_speed(B * u.T, mass_density).si.value, rel=1e-8, abs=0.0
    )
    assert beta(n, temperature, B) == pytest.approx(
        pp_beta(temperature_q, n_q, B * u.T).si.value, rel=1e-8, abs=0.0
    )
    assert lower_hybrid_frequency(
        5e19, ELEMENTARY_CHARGE, m_p.si.value, 0.2
    ) == pytest.approx(
        pp_lower_hybrid(0.2 * u.T, n_i=5e19 * u.m**-3, ion="p+").si.value,
        rel=1e-8,
        abs=0.0,
    )
    assert upper_hybrid_frequency(5e19, 0.2) == pytest.approx(
        pp_upper_hybrid(0.2 * u.T, n_e=5e19 * u.m**-3).si.value, rel=1e-8, abs=0.0
    )


def test_the_new_scales_refuse_undefined_and_non_finite_inputs():
    calls = [
        lambda: gyroradius(1e6, ELEMENTARY_CHARGE, ELECTRON_MASS, 0.0),
        lambda: gyroradius(1e6, 0.0, ELECTRON_MASS, 0.1),
        lambda: gyroradius(1e6, ELEMENTARY_CHARGE, 0.0, 0.1),
        lambda: gyroradius(1e6, ELEMENTARY_CHARGE, -ELECTRON_MASS, 0.1),
        lambda: gyroradius(-1.0, ELEMENTARY_CHARGE, ELECTRON_MASS, 0.1),
        lambda: gyroradius(math.nan, ELEMENTARY_CHARGE, ELECTRON_MASS, 0.1),
        lambda: coulomb_logarithm(0.0, 1e19),
        lambda: coulomb_logarithm(-1.0, 1e19),
        lambda: coulomb_logarithm(1.0, 0.0),
        lambda: coulomb_logarithm(1.0, 1e19, 0.0),
        lambda: coulomb_logarithm(1.0, 1e19, ELEMENTARY_CHARGE, 0.0),
        lambda: coulomb_logarithm(1.0, 1e19, relative_speed=-1.0),
        lambda: coulomb_logarithm(math.inf, 1e19),
        lambda: coulomb_logarithm(0.01 * ELECTRON_VOLT, 1e27),
        lambda: coulomb_logarithm(1e6 * ELECTRON_VOLT, 1e10),
        lambda: coulomb_logarithm(
            100 * ELECTRON_VOLT, 1e19, relative_speed=SPEED_OF_LIGHT
        ),
        lambda: plasma_parameter(0.0, 1.0),
        lambda: plasma_parameter(1e19, 0.0),
        lambda: plasma_parameter(1e19, 1.0, 0.0),
        lambda: plasma_parameter(1e19, 1.0, weight=0.0),
        lambda: plasma_parameter(math.nan, 1.0),
        lambda: mean_free_path(0.0, 1e-20),
        lambda: mean_free_path(1e16, 0.0),
        lambda: mean_free_path(1e16, -1e-20),
        lambda: mean_free_path(math.inf, 1e-20),
        lambda: bohm_speed(0.0, ELECTRON_MASS),
        lambda: bohm_speed(1.0, 0.0),
        lambda: bohm_speed(math.nan, ELECTRON_MASS),
        lambda: sheath_width(0.0, 1.0),
        lambda: sheath_width(1e19, 0.0),
        lambda: sheath_width(1e19, 1.0, 0.0),
        lambda: alfven_speed(0.1, 0.0),
        lambda: alfven_speed(0.1, -1.0),
        lambda: alfven_speed(math.inf, 1.0),
        lambda: beta(0.0, 1.0, 0.1),
        lambda: beta(1e19, 0.0, 0.1),
        lambda: beta(1e19, 1.0, 0.0),
        lambda: beta(1e19, math.nan, 0.1),
        lambda: lower_hybrid_frequency(1e19, 0.0, ELECTRON_MASS, 0.1),
        lambda: lower_hybrid_frequency(1e19, ELEMENTARY_CHARGE, 0.0, 0.1),
        lambda: lower_hybrid_frequency(
            1e19, ELEMENTARY_CHARGE, ELECTRON_MASS, math.nan
        ),
        lambda: lower_hybrid_frequency(0.0, ELEMENTARY_CHARGE, ELECTRON_MASS, 0.1),
        lambda: upper_hybrid_frequency(0.0, 0.1),
        lambda: upper_hybrid_frequency(1e19, math.inf),
        lambda: upper_hybrid_frequency(1e19, math.nan),
    ]
    for call in calls:
        with pytest.raises(ValueError):
            call()


def test_the_new_scales_drop_the_charge_sign_and_allow_zero_gyroradius():
    assert gyroradius(1e6, ELEMENTARY_CHARGE, ELECTRON_MASS, 0.1) == gyroradius(
        1e6, -ELEMENTARY_CHARGE, ELECTRON_MASS, 0.1
    )
    assert gyroradius(0.0, ELEMENTARY_CHARGE, ELECTRON_MASS, 0.1) == 0.0
    assert alfven_speed(0.0, 1e-6) == 0.0
    temperature = 100 * ELECTRON_VOLT
    assert plasma_parameter(1e19, temperature, -ELEMENTARY_CHARGE) == plasma_parameter(
        1e19, temperature, ELEMENTARY_CHARGE
    )
    assert sheath_width(1e19, temperature, -ELEMENTARY_CHARGE) == sheath_width(
        1e19, temperature, ELEMENTARY_CHARGE
    )
    assert coulomb_logarithm(
        temperature, 1e19, -ELEMENTARY_CHARGE, ELECTRON_MASS
    ) == coulomb_logarithm(temperature, 1e19, ELEMENTARY_CHARGE, ELECTRON_MASS)
    assert lower_hybrid_frequency(
        1e19, ELEMENTARY_CHARGE, ELECTRON_MASS, 0.1
    ) == lower_hybrid_frequency(1e19, -ELEMENTARY_CHARGE, ELECTRON_MASS, 0.1)


def test_the_hybrid_frequencies_at_zero_field():
    assert lower_hybrid_frequency(1e19, ELEMENTARY_CHARGE, ELECTRON_MASS, 0.0) == 0.0
    assert upper_hybrid_frequency(1e19, 0.0) == plasma_frequency(
        1e19, ELEMENTARY_CHARGE, ELECTRON_MASS
    )


def test_the_coulomb_logarithm_rejects_relativistic_speeds():
    temperature, n = 100 * ELECTRON_VOLT, 1e19
    assert coulomb_logarithm(temperature, n, relative_speed=0.99 * SPEED_OF_LIGHT) > 0.0
    for speed in (SPEED_OF_LIGHT, 2.0 * SPEED_OF_LIGHT):
        with pytest.raises(ValueError, match="speed of light"):
            coulomb_logarithm(temperature, n, relative_speed=speed)
    with pytest.raises(ValueError, match="speed of light"):
        coulomb_logarithm(1e6 * ELECTRON_VOLT, 1e10)
    with pytest.raises(ValueError, match="Coulomb logarithm"):
        coulomb_logarithm(0.01 * ELECTRON_VOLT, 1e27)


def test_the_gyroradius_criterion_passes_warns_and_fails():
    radius = gyroradius(ELECTRONS.thermal_speed, ELECTRONS.charge, ELECTRONS.mass, 1.0)

    def status(dx: float) -> list[str]:
        report = resolution_report([ELECTRONS], dx=dx, dt=1e-13, magnetic_field=1.0)
        return [r.status for r in report if r.criterion == "gyroradius"]

    assert status(0.25 * radius) == ["pass"]
    assert status(0.75 * radius) == ["warning"]
    assert status(1.5 * radius) == ["failure"]
    multi = resolution_report(
        [ELECTRONS],
        dx=[0.25 * radius, 1.5 * radius],
        dt=1e-13,
        ndim=2,
        magnetic_field=1.0,
    )
    row = next(r for r in multi if r.criterion == "gyroradius")
    assert row.value == pytest.approx(1.5, rel=1e-12, abs=0.0)
    issues = resolution_issues(
        [ELECTRONS], dx=1.5 * radius, dt=1e-13, magnetic_field=1.0
    )
    assert [(i.criterion, i.species) for i in issues] == [("gyroradius", "e-")]
    with pytest.raises(ValueError, match="gyroradius_limit"):
        resolution_report([ELECTRONS], dx=1e-4, dt=1e-12, gyroradius_limit=0.0)


def test_a_non_finite_magnetic_field_is_refused_for_a_cold_species():
    cold = Species("e-", number_density="1e16 m^-3", temperature="0 K")
    for magnetic_field in (math.nan, math.inf):
        with pytest.raises(ValueError, match="magnetic_field"):
            resolution_report(
                [cold],
                dx=1e-4,
                dt=1e-12,
                magnetic_field=magnetic_field,
            )


def test_the_gyroradius_criterion_is_absent_at_zero_field_or_for_a_neutral():
    def criteria(species, magnetic_field):
        report = resolution_report(
            species, dx=1e-4, dt=1e-12, magnetic_field=magnetic_field
        )
        return {r.criterion for r in report}

    assert "gyroradius" not in criteria([ELECTRONS], 0.0)
    assert "gyroradius" in criteria([ELECTRONS], 0.1)
    neutral = Species("Ar", temperature="0.03 eV")
    assert "gyroradius" not in criteria([neutral], 0.1)
    assert "cyclotron_frequency" not in criteria([neutral], 0.1)
    cold = Species("e-", number_density="1e16 m^-3", temperature="0 K")
    assert "gyroradius" not in criteria([cold], 0.1)
