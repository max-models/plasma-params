"""The summary of a case: scales, resolution margins and capability problems."""

import importlib.metadata
import math

import pytest

from plasma_params import (
    Axis,
    Capabilities,
    Case,
    Dirichlet,
    Domain,
    FieldBCs,
    Kill,
    ParticleBCs,
    Periodic,
    Species,
    Timing,
    UniformGrid,
)
from plasma_params.capabilities import capabilities_for, named_capabilities
from plasma_params.scales import ResolutionResult, gyroradius, total_debye_length
from plasma_params.summary import CaseSummary, ScaleRow, summarize_species


def _case(**kwargs):
    params = {
        "domain": Domain(ndim=2, upper_bound=["2 cm", "1 cm"]),
        "timing": Timing(dt="10 ps", num_steps=100),
        "species": [
            Species("e-", number_density="1e15 m^-3", temperature="3 eV"),
            Species("Ar+", number_density="1e15 m^-3", temperature="0.03 eV"),
        ],
        "field_bcs": FieldBCs(x=(Dirichlet("1 kV"), Dirichlet(0.0)), y=Periodic()),
        "particle_bcs": ParticleBCs(x="kill", y="periodic"),
    }
    params.update(kwargs)
    return Case(**params)


def test_the_summary_lists_scales_and_margins():
    case = _case()
    summary = case.summary(dx=1e-4, magnetic_field=0.05)
    assert isinstance(summary, CaseSummary)
    assert [row.species for row in summary.scales] == ["e-", "Ar+"]
    assert all(isinstance(row, ScaleRow) for row in summary.scales)
    for row, species in zip(summary.scales, case.species, strict=True):
        assert row.thermal_speed == pytest.approx(species.thermal_speed)
        assert row.debye_length == pytest.approx(species.debye_length)
        assert row.plasma_frequency == pytest.approx(species.plasma_frequency)
        assert row.cyclotron_frequency == pytest.approx(
            species.cyclotron_frequency(0.05)
        )
        assert row.gyroradius == pytest.approx(
            gyroradius(species.thermal_speed, species.charge, species.mass, 0.05)
        )
    assert summary.total_debye_length == pytest.approx(total_debye_length(case.species))
    assert summary.margins == tuple(
        case.resolution_report(dx=1e-4, magnetic_field=0.05)
    )
    assert all(isinstance(margin, ResolutionResult) for margin in summary.margins)
    assert {"pass", "failure"} <= {margin.status for margin in summary.margins}


def test_margins_with_warnings_pass_the_check():
    from plasma_params.cases import case_file

    summary = Case.from_file(case_file("two_stream")).summary(dx=1.5e-3, dt=1e-10)
    assert {margin.status for margin in summary.margins} == {"pass", "warning"}
    assert summary.failed is False


def test_without_a_magnetic_field_the_magnetic_scales_are_absent():
    summary = _case().summary(dx=1e-4)
    assert all(row.cyclotron_frequency is None for row in summary.scales)
    assert all(row.gyroradius is None for row in summary.scales)
    assert "omega_c [rad/s]" in summary.text
    assert "-" in summary.text


def test_the_summary_renders_plain_text_and_html():
    summary = _case().summary(dx=1e-4, magnetic_field=0.05)
    text = summary.text
    assert str(summary) == text
    assert text == summary.text
    assert "Plasma scales" in text and "Resolution margins" in text
    assert "debye_length" in text and "failure" in text
    assert "e-" in text and "Ar+" in text
    assert "total Debye length:" in text
    page = summary.html
    assert summary._repr_html_() == page
    assert page == summary.html
    assert "<table>" in page and "<th>criterion</th>" in page
    assert "<h3>Resolution margins</h3>" in page
    assert "failure" in page and "Ar+" in page
    assert "plasma-params-summary" in page


def test_the_html_escapes_species_and_problem_text():
    case = _case(
        species=[
            Species(name="x<y", mass="1e-25 kg", charge_number=0.0),
        ]
    )
    summary = case.summary(
        dx=1e-4, code=Capabilities(code="<demo>", ndim=2, particle_bcs="periodic")
    )
    assert "x<y" in summary.text and "<demo>" in summary.text
    assert "x&lt;y" in summary.html and "&lt;demo&gt;" in summary.html
    assert "<y>" not in summary.html


def test_no_code_leaves_the_capabilities_out():
    summary = _case().summary(dx=1e-4)
    assert summary.capability_problems is None
    assert summary.code is None
    assert "Capabilities" not in summary.text
    assert "Capabilities" not in summary.html


def test_a_code_lists_its_problems_and_can_support_the_case():
    case = _case()
    periodic = Capabilities(
        code="periodic-2d",
        ndim=2,
        field_bcs="periodic",
        particle_bcs="periodic",
    )
    summary = case.summary(dx=1e-4, code=periodic)
    assert summary.code == "periodic-2d"
    assert summary.capability_problems == tuple(periodic.problems(case))
    assert summary.capability_problems
    assert "Capabilities (periodic-2d)" in summary.text
    assert "field boundary x/min: dirichlet" in summary.text
    assert "<li>field boundary x/min: dirichlet</li>" in summary.html
    assert summary.failed is True
    everything = Capabilities(code="everything", ndim=2)
    supported = case.summary(dx=1e-5, dt=1e-11, code=everything)
    assert supported.capability_problems == ()
    assert "all supported" in supported.text
    assert supported.failed is False


def test_a_code_name_resolves_a_module_attribute(tmp_path, monkeypatch):
    module = tmp_path / "summary_test_profiles.py"
    module.write_text(
        "from plasma_params import Capabilities\n"
        "PROFILE = Capabilities(code='demo', ndim=2, field_bcs='periodic', "
        "particle_bcs='periodic')\n"
        "NOT_A_PROFILE = object()\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    profile = capabilities_for("summary_test_profiles:PROFILE")
    assert isinstance(profile, Capabilities) and profile.code == "demo"
    summary = _case().summary(dx=1e-4, code="summary_test_profiles:PROFILE")
    assert summary.code == "demo"
    assert summary.capability_problems == tuple(profile.problems(_case()))
    with pytest.raises(ValueError, match="unknown code"):
        capabilities_for("summary_test_profiles:MISSING")
    with pytest.raises(ValueError, match="unknown code"):
        capabilities_for("no_such_summary_module:PROFILE")
    with pytest.raises(ValueError, match="not a Capabilities profile"):
        capabilities_for("summary_test_profiles:NOT_A_PROFILE")
    with pytest.raises(ValueError, match="unknown code"):
        capabilities_for("not-registered")


def test_registered_entry_points_are_known_codes(monkeypatch):
    profile = Capabilities(code="registered")

    class Point:
        name = "registered"

        @staticmethod
        def load():
            return profile

    class WrongPoint:
        name = "wrong"

        @staticmethod
        def load():
            return object()

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda **kwargs: [Point()])
    assert named_capabilities() == {"registered": profile}
    assert capabilities_for("registered") is profile
    monkeypatch.setattr(
        importlib.metadata, "entry_points", lambda **kwargs: [WrongPoint()]
    )
    with pytest.raises(TypeError, match="not a Capabilities profile"):
        named_capabilities()


def test_a_case_without_resolution_criteria_has_empty_margins():
    empty_species = Case(
        domain=Domain(ndim=1), timing=Timing(dt="1 ps", num_steps=10), species=[]
    )
    summary = empty_species.summary(dx=1e-4)
    assert summary.margins == ()
    assert "Resolution margins\n(none)" in summary.text
    assert "<h3>Resolution margins</h3><p>(none)</p>" in summary.html
    assert summary.scales == () and summary.total_debye_length is None
    bare = Case(domain=Domain(ndim=1))
    summary = bare.summary()
    assert summary.margins == () and summary.scales == ()
    assert summary.text.startswith("Plasma scales\n(none)")
    grid = UniformGrid(ndim=1, upper_bound="1 cm", num_gridpoints=11)
    no_timing = Case(domain=grid, species=[])
    assert no_timing.summary().margins == ()


def test_dx_and_dt_default_to_the_grid_and_timing():
    grid = UniformGrid(ndim=2, upper_bound=["2 cm", "1 cm"], num_gridpoints=[1001, 250])
    case = _case(domain=grid)
    assert case.summary() == case.summary(
        dx=grid.node_spacing(case.field_bcs), dt=case.timing.dt
    )
    units = _case()
    parsed = units.summary(dx="100 um", magnetic_field="0.05 T")
    direct = units.summary(dx=1e-4, magnetic_field=0.05)
    assert parsed.scales == direct.scales
    assert [(m.criterion, m.species, m.status) for m in parsed.margins] == [
        (m.criterion, m.species, m.status) for m in direct.margins
    ]
    for from_unit, target in zip(parsed.margins, direct.margins, strict=True):
        assert from_unit.value == pytest.approx(target.value)
    axes = units.summary(dx=["100 um", "50 um"])
    direct_axes = units.summary(dx=(1e-4, 5e-5))
    assert [m.criterion for m in axes.margins] == [
        m.criterion for m in direct_axes.margins
    ]
    for from_unit, target in zip(axes.margins, direct_axes.margins, strict=True):
        assert from_unit.value == pytest.approx(target.value)
    with_ps = units.summary(dx=1e-4, dt="10 ps")
    exact = units.summary(dx=1e-4, dt=1e-11)
    assert [m.criterion for m in with_ps.margins] == [
        m.criterion for m in exact.margins
    ]
    for from_string, direct_time in zip(with_ps.margins, exact.margins, strict=True):
        assert from_string.value == pytest.approx(direct_time.value)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dx": 0.0}, "dx must be finite and > 0"),
        ({"dx": -1e-4}, "dx must be finite and > 0"),
        ({"dx": "0 m"}, "dx must be finite and > 0"),
        ({"dx": "nan m"}, "dx must be finite and > 0"),
        ({"dx": "not a length"}, "cannot read"),
        ({"dx": [1e-4]}, "dx needs 1 or 2 values"),
        ({"dx": [1e-4, 2e-4, 3e-4]}, "dx needs 1 or 2 values"),
        ({"dx": [1e-4, -2e-4]}, "dx must be finite and > 0"),
        ({"dt": 0.0}, "dt must be finite and > 0"),
        ({"dt": "-1 ps"}, "dt must be finite and > 0"),
        ({"dt": ["1 ps", "2 ps"]}, "dt must be one number"),
        ({"dt": "1 m"}, "dt must be"),
        ({"magnetic_field": "inf T"}, "magnetic_field must be finite"),
        ({"magnetic_field": "0.05 m"}, "magnetic_field must be"),
    ],
)
def test_invalid_summary_arguments_raise_value_error(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _case().summary(**kwargs)


def test_the_code_must_be_a_profile_or_its_name():
    with pytest.raises(TypeError, match="Capabilities profile or name"):
        _case().summary(dx=1e-4, code=42)


def test_the_summary_of_a_cylindrical_case_uses_its_radial_axis():
    species = Species(
        "e-",
        number_density="1e16 m^-3",
        temperature="2 eV",
        particles_per_cell=10,
    )
    grid = UniformGrid(
        ndim=2,
        upper_bound=["2 cm", "1 cm"],
        num_gridpoints=[101, 51],
        coordinates="cylindrical",
    )
    case = _case(
        domain=grid,
        species=[species],
        field_bcs=FieldBCs(x=(Axis(), Dirichlet(0.0)), y=Periodic()),
        particle_bcs=ParticleBCs(x=("axis", "kill"), y="periodic"),
    )
    summary = case.summary(dt=1e-12)
    assert summary.margins == tuple(case.resolution_report(dt=1e-12))
    markers = next(m for m in summary.margins if m.criterion == "debye_markers")
    spacing = grid.node_spacing(case.field_bcs)
    r_lo, r_hi = 0.02 - spacing[0], 0.02
    cell = math.pi * (r_hi**2 - r_lo**2) * spacing[1]
    assert markers.value == pytest.approx(10 * species.debye_length**2 / cell)
    bare = _case(
        domain=Domain(
            ndim=2,
            upper_bound=["2 cm", "1 cm"],
            coordinates="cylindrical",
        ),
        species=[species],
        field_bcs=FieldBCs(x=Dirichlet(0.0), y=Dirichlet(0.0)),
        particle_bcs=ParticleBCs(x=Kill(), y=Kill()),
    )
    with pytest.raises(ValueError, match="needs radial_axis"):
        bare.summary(dx=1e-4, dt=1e-12)


def test_the_summary_leaves_the_case_unchanged():
    case = _case()
    before = case.to_dict()
    case.summary(dx=1e-4, magnetic_field=0.05)
    assert case.to_dict() == before


def _box(**kwargs):
    """A periodic box whose cells and time step break several criteria."""
    plasma = {"number_density": "1e14 m^-3", "particles_per_cell": 20}
    params = {
        "domain": UniformGrid(ndim=2, upper_bound=["1 cm", "2 cm"], num_gridpoints=8),
        "timing": Timing(dt="1 ns", num_steps=100),
        "species": [
            Species("e-", temperature="3 eV", **plasma),
            Species("H+", temperature="1 eV", **plasma),
        ],
        "field_bcs": Periodic(),
        "particle_bcs": Periodic(),
    }
    return Case(**(params | kwargs))


def test_the_settings_are_shown_in_plasma_scales():
    case = _box()
    summary = case.summary()
    electrons, _ = summary.scales
    assert summary.dx == pytest.approx((1.25e-3, 2.5e-3))
    assert (summary.dt, summary.duration) == pytest.approx((1e-9, 1e-7))
    assert electrons.thermal_step == pytest.approx(electrons.thermal_speed * 1e-9)
    assert electrons.markers_per_cell == 20
    rows = {row[0]: row[1:] for row in summary._setting_rows()}
    debye = 2.5e-3 / summary.total_debye_length
    phase = electrons.plasma_frequency * 1e-9
    assert rows["cell"][:2] == ["0.00125 x 0.0025 m", f"{debye:.4g} Debye lengths"]
    assert rows["time step"][1] == f"{phase:.4g} / omega_p (e-)"
    periods = 100 * phase / (2 * math.pi)
    assert rows["simulated time"][1] == f"{periods:.4g} plasma periods (e-)"
    for page in (summary.text, summary.html):
        assert "Settings" in page and "Debye lengths" in page


@pytest.mark.parametrize("magnetic_field", [None, 0.02])
def test_the_largest_cell_and_step_pass_and_larger_ones_fail(magnetic_field):
    case = _box()
    summary = case.summary(magnetic_field=magnetic_field)
    assert summary.failed

    def failures(factor, **changed):
        report = case.resolution_report(
            **{"dx": summary.dx, "dt": summary.dt, "magnetic_field": magnetic_field}
            | {name: value * factor for name, value in changed.items()}
        )
        return {row.criterion for row in report if row.status == "failure"}

    of_cell = {"debye_length", "gyroradius"}
    of_step = {"plasma_frequency", "cyclotron_frequency", "particle_cfl"}
    assert not failures(1 - 1e-9, dx=summary.largest_dx) & of_cell
    assert failures(1 + 1e-9, dx=summary.largest_dx) & of_cell
    assert not failures(1 - 1e-9, dt=summary.largest_dt) & of_step
    assert failures(1 + 1e-9, dt=summary.largest_dt) & of_step
    # the printed bounds are rounded to the side that passes
    rows = {row[0]: row[3] for row in summary._setting_rows()}
    assert 0.998 < float(rows["cell"].split()[0]) / summary.largest_dx <= 1
    assert 0.998 < float(rows["time step"].split()[0]) / summary.largest_dt <= 1


def test_the_least_markers_per_cell_pass():
    row = _box().summary().scales[0]
    least = row.least_markers_per_cell
    assert isinstance(least, int) and least > 20
    plasma = {"number_density": "1e14 m^-3"}
    for markers, status in ((least, "warning"), (least - 1, "failure")):
        case = _box(
            species=[
                Species("e-", temperature="3 eV", particles_per_cell=markers, **plasma),
                Species("H+", temperature="1 eV", **plasma),
            ]
        )
        found = {m.criterion: m.status for m in case.resolution_report()}
        assert found["debye_markers"] == status


def test_a_failure_never_reads_as_its_limit():
    case = _box()
    bound = case.summary().largest_dx
    summary = case.summary(dx=bound * (1 + 1e-7))
    debye = summary.margins[0]
    assert (debye.criterion, debye.status) == ("debye_length", "failure")
    row = next(line for line in summary.text.splitlines() if "debye_length" in line)
    assert row.split()[2:] == ["1.0000001", "1", "failure"]
    assert "debye_length 1.0000001 > 1 (failure)" in debye.message


def test_species_without_criteria_have_a_summary():
    species = [Species("e-", number_density="1e14 m^-3", temperature="3 eV")]
    summary = summarize_species(species)
    assert summary.margins == () and not summary.failed
    assert summary.largest_dx is None and summary.largest_dt is None
    assert "Settings" not in summary.text and "(none)" in summary.text
    summary = summarize_species(species, dx=(1e-3,), dt=1e-9, duration=1e-7)
    assert [row[3] for row in summary._setting_rows()] == ["-", "-", "-"]
    assert "(none)" in summarize_species([], dx=(1e-3,), dt=1e-9).text


def test_a_weight_gives_the_markers_per_cell():
    cell = 1.25e-3 * 2.5e-3
    weight = 1e14 * cell / 20
    plasma = {"number_density": "1e14 m^-3", "weight": weight}
    case = _box(species=[Species("e-", temperature="3 eV", **plasma)])
    counted = _box(
        species=[
            Species(
                "e-",
                temperature="3 eV",
                number_density="1e14 m^-3",
                particles_per_cell=20,
            )
        ]
    )
    row, other = case.summary().scales[0], counted.summary().scales[0]
    assert row.markers_per_cell == pytest.approx(20)
    assert row.least_markers_per_cell == other.least_markers_per_cell
    values = [
        {m.criterion: m.value for m in each.resolution_report()}
        for each in (case, counted)
    ]
    assert values[0] == pytest.approx(values[1])
    # without a density or a weight there is no count
    for species in (Species("e-", weight=1.0), Species("e-", number_density=1e14)):
        report = _box(species=[species]).resolution_report()
        assert "debye_markers" not in {m.criterion for m in report}


def test_a_cylindrical_cell_has_no_single_count_of_a_weight():
    species = [
        Species("e-", number_density="1e14 m^-3", temperature="3 eV", weight=1e5)
    ]
    case = _box(
        domain=Domain(ndim=2, upper_bound="1 cm", coordinates="cylindrical"),
        species=species,
        field_bcs=FieldBCs(x=(Axis(), Dirichlet(0.0)), y=Periodic()),
        particle_bcs=ParticleBCs(x=("axis", "kill"), y="periodic"),
    )
    summary = case.summary(dx=1e-3)
    row = summary.scales[0]
    assert math.isnan(row.markers_per_cell) and row.least_markers_per_cell is None
    # the criterion is there: it takes the outermost cell
    assert "debye_markers" in {m.criterion for m in summary.margins}
