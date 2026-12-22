"""The command line: ``python -m plasma_params check``."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from plasma_params.cases import case_file
from plasma_params.cli import main

ROOT = Path(__file__).resolve().parents[4]


def test_check_prints_the_two_stream_summary(capsys):
    path = case_file("two_stream")
    assert main(["check", str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    out = captured.out
    assert "Plasma scales" in out and "Resolution margins" in out
    assert "beam_right" in out and "protons" in out
    assert "total Debye length:" in out
    assert "debye_length" in out and "failure" in out
    assert main(["check", str(path)]) == 1
    assert capsys.readouterr().out == out


def test_warnings_exit_zero_and_failures_exit_one(capsys):
    path = case_file("two_stream")
    assert main(["check", str(path), "--dx", "1.5e-3", "--dt", "1e-10"]) == 0
    out = capsys.readouterr().out
    assert "warning" in out and "failure" not in out
    assert main(["check", str(path), "--dx", "1e-3", "--dt", "1e-10"]) == 1
    assert "failure" in capsys.readouterr().out


def test_dx_takes_units_and_one_value_per_axis(capsys):
    path = case_file("two_stream")
    assert main(["check", str(path), "--dx", "1.5e-3 m", "--dt", "1e-10 s"]) == 0
    single = capsys.readouterr().out
    assert main(["check", str(path), "--dx", "1.5e-3", "--dt", "1e-10"]) == 0
    assert capsys.readouterr().out == single
    assert (
        main(
            [
                "check",
                str(path),
                "--dx",
                "1.5e-3",
                "1.5e-3",
                "--dt",
                "1e-10",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out == single


def test_magnetic_field_adds_the_magnetic_scales(capsys):
    path = case_file("two_stream")
    code = main(
        [
            "check",
            str(path),
            "--dx",
            "1.5e-3",
            "--dt",
            "1e-10",
            "--magnetic-field",
            "0.1 T",
        ]
    )
    out = capsys.readouterr().out
    assert code in (0, 1)
    assert "omega_c [rad/s]" in out and "rho_th [m]" in out
    assert "cyclotron_frequency" in out and "gyroradius" in out


def test_an_unknown_code_exits_two(capsys):
    path = case_file("two_stream")
    assert main(["check", str(path), "--code", "no-such-code"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "unknown code 'no-such-code'" in captured.err


def test_code_problems_print_and_exit_one(tmp_path, monkeypatch, capsys):
    module = tmp_path / "cli_test_caps.py"
    module.write_text(
        "from plasma_params import Capabilities\n"
        "SUPPORTED = Capabilities(code='demo', ndim=2, field_bcs='periodic', "
        "particle_bcs='periodic')\n"
        "RESTRICTED = Capabilities(code='restricted', ndim=2, field_bcs='dirichlet')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    path = case_file("two_stream")
    base = ["check", str(path), "--dx", "1.5e-3", "--dt", "1e-10"]
    assert main([*base, "--code", "cli_test_caps:SUPPORTED"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "Capabilities (demo)" in captured.out
    assert "all supported" in captured.out
    assert main([*base, "--code", "cli_test_caps:RESTRICTED"]) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "Capabilities (restricted)" in captured.out
    assert "field boundary x/min: periodic" in captured.out


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("domain: [1, 2\n", "error:"),
        ("", "holds a mapping"),
        ("schema_version: 1\ndomain: {ndim: 1, unknown_key: 2}\n", "unknown"),
    ],
)
def test_an_unreadable_or_invalid_case_exits_two(tmp_path, capsys, content, match):
    path = tmp_path / "bad.yaml"
    path.write_text(content)
    assert main(["check", str(path)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert match in captured.err


def test_a_missing_case_file_exits_two(capsys):
    assert main(["check", "/nonexistent/case.yaml"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err


@pytest.mark.parametrize(
    "extra",
    [
        ["--dx", "0"],
        ["--dx=-1e-4"],
        ["--dx", "not-a-length"],
        ["--dx", "0 m"],
        ["--dx", "1e-4", "2e-4", "3e-4"],
        ["--dt", "0"],
        ["--dt", "bad"],
        ["--magnetic-field", "not-a-field"],
    ],
)
def test_bad_physical_arguments_exit_two(capsys, extra):
    path = case_file("two_stream")
    assert main(["check", str(path), *extra]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err


@pytest.mark.parametrize("argv", [[], ["nope"], ["check", "--bogus"]])
def test_bad_command_line_arguments_exit_two(argv):
    with pytest.raises(SystemExit) as caught:
        main(argv)
    assert caught.value.code == 2


def test_python_m_plasma_params_check_runs():
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "plasma_params",
            "check",
            str(case_file("two_stream")),
            "--dx",
            "1.5e-3",
            "--dt",
            "1e-10",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Plasma scales" in result.stdout
    assert result.stderr == ""
    invalid = subprocess.run(
        [sys.executable, "-m", "plasma_params", "check", "/nonexistent.yaml"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid.returncode == 2
    assert invalid.stdout == "" and invalid.stderr
