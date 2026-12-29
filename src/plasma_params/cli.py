"""The command line: ``python -m plasma_params check case.yaml``.

Reads a case file, prints its summary (the plasma scales, the resolution margins and,
with ``--code``, the capability problems) to stdout, and exits 0 when there are no
failures (warnings are allowed), 1 when a criterion fails or the code lacks features, and
2 for an unreadable or invalid case file, an unknown code or bad arguments. Diagnostics
go to stderr.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from plasma_params.case import Case


def _check(args: argparse.Namespace) -> int:
    """Run the ``check`` command and return its exit code."""
    try:
        case = Case.from_file(args.case)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    dx: Any = None
    if args.dx:
        dx = args.dx[0] if len(args.dx) == 1 else tuple(args.dx)
    try:
        summary = case.summary(
            code=args.code,
            dx=dx,
            dt=args.dt,
            magnetic_field=args.magnetic_field,
            electromagnetic=args.electromagnetic,
        )
    except (TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(summary.text)
    return 1 if summary.failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Parameters
    ----------
    argv : sequence of str, optional
        The arguments; by default ``sys.argv[1:]``.

    Returns
    -------
    int
        The exit code: 0 without failures, 1 when a criterion fails or the code lacks a
        feature, 2 for an invalid case file or option.

    Raises
    ------
    SystemExit
        If the arguments cannot be parsed.
    """
    parser = argparse.ArgumentParser(
        prog="python -m plasma_params",
        description="Plasma-params tools: check a case file.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check",
        help="print the scales and resolution margins of a case file",
        description=(
            "Print the plasma scales and resolution margins of a case file; exit 1 if a "
            "criterion fails or the code lacks features, 2 on an invalid input."
        ),
    )
    check.add_argument("case", type=Path, help="the YAML case file")
    check.add_argument(
        "--code",
        metavar="NAME",
        help=(
            "check the case against a code's capabilities: a registered entry point "
            "or module:attribute"
        ),
    )
    check.add_argument(
        "--dx",
        nargs="+",
        metavar="D",
        help="grid spacing in metres or with a unit, one number or one per axis",
    )
    check.add_argument("--dt", metavar="T", help="time step in seconds or with a unit")
    check.add_argument(
        "--magnetic-field",
        metavar="B",
        help="magnetic field in tesla or with a unit (default: the external field's)",
    )
    check.add_argument(
        "--electromagnetic",
        action="store_true",
        help="also check the light Courant criterion",
    )
    args = parser.parse_args(argv)
    return _check(args)


def _main() -> None:  # pragma: no cover - exercised through python -m
    """Exit with the status of :func:`main`."""
    raise SystemExit(main())
