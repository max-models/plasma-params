"""Case files that every code reads: one YAML file per run, with its expected result.

``case_file("two_stream")`` is the path of ``two_stream.yaml``; read it with
`Case.from_file`::

    case = Case.from_file(case_file("two_stream"))

:func:`case_names` lists the shipped cases, and :func:`case_note` the note of the expected
result in the leading comments of a file:

* ``two_stream``: two electron beams in a doubly periodic box over cold protons (2D, 64^2).
* ``landau_damping``: Landau damping of a Langmuir wave at ``k lambda_D = 0.5`` (1D).
* ``ion_acoustic_wave``: a current-driven ion-acoustic instability (1D, reduced ion mass).
* ``buneman``: the cold Buneman instability of drifting electrons over protons (1D).
* ``diocotron``: a non-neutral electron layer in a magnetic field (2D, guiding centres).
* ``collisionless_sheath``: a hydrogen sheath at grounded absorbing walls (1D).
* ``turner_ccp``: the Turner et al. (2013) helium capacitive-discharge benchmark, case 1
  (1D with an RF-driven electrode).
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

#: the suffixes a case file may have
CASE_SUFFIXES = (".yaml", ".yml")


def case_files(directory: str | Path | None = None) -> tuple[Path, ...]:
    """Return the case files in ``directory``, sorted by name.

    Parameters
    ----------
    directory : str or Path, optional
        The directory; by default the cases shipped with the package.

    Returns
    -------
    tuple of Path
        The files.

    Raises
    ------
    ValueError
        If two files have the same case name (one ``.yaml`` and one ``.yml``).
    """
    root = Path(str(files(__name__))) if directory is None else Path(directory)
    by_name: dict[str, Path] = {}
    for suffix in CASE_SUFFIXES:
        for path in sorted(root.glob(f"*{suffix}")):
            if not path.is_file():
                continue
            other = by_name.setdefault(path.stem, path)
            if other != path:
                raise ValueError(
                    f"duplicate case name {path.stem!r} in {root}: {other.name}, {path.name}"
                )
    return tuple(sorted(by_name.values(), key=lambda path: path.stem))


def case_names(directory: str | Path | None = None) -> tuple[str, ...]:
    """Return the names (the file stems) of the case files in ``directory``, sorted.

    Parameters
    ----------
    directory : str or Path, optional
        The directory; by default the cases shipped with the package.

    Returns
    -------
    tuple of str
        The names.

    Raises
    ------
    ValueError
        If two files have the same case name.
    """
    return tuple(path.stem for path in case_files(directory))


def case_file(name: str) -> Path:
    """Return the path of the shipped case file ``name`` (without ``.yaml``).

    Parameters
    ----------
    name : str
        The name of a shipped case.

    Returns
    -------
    Path
        The path of its file.

    Raises
    ------
    FileNotFoundError
        If there is no such case.
    """
    paths = {path.stem: path for path in case_files()}
    if name not in paths:
        known = sorted(paths)
        raise FileNotFoundError(f"no case file {name!r}; the cases are {known}")
    return paths[name]


def case_note(case: str | Path) -> str:
    """Return the note in the leading comments of a case file.

    The comment block before the first YAML key carries what the case is and its
    expected result; the ``# yaml-language-server:`` header line is left out.

    Parameters
    ----------
    case : str or Path
        A path, or the name of a shipped case. A string with a ``.yaml`` or ``.yml``
        suffix (or an existing path) is a path.

    Returns
    -------
    str
        The note, on one line.

    Raises
    ------
    ValueError
        If the file has no note.
    FileNotFoundError
        If there is no such case.
    """
    if isinstance(case, Path):
        path = case
    else:
        candidate = Path(case)
        path = (
            candidate
            if candidate.suffix in CASE_SUFFIXES or candidate.is_file()
            else case_file(case)
        )
    lines: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("#"):
            if not lines and not stripped:
                continue
            break
        text = stripped[1:].strip()
        if text.startswith("yaml-language-server:"):
            continue
        lines.append(text)
    note = " ".join(text for text in lines if text)
    if not note:
        raise ValueError(f"{path}: no expected-result note in the leading comments")
    return note
