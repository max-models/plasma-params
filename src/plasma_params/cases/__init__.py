"""Case files that every code reads: one YAML file per run.

``case_file("two_stream")`` is the path of ``two_stream.yaml``; read it with a YAML parser and
`Case.from_dict`::

    import yaml
    case = Case.from_dict(yaml.safe_load(case_file("two_stream").read_text()))

* ``two_stream``: two electron beams in a doubly periodic box over cold protons (2D, 64^2).
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path


def case_file(name: str) -> Path:
    """Return the path of the case file ``name`` (without ``.yaml``)."""
    path = Path(str(files(__name__) / f"{name}.yaml"))
    if not path.is_file():
        known = sorted(p.stem for p in path.parent.glob("*.yaml"))
        raise FileNotFoundError(f"no case file {name!r}; the cases are {known}")
    return path
