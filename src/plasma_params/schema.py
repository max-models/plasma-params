"""JSON Schemas of the configuration-file forms, for editors, YAML checks and forms.

Each group gives the schema of its :meth:`~plasma_params.base.Params.to_dict` form::

    Case.json_schema()      # the whole run
    Species.json_schema()

The schema is built from the dataclass fields: a field with a unit takes a number (in the unit,
named by ``x-unit``) or a string with its unit (``"5 kV"``); groups whose file form differs from
their fields (the boundary conditions, `InitialLoading`, `Case`) override
``json_schema``. From the shell::

    python -m plasma_params.schema Case > case.schema.json

and a YAML file names it in its first line for the YAML language server of an editor::

    # yaml-language-server: $schema=https://max-models.github.io/plasma-params/case.schema.json
"""

from __future__ import annotations

import dataclasses
import enum
import json
import sys
import types
import typing
from collections.abc import Sequence
from typing import Any

#: the JSON Schema dialect of the schemas
DIALECT = "https://json-schema.org/draft/2020-12/schema"

#: the current version of the case file form
SCHEMA_VERSION = 1

#: the first line of a configuration file that names its published schema to the YAML
#: language server
YAML_SCHEMA_HEADER = "# yaml-language-server: $schema=https://max-models.github.io/plasma-params/case.schema.json"

#: a physical value: a number in the field's unit, or a string with a unit
QUANTITY: dict[str, Any] = {"anyOf": [{"type": "number"}, {"type": "string"}]}


def quantity(unit: str, *, per_axis: bool = False) -> dict[str, Any]:
    """Return the schema of a value in ``unit``.

    Parameters
    ----------
    unit : str
        The unit of a plain number, written as ``x-unit``.
    per_axis : bool, optional
        Also take a list of values.

    Returns
    -------
    dict
        The JSON Schema.
    """
    if per_axis:
        return {
            "anyOf": [*QUANTITY["anyOf"], {"type": "array", "items": QUANTITY}],
            "x-unit": unit,
        }
    return {**QUANTITY, "x-unit": unit}


def _description(cls: type) -> str:
    """Return the first paragraph of the docstring of ``cls``, on one line."""
    doc = (cls.__doc__ or "").strip()
    return " ".join(doc.split("\n\n", 1)[0].split())


def _annotation(cls: type, entry: dataclasses.Field[Any]) -> Any:
    """Return the evaluated annotation of a field, or ``Any`` when it cannot be evaluated."""
    hint = entry.type
    if not isinstance(hint, str):
        return hint
    module = sys.modules.get(cls.__module__)
    namespace = {**vars(typing), **(vars(module) if module else {})}
    try:
        return eval(hint, namespace)  # noqa: S307 - the class's own annotation
    except Exception:  # a name imported only for type checking
        return Any


def _is_null(hint: Any) -> bool:
    return hint is None or hint is type(None)


def type_schema(hint: Any) -> dict[str, Any]:
    """Return the schema of a Python type annotation (``{}`` for one it does not know).

    Parameters
    ----------
    hint : type or annotation
        The evaluated annotation.

    Returns
    -------
    dict
        The JSON Schema.
    """
    from plasma_params.base import Params

    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):
        options = [type_schema(arg) for arg in args if not _is_null(arg)]
        if any(option == {} for option in options):
            return {}
        if any(_is_null(arg) for arg in args):
            options.append({"type": "null"})
        return options[0] if len(options) == 1 else {"anyOf": options}
    if origin is typing.Literal:
        return {"enum": list(args)}
    if origin in (tuple, list, Sequence) or hint in (tuple, list):
        items = [arg for arg in args if arg is not Ellipsis]
        schema: dict[str, Any] = {"type": "array"}
        if len(items) == 1:
            schema["items"] = type_schema(items[0])
        return schema
    if _is_null(hint):
        return {"type": "null"}
    if isinstance(hint, type):
        if issubclass(hint, enum.Enum):
            return {"enum": [member.value for member in hint]}
        if issubclass(hint, Params):
            return hint.json_schema()
        for python, json_type in (
            (bool, "boolean"),
            (int, "integer"),
            (float, "number"),
        ):
            if issubclass(hint, python):
                return {"type": json_type}
        if issubclass(hint, str):
            return {"type": "string"}
    return {}


def _jsonable(value: Any) -> bool:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return True


def dataclass_schema(
    cls: type, overrides: dict[str, dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Return the object schema of a flat dataclass group from its init fields.

    Parameters
    ----------
    cls : type
        The dataclass.
    overrides : dict of str to dict, optional
        The schemas of the fields it names, in place of those from the annotations.

    Returns
    -------
    dict
        The JSON Schema, with the first paragraph of the docstring of `cls` as its
        description.
    """
    overrides = overrides or {}
    properties: dict[str, Any] = {}
    required: list[str] = []
    for entry in dataclasses.fields(cls):
        if not entry.init or entry.name.startswith("_"):
            continue
        hint = _annotation(cls, entry)
        if entry.name in overrides:
            schema = dict(overrides[entry.name])
        elif "unit" in entry.metadata:
            schema = quantity(
                entry.metadata["unit"],
                per_axis=hint is Any or entry.metadata.get("array", False),
            )
            nullable = typing.get_origin(hint) in (
                typing.Union,
                types.UnionType,
            ) and any(_is_null(arg) for arg in typing.get_args(hint))
            if nullable or entry.default is None:
                schema["anyOf"] = [*schema["anyOf"], {"type": "null"}]
        else:
            schema = type_schema(hint)
        if entry.default is not dataclasses.MISSING and _jsonable(entry.default):
            if "unit" not in entry.metadata or entry.default is None:
                schema["default"] = entry.default
        elif (
            entry.default is dataclasses.MISSING
            and entry.default_factory is dataclasses.MISSING
        ):
            required.append(entry.name)
        properties[entry.name] = schema
    schema = {
        "type": "object",
        "title": getattr(cls, "group_name", lambda: cls.__name__)(),
        "properties": properties,
        "additionalProperties": False,
    }
    description = _description(cls)
    if description:
        schema["description"] = description
    if required:
        schema["required"] = required
    return schema


def document(cls: Any) -> dict[str, Any]:
    """Return the schema of ``cls`` as a standalone document, with its ``$schema``.

    Parameters
    ----------
    cls : type
        A parameter group.

    Returns
    -------
    dict
        The JSON Schema.
    """
    return {"$schema": DIALECT, **cls.json_schema()}


class SchemaError(ValueError):
    """A configuration mapping does not match the JSON schema of its group.

    Parameters
    ----------
    group : str
        The name of the group.
    problems : list of str
        The differences from the schema, one message each.
    """

    def __init__(self, group: str, problems: list[str]) -> None:
        """Store the group's name and the schema problems."""
        self.group = group
        self.problems = problems
        super().__init__(
            f"{group} does not match its schema:\n"
            + "\n".join(f"  - {problem}" for problem in problems)
        )


def _validator(cls: type[Any]) -> Any:
    """Build a Draft 2020-12 validator for ``cls``."""
    import jsonschema

    return jsonschema.Draft202012Validator(cls.json_schema())


def _leaf_errors(error: Any) -> Any:
    """Yield the leaf errors of a jsonschema error, descending into ``anyOf`` branches."""
    if error.context:
        for sub in error.context:
            yield from _leaf_errors(sub)
    else:
        yield error


def _reference(data: Any) -> Any:
    """Return the normalization of a case mapping, ``None`` without one; raises if it is bad."""
    from plasma_params.normalization import Normalization

    if isinstance(data, dict) and isinstance(data.get("normalization"), dict):
        return Normalization.from_dict(data["normalization"])
    return None


def _distribution_errors(data: Any) -> list[str]:
    """Return constructor errors of every ``distribution`` mapping in ``data``."""
    from plasma_params.distributions import Distribution

    problems: list[str] = []
    try:
        normalization = _reference(data)
    except (TypeError, ValueError):
        return []  # reported by `_normalization_errors`

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            if "distribution" in value and isinstance(value["distribution"], dict):
                where = f"{path}.distribution" if path else "distribution"
                try:
                    distribution = value["distribution"]
                    if normalization is not None:
                        distribution = normalization.to_si_distribution(distribution)
                    Distribution.from_dict(distribution)
                except (TypeError, ValueError) as error:
                    problems.append(f"{where}: {error}")
            for key, item in value.items():
                walk(item, f"{path}.{key}" if path else str(key))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                walk(item, f"{path}.{index}" if path else str(index))

    walk(data, "")
    return problems


def _normalization_errors(data: Any, cls: type[Any]) -> list[str]:
    """Return the reader errors of the ``normalization`` reference mapping."""
    from plasma_params.normalization import Normalization

    reference = None
    if cls is Normalization:
        if isinstance(data, dict):
            reference = data
    elif isinstance(data, dict) and "normalization" in data:
        if "normalization" in getattr(cls, "group_classes", {}):
            candidate = data["normalization"]
            if isinstance(candidate, dict):
                reference = candidate
    if reference is None:
        return []
    try:
        Normalization.from_dict(reference)
    except (TypeError, ValueError) as error:
        return [f"normalization: {error}"]
    return []


def _external_field_errors(data: Any, cls: type[Any]) -> list[str]:
    """Return what the reader refuses in the external fields: units, expressions, finiteness."""
    from plasma_params.external_field import ExternalField, VectorField

    path, group, reader = "", data, cls
    if "external_field" in getattr(cls, "group_classes", {}):
        path = "external_field"
        group = data.get(path) if isinstance(data, dict) else None
        reader = cls.group_classes[path]
    elif not issubclass(cls, (ExternalField, VectorField)):
        return []
    if not isinstance(group, dict):
        return []
    try:
        reader.from_dict(group)
    except (TypeError, ValueError) as error:
        text = str(error)
        return [text if text.startswith("external_field") else f"{path}: {text}"]
    return []


def _item_errors(data: Any, cls: type[Any]) -> list[str]:
    """Return what the readers of the parts of a case refuse, by path."""
    from plasma_params.background import BackgroundGas
    from plasma_params.collisions import Collision
    from plasma_params.electrodes import Circuit, Electrode
    from plasma_params.objects import CaseObject
    from plasma_params.sources import Source
    from plasma_params.species import Species

    if not isinstance(data, dict):
        return []
    if issubclass(
        cls, (BackgroundGas, Collision, Source, CaseObject, Electrode, Circuit)
    ):
        items: list[tuple[str, Any, str, type[Any]]] = [("", data, "", cls)]
    elif hasattr(cls, "group_classes"):
        items = [
            (f"{key}.{i}: ", item, key, reader)
            for key, reader in (
                ("species", Species),
                ("backgrounds", BackgroundGas),
                ("collisions", Collision),
                ("sources", Source),
                ("objects", CaseObject),
                ("electrodes", Electrode),
            )
            if isinstance(data.get(key), list)
            for i, item in enumerate(data[key])
        ]
    else:
        return []
    try:
        normalization = _reference(data)
    except (TypeError, ValueError):
        return []  # reported by `_normalization_errors`
    problems = []
    for path, item, key, reader in items:
        if not isinstance(item, dict):
            continue  # reported by the schema
        try:
            # those of a collision are always in eV and m^2
            if normalization is not None and key != "collisions":
                # numbers are in the units of the normalization, strings may be in SI
                to_si = {
                    "species": normalization.to_si_species,
                    "backgrounds": normalization.to_si_background,
                    "sources": normalization.to_si_source,
                    "objects": normalization.to_si_object,
                    "electrodes": normalization.to_si_electrode,
                }[key]
                item = to_si(item)
            reader.from_dict(item)
        except (TypeError, ValueError) as error:
            problems.append(f"{path}{error}")
    return problems


def validation_errors(data: Any, cls: type[Any] | None = None) -> list[str]:
    """List the ways ``data`` differs from the JSON schema of ``cls`` (default `Case`).

    Parameters
    ----------
    data : object
        A configuration mapping as read from YAML or JSON.
    cls : type, optional
        The parameter group; by default `Case`.

    Returns
    -------
    list of str
        One message per difference, starting with the path of the offending entry, e.g.
        ``domain.uper_bound: ...``, so an unknown or missing key is named.
    """
    if cls is None:
        from plasma_params.case import Case

        cls = Case
    errors = sorted(
        _validator(cls).iter_errors(data),
        key=lambda error: [str(part) for part in error.absolute_path],
    )
    problems: list[str] = []
    seen: set[str] = set()
    for error in errors:
        for leaf in _leaf_errors(error):
            path = ".".join(str(part) for part in leaf.absolute_path)
            problem = f"{path}: {leaf.message}" if path else leaf.message
            if problem not in seen:
                seen.add(problem)
                problems.append(problem)
    for problem in _distribution_errors(data):
        if problem not in seen:
            seen.add(problem)
            problems.append(problem)
    for problem in [
        *_external_field_errors(data, cls),
        *_item_errors(data, cls),
    ]:
        if problem not in seen:
            seen.add(problem)
            problems.append(problem)
    for problem in _normalization_errors(data, cls):
        if problem not in seen:
            seen.add(problem)
            problems.append(problem)
    return problems


def validate(data: Any, cls: type[Any] | None = None) -> None:
    """Raise `SchemaError` unless ``data`` matches the JSON schema of ``cls``.

    Parameters
    ----------
    data : object
        A configuration mapping as read from YAML or JSON.
    cls : type, optional
        The parameter group; by default `Case`.

    Raises
    ------
    SchemaError
        If `data` does not match; it lists every problem.
    """
    if cls is None:
        from plasma_params.case import Case

        cls = Case
    problems = validation_errors(data, cls)
    if problems:
        raise SchemaError(getattr(cls, "__name__", str(cls)), problems)


def main(argv: list[str] | None = None) -> None:
    """Print the schema of the group named on the command line.

    Parameters
    ----------
    argv : list of str, optional
        The arguments, the name of a group (default ``Case``); by default
        ``sys.argv[1:]``.

    Raises
    ------
    SystemExit
        If the group is unknown.
    """
    import plasma_params

    args = sys.argv[1:] if argv is None else argv
    name = args[0] if args else "Case"
    cls = getattr(plasma_params, name, None)
    if not (isinstance(cls, type) and hasattr(cls, "json_schema")):
        raise SystemExit(
            f"unknown group {name!r}; one of "
            + ", ".join(
                n
                for n in plasma_params.__all__
                if hasattr(getattr(plasma_params, n), "json_schema")
            )
        )
    print(json.dumps(document(cls), indent=2))


if __name__ == "__main__":  # pragma: no cover - run as a script
    main()
