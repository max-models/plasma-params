"""Test helpers for the parameter groups of any code."""

from __future__ import annotations

from plasma_params.base import Params


def assert_roundtrip(obj: Params) -> None:
    """Assert that ``obj`` survives ``to_dict`` and ``from_dict`` unchanged.

    The second ``to_dict`` must also give the same mapping as the first.

    Parameters
    ----------
    obj : Params
        The parameter group to write and read back.

    Raises
    ------
    AssertionError
        If the group or its mapping changes.
    """
    data = obj.to_dict()
    again = type(obj).from_dict(data)
    assert again == obj, (
        f"{type(obj).__name__} changed in a round trip: {obj!r} -> {again!r}"
    )
    assert again.to_dict() == data, f"{type(obj).__name__}.to_dict is not stable"
