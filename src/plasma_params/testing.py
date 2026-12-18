"""Test helpers for the parameter groups of any code."""

from __future__ import annotations

from plasma_params.base import Params


def assert_roundtrip(obj: Params) -> None:
    """Assert that ``obj`` survives ``to_dict`` and ``from_dict`` unchanged, and that a second pass is stable."""
    data = obj.to_dict()
    again = type(obj).from_dict(data)
    assert again == obj, (
        f"{type(obj).__name__} changed in a round trip: {obj!r} -> {again!r}"
    )
    assert again.to_dict() == data, f"{type(obj).__name__}.to_dict is not stable"
