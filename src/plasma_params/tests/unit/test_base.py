from dataclasses import dataclass

import pytest

from plasma_params.base import Params
from plasma_params.testing import assert_roundtrip
from plasma_params.units import unit_field


@dataclass(frozen=True)
class Tree(Params):
    level: int = 3
    size: float = unit_field("m", 1.0)

    def validate(self) -> None:
        if self.level < 0:
            raise ValueError("level must not be negative")


@dataclass
class Plain(Params):
    group = "plain_group"
    x: float = 1.0


def test_units_are_converted_and_validated():
    assert Tree(size="2 km").size == 2000.0
    with pytest.raises(ValueError, match="negative"):
        Tree(level=-1)


def test_roundtrip():
    assert_roundtrip(Tree(level=2, size="0.5 m"))
    assert Tree().to_dict() == {"level": 3, "size": "1 m"}


def test_unknown_key_and_group_name():
    with pytest.raises(ValueError, match="plain_group: unknown"):
        Plain.from_dict({"y": 1})
    assert Plain.group_name() == "plain_group"
    assert Tree.group_name() == "Tree"


def test_not_a_dataclass():
    with pytest.raises(TypeError):
        Params().to_dict()


def test_from_value():
    tree = Tree(level=1)
    assert Tree.from_value(None) is None
    assert Tree.from_value(tree) is tree
    assert Tree.from_value({"level": 1}) == tree
    with pytest.raises(TypeError, match="Tree is a Tree or its mapping"):
        Tree.from_value(3)
