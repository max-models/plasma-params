"""Typing aliases for the parameter classes.

Values read from a configuration file can be anything a YAML file holds (numbers, strings,
lists, nested mappings) or an astropy Quantity, so ``ConfigValue`` is ``Any``.
"""

from __future__ import annotations

from typing import Any, TypeAlias

from numpy import ndarray

Array: TypeAlias = ndarray
ConfigValue: TypeAlias = Any
ConfigDict: TypeAlias = dict[str, Any]
