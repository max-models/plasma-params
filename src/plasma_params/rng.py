"""The random numbers of a run: the seed and the generator.

::

    RandomParams(seed=7)
    RandomParams(seed=None)  # a different stream every run
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from plasma_params.base import Params

#: the bit generators of numpy a run may name
GENERATORS = ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64")


@dataclass(frozen=True)
class RandomParams(Params):
    """The ``seed`` (``None``: from the operating system) and the bit ``generator`` of numpy."""

    seed: int | None = 42
    generator: str = "MT19937"

    def normalize(self) -> None:
        """Store the seed as an int."""
        if self.seed is not None:
            if isinstance(self.seed, bool) or int(self.seed) != self.seed:
                raise ValueError(f"the seed is an integer or None, got {self.seed!r}")
            self._set("seed", int(self.seed))

    def validate(self) -> None:
        """Check the seed and the generator."""
        if self.seed is not None and self.seed < 0:
            raise ValueError(f"the seed must be >= 0, got {self.seed}")
        if self.generator not in GENERATORS:
            raise ValueError(
                f"the generator is one of {GENERATORS}, got {self.generator!r}"
            )

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form, with the allowed generators."""
        from plasma_params.schema import dataclass_schema

        return dataclass_schema(
            cls, {"generator": {"enum": list(GENERATORS), "default": "MT19937"}}
        )

    def rng(self, offset: int = 0) -> np.random.Generator:
        """Return a numpy Generator; ``offset`` (e.g. the MPI rank) gives independent streams."""
        bit_generator = getattr(np.random, self.generator)
        sequence = np.random.SeedSequence(
            self.seed, spawn_key=(offset,) if offset else ()
        )
        return np.random.Generator(bit_generator(sequence))
