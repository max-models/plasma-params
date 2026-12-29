"""The random numbers of a run: the seed and the generator.

::

    RandomParams(seed=7)
    RandomParams(seed=None)  # a different stream every run
    RandomParams(seed=7, generator=Generator.PCG64)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from plasma_params.base import Params


class Generator(str, Enum):
    """The bit generator of numpy a run may name."""

    PCG64 = "PCG64"
    PCG64DXSM = "PCG64DXSM"
    MT19937 = "MT19937"
    Philox = "Philox"
    SFC64 = "SFC64"


@dataclass(frozen=True)
class RandomParams(Params):
    """The seed and the bit generator of the random numbers of a run.

    Parameters
    ----------
    seed : int or None, optional
        The seed, >= 0; ``None`` takes one from the operating system. The default is 42.
    generator : Generator or str, optional
        The bit generator of numpy; by default ``MT19937``.
    """

    seed: int | None = 42
    generator: Generator = Generator.MT19937

    def normalize(self) -> None:
        """Store the seed as an int and the generator as a `Generator`."""
        if self.seed is not None:
            if isinstance(self.seed, bool) or int(self.seed) != self.seed:
                raise ValueError(f"the seed is an integer or None, got {self.seed!r}")
            self._set("seed", int(self.seed))
        if not isinstance(self.generator, Generator):
            try:
                self._set("generator", Generator(self.generator))
            except ValueError as error:
                names = [member.value for member in Generator]
                raise ValueError(
                    f"the generator is one of {names}, got {self.generator!r}"
                ) from error

    def validate(self) -> None:
        """Check the seed."""
        if self.seed is not None and self.seed < 0:
            raise ValueError(f"the seed must be >= 0, got {self.seed}")

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form, with the allowed generators."""
        from plasma_params.schema import dataclass_schema

        return dataclass_schema(
            cls,
            {
                "generator": {
                    "enum": [member.value for member in Generator],
                    "default": Generator.MT19937.value,
                }
            },
        )

    def rng(self, offset: int = 0) -> np.random.Generator:
        """Return a numpy Generator, an independent stream for each ``offset``.

        Parameters
        ----------
        offset : int, optional
            The number of the stream, e.g. the MPI rank.

        Returns
        -------
        numpy.random.Generator
            The generator, seeded with `seed` and `offset`.
        """
        bit_generator = getattr(np.random, self.generator.value)
        sequence = np.random.SeedSequence(
            self.seed, spawn_key=(offset,) if offset else ()
        )
        return np.random.Generator(bit_generator(sequence))
