"""What a run records, how often and where.

::

    Output(every=100)                                  # every product, every 100 steps, in memory
    Output(path="run", every=10, products=["potential", "number_density"])  # two, to files

The products are named by the code that writes them (picnic's ``potential``, SAPIC's mesh or
particle dumps); this group holds only what every code honours: one interval for all products,
the names to record and the place to write them. A code with its own output settings (picnic's
``monitor_seconds``) subclasses it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from plasma_params.base import Params


@dataclass
class Output(Params):
    """Record the ``products`` every ``every`` steps, at the start and at the end of a run.

    ``products`` of ``None`` records everything the code offers; a list records only those
    names. ``path`` of ``None`` keeps the records in memory (if the code can), a path writes
    them to files in that directory.
    """

    path: str | None = None
    every: int = 1
    products: tuple[str, ...] | None = None

    def normalize(self) -> None:
        """Store the path as a string, the interval as an int and the products as a tuple."""
        if self.path is not None:
            self._set("path", str(self.path))
        if isinstance(self.every, bool) or int(self.every) != self.every:
            raise ValueError(f"every is a whole number of steps, got {self.every!r}")
        self._set("every", int(self.every))
        if self.products is not None:
            if isinstance(self.products, str):
                raise TypeError(
                    f"products is a list of names, got the string {self.products!r}"
                )
            self._set("products", tuple(self.products))

    def validate(self) -> None:
        """Check the interval and the product names."""
        if self.every < 1:
            raise ValueError(f"every must be >= 1, got {self.every}")
        if self.path == "":
            raise ValueError("path is a directory or None, got ''")
        if self.products is not None:
            if not all(isinstance(p, str) and p for p in self.products):
                raise ValueError(f"products are non-empty names, got {self.products}")
            repeated = sorted({p for p in self.products if self.products.count(p) > 1})
            if repeated:
                raise ValueError(f"products named twice: {repeated}")

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration-file form, without the unset path and products."""
        params: dict[str, Any] = {"every": self.every}
        if self.path is not None:
            params["path"] = self.path
        if self.products is not None:
            params["products"] = list(self.products)
        return params

    def records(self, step: int, num_steps: int) -> bool:
        """Return whether a run of ``num_steps`` steps records at ``step`` (0 is the start)."""
        return step == 0 or step == num_steps or step % self.every == 0
