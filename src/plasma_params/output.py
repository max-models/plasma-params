"""What a run records, how often and where.

::

    Output(every=100)                                  # every product, every 100 steps, in memory
    Output(path="run", every=10, products=["potential", "number_density"])  # two, to files
    Output(every=10, product_every={"number_density": 50})  # one product more sparsely

The products are named by the code that writes them (picnic's ``potential``, SAPIC's mesh or
particle dumps); this group holds only what every code honours: an interval for all products
and one for a named product, the names to record and the run directory to write them to. A
code with its own output settings (picnic's ``monitor_seconds``) subclasses it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from plasma_params.base import Params


@dataclass
class Output(Params):
    """Record the ``products`` every ``every`` steps, at the start and at the end of a run.

    Parameters
    ----------
    path : str or Path, optional
        The run directory the records are written to; ``None`` keeps them in memory (if
        the code can).
    every : int, optional
        The interval in steps, >= 1; default 1.
    products : sequence of str, optional
        The names to record; ``None`` records everything the code offers.
    product_every : dict of str to int, optional
        The interval in steps of single products (``{"potential": 50}``); a product not
        named there uses `every`.
    """

    path: str | None = None
    every: int = 1
    products: tuple[str, ...] | None = None
    product_every: dict[str, int] = field(default_factory=dict)

    def normalize(self) -> None:
        """Store the path as a string, the intervals as ints and the products as a tuple."""
        if self.path is not None:
            self._set("path", str(self.path))
        for name in ("every",):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"{name} is a whole number of steps, got {value!r}")
            self._set(name, int(value))
        if self.products is not None:
            if isinstance(self.products, str):
                raise TypeError(
                    f"products is a list of names, got the string {self.products!r}"
                )
            self._set("products", tuple(self.products))
        if not isinstance(self.product_every, Mapping):
            raise TypeError(
                f"product_every maps product names to whole steps, got {self.product_every!r}"
            )
        intervals: dict[str, int] = {}
        for product, interval in self.product_every.items():
            if not isinstance(product, str) or not product:
                raise ValueError(
                    f"product_every names are non-empty strings, got {product!r}"
                )
            if isinstance(interval, bool) or int(interval) != interval:
                raise ValueError(
                    f"the interval of {product!r} is a whole number of steps, got {interval!r}"
                )
            intervals[product] = int(interval)
        self._set("product_every", intervals)

    def validate(self) -> None:
        """Check the intervals, the product names and the path."""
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
        for product, interval in self.product_every.items():
            if interval < 1:
                raise ValueError(
                    f"the interval of {product!r} must be >= 1, got {interval}"
                )
            if self.products is not None and product not in self.products:
                raise ValueError(
                    f"product_every names {product!r}, which is not in products "
                    f"{list(self.products)}"
                )

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form, with the per-product intervals."""
        from plasma_params.schema import dataclass_schema

        return dataclass_schema(
            cls,
            {
                "every": {"type": "integer", "minimum": 1, "default": 1},
                "product_every": {
                    "type": "object",
                    "additionalProperties": {"type": "integer", "minimum": 1},
                    "default": {},
                },
            },
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration-file form, without the unset path and products."""
        params: dict[str, Any] = {"every": self.every}
        if self.path is not None:
            params["path"] = self.path
        if self.products is not None:
            params["products"] = list(self.products)
        if self.product_every:
            params["product_every"] = dict(self.product_every)
        return params

    def interval(self, product: str | None = None) -> int:
        """Return the interval in steps of ``product`` (``None``: the global one).

        Parameters
        ----------
        product : str, optional
            The name of a product.

        Returns
        -------
        int
            The interval in steps.
        """
        if product is None:
            return self.every
        return self.product_every.get(product, self.every)

    def records(self, step: int, num_steps: int, product: str | None = None) -> bool:
        """Return whether a run of ``num_steps`` steps records ``product`` at ``step``.

        Parameters
        ----------
        step : int
            The step; 0 is the start.
        num_steps : int
            The number of steps of the run, which is also the last step.
        product : str, optional
            The name of a product; without one, or for a product not in `product_every`,
            the interval is `every`.

        Returns
        -------
        bool
            Whether the step is recorded; the start and the end always are.
        """
        interval = self.interval(product)
        return step == 0 or step == num_steps or step % interval == 0
