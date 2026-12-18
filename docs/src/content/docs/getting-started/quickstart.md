---
title: Quickstart
description: Units and boundary conditions in a few lines.
---

First, ensure that `plasma-params` is [installed](/plasma-params/getting-started/installation/).

## Units

```python
import astropy.units as u

from plasma_params.units import to_unit

to_unit("0.1 ns", "s")  # 1e-10
to_unit(2 * u.keV, "eV")  # 2000.0
to_unit(1e-10, "s")  # a bare number is already in the declared unit
```

## Boundary conditions

```python
from plasma_params import FieldBCs, FieldBoundaryCondition, ParticleBCs

field = FieldBCs(
    x_lower=FieldBoundaryCondition.dirichlet(5 * u.kV),
    x_upper=FieldBoundaryCondition.dirichlet(0.0),
)
particles = ParticleBCs.absorbing(ndim=1)
```

See the [API reference](/plasma-params/api/plasma_params/) for every class and function.
