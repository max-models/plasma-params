---
title: Quickstart
description: The parameter groups of a run in a few lines.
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

A temperature needs its unit, `temperature="3 eV"` or `3 * u.eV`: a bare `3` would be 3 J and is
refused.

## Boundary conditions

```python
from plasma_params import Dirichlet, FieldBCs, Kill, ParticleBCs

field = FieldBCs(
    x=(Dirichlet(5 * u.kV), Dirichlet(0.0)),
)
particles = ParticleBCs(x=Kill())
```

The markers have `Kill`, `Reflect` and `Reinject`, and share `Periodic` and `Axis` with the field. In
a `Case` one condition holds on every face, whatever the number of axes:
`Case(..., field_bcs=Periodic(), particle_bcs=Periodic())`.

## Domain, time and species

```python
from plasma_params import Domain, RandomParams, Species, Timing

domain = Domain(ndim=2, upper_bound=["5 cm", "2 cm"])
time = Timing(t_end="10 ns", num_steps=1000)  # dt = 10 ps
electrons = Species("e-", number_density="1e16 m^-3", temperature="2 eV")
dust = Species(name="dust", mass="1e-15 kg", charge_number=-1000)  # a custom species
random = RandomParams(seed=7)
```

Every group writes its configuration-file form with `to_dict()` and reads it back with
`from_dict()`. The [examples](/plasma-params/examples/) show each group in a notebook.

See the [API reference](/plasma-params/api/plasma_params/) for every class and function.
