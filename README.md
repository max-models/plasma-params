# plasma-params


<!-- README.md is generated from README.qmd: edit the .qmd and run `make readme`. -->

[![Tests](https://github.com/max-models/plasma-params/actions/workflows/test_pytest.yml/badge.svg)](https://github.com/max-models/plasma-params/actions/workflows/test_pytest.yml)
[![Static
analysis](https://github.com/max-models/plasma-params/actions/workflows/static_analysis.yml/badge.svg)](https://github.com/max-models/plasma-params/actions/workflows/static_analysis.yml)
[![Docs](https://github.com/max-models/plasma-params/actions/workflows/docs.yml/badge.svg)](https://max-models.github.io/plasma-params/)
[![codecov](https://codecov.io/gh/max-models/plasma-params/branch/main/graph/badge.svg)](https://codecov.io/gh/max-models/plasma-params)
[![PyPI](https://img.shields.io/pypi/v/plasma-params.png)](https://pypi.org/project/plasma-params/)
[![Python](https://img.shields.io/pypi/pyversions/plasma-params.png)](https://pypi.org/project/plasma-params/)

Shared run parameters of plasma codes, so that picnic and the other
max-models codes describe a run with the same classes. Each group is a
module of its own:

- **Units** (`plasma_params.units`): physical settings given as astropy
  quantities, strings such as `"0.1 ns"` or bare numbers, stored as
  plain floats in the unit a code declares.
- **Boundary conditions** (`plasma_params.boundary`): `FieldBCs` and
  `ParticleBCs` (with `Dirichlet`, `Neumann`, `Periodic`, `ParticleBC`)
  for each face of a box, with values that are numbers, typed Python
  functions of x, y, z and t (`SpaceFunction`), one-line expressions, or
  tabulated profiles (`FaceProfile`).
- **External fields** (`plasma_params.external_field`): `ExternalField`,
  a magnetic and an electric field given by numbers, expressions or the
  file of a field map.
- **Background gases** (`plasma_params.background`): `BackgroundGas`, a
  neutral gas the species collide with, given by its temperature and its
  pressure or density.
- **Sources** (`plasma_params.sources`): `VolumeSource` and
  `SurfaceSource`, particles added in a volume or through a face, with
  their total rate.
- **Objects** (`plasma_params.objects`): `CaseObject`, an electrode, a
  wall or a probe inside the domain, with its shape, its potential and
  what happens to the markers that reach it.
- **Electrodes** (`plasma_params.electrodes`): `Electrode`, a face or an
  object at the voltage of a generator, and the `Circuit` between them,
  with a blocking capacitor and a resistance.
- **Domain** (`plasma_params.domain`): the box, `Domain`, which a code
  extends with its resolution.
- **Time** (`plasma_params.timing`): `Timing`, from any two of `dt`,
  `t_end` and `num_steps`.
- **Species** (`plasma_params.species`, `plasma_params.particles`):
  `Species`, with mass and charge from the particle name
  (`particle("Ar+")`), or a custom species with its own mass and charge.
- **Loading** (`plasma_params.loading`): `InitialLoading`,
  `DensityPerturbation`, `TemperaturePerturbation`, `LoadingRegion`.
- **Random numbers** (`plasma_params.rng`): `RandomParams` and
  `Generator`, the seed and the bit generator.
- **A whole run** (`plasma_params.case`): `Case`, the groups together,
  checked against each other and written to one YAML file.
- **What a code supports** (`plasma_params.capabilities`):
  `Capabilities`; `case.check` lists every feature the code lacks in one
  error.
- **Plasma scales** (`plasma_params.scales`): Debye length, plasma and
  cyclotron frequencies, and `case.check_resolution(dx)`, the resolution
  criteria a grid and a time step breach.

The classes only describe a run; each code decides what it supports.
They read and write plain dictionaries, so the same setup works from
Python and from a YAML file, and each gives the JSON Schema of that file
(`Case.json_schema()`, `python -m plasma_params.schema Case`) for
editors.

Documentation: <https://max-models.github.io/plasma-params/>

## Install

With [uv](https://docs.astral.sh/uv/):

``` bash
uv add plasma-params
```

or in an existing environment:

``` bash
uv pip install plasma-params
```

## Example

``` python
import astropy.units as u

from plasma_params import (
    Dirichlet,
    Domain,
    FieldBCs,
    Kill,
    ParticleBCs,
    Species,
    Timing,
)

domain = Domain(ndim=1, upper_bound="2 cm")
time = Timing(t_end="100 ns", num_steps=10000)  # dt = 10 ps
field = FieldBCs(x=(Dirichlet(5 * u.kV), Dirichlet(0.0)))
particles = ParticleBCs(x=Kill())
electrons = Species("e-", number_density="1e15 m^-3", temperature="3 eV")

time.num_steps, time.dt  # 10000, 1e-11
```

## Development

Formatting and linting use [ruff](https://docs.astral.sh/ruff/), type
checking [pyright](https://microsoft.github.io/pyright/), run by
[pre-commit](https://pre-commit.com/) and in CI:

``` bash
make lint     # the pre-commit hooks on every file, and pyright
make test     # pytest with coverage
```

Commit messages follow [Conventional
Commits](https://www.conventionalcommits.org/); see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Build docs

The documentation in `docs/` is an Astro + Starlight site: hand-written
pages, the notebooks in `tutorials/` executed and published as pages,
complete Python scripts in `examples/` published with their plots, and
the API reference generated from the docstrings with
[starlight-pydocs](https://ewels.github.io/starlight-pydocs/). It needs
Node 22 or newer.

``` bash
make docs-install     # npm packages and the Python docs extra
make docs-notebooks   # execute tutorials/*.ipynb and convert them to pages
make docs-examples    # run examples/*.py and publish their plots
make docs-dev         # live preview at http://localhost:4321/plasma-params/
make docs-build       # the static site in docs/dist
```

## Build the README

`README.md` is rendered from `README.qmd` with
[Quarto](https://quarto.org/):

``` bash
make readme
```

## Releases

Before merging a release to `main`, update the version in
`pyproject.toml`, `src/plasma_params/__init__.py` and `CITATION.cff`
(including its release date), and add the release notes to
`CHANGELOG.md`. The push to `main` creates a GitHub release with a
`vX.Y.Z` tag and publishes the package to PyPI with trusted publishing
(OIDC). The one-time PyPI and GitHub configuration is described in the
[publishing
tutorial](https://max-models.github.io/plasma-params/development/publishing/).
