# Changelog

All notable changes to this project are documented in this file and maintained manually. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `in_file(path, error)`: an error about a case file with the name of the file, for what a code finds wrong in it.
- `InitialLoading(region=LoadingRegion(...))`: the box in which the markers of a species are placed, such as a layer. The density of the species is that in the box. `Case` refuses a region that leaves the domain, a source refuses one in its loading, and a code without it sets `Capabilities(loading_region=False)`.
- The case `diocotron` has its magnetic field, its layer and a density ripple of 1 %, which were in its comments only, and the time step of full orbits.
- `Case.summary` shows the cell, the time step and the simulated time in Debye lengths and plasma periods, with the largest cell and step that no criterion refuses (`CaseSummary.largest_dx`, `largest_dt`), and for each species the way in one step, the markers per cell and the least ones that pass. `summary.summarize_species` makes it for a code that has the species without a `Case`. A value that fails is printed with enough digits to differ from its limit, and the messages of criteria that hold say `<=`, where they said `>`.
- The criterion `debye_markers` also holds for a species with a `weight` and a density, whose markers per cell follow (`scales.markers_per_cell`). It was skipped without `particles_per_cell`.
- One boundary condition for every face of a case: `Case(..., field_bcs=Periodic(), particle_bcs=Periodic())`, in a file `particle_bcs: periodic`. The number of axes comes from the domain. `FieldBCs.for_box(value, ndim)` and `ParticleBCs.for_box(value, ndim)` do the same for a code.
- `Kill`, `Reflect` and `Reinject`: the conditions of the markers as classes, next to `Periodic` and `Axis`, which hold for the field and the markers. `ParticleBCs(x=(Kill(), Reflect()))`; the names, `"kill"`, work as before, and now also in `FieldBCs(x="periodic")`.
- `units.to_temperature` and `units.temperature_field`, which refuse a temperature without its unit (below).
- A case file may be JSON: `Case.from_file`, `read_case_file` and `Case.to_file` take the format from the name, `.json` or YAML.
- `Absorbing`: a field face that light waves leave through, `{type: absorbing}` in a file, for a case with the `maxwell` equations. A code refuses it unless its `Capabilities.field_bcs` name it. With Maxwell's equations a face at a constant potential is a perfect conductor.
- `Case.equations`: `electrostatic` (the default), `darwin`, `maxwell` or `poisson`. A code without the equations of a case refuses it: `Capabilities.equations` has those that a code knows, only `electrostatic` unless it names others. They were in the settings of one code, which the others left out, so a Darwin run was read as an electrostatic one.
- `Case.replace` and `Scan` can change `timing.dt`, `timing.t_end` or `timing.num_steps` alone: the third follows, as in `Case.from_file(path, changes)`. It was an error.
- `Scan(..., names={"density": "species.e.number_density"})`: short names for the parameters in `points`, `sizes` and `coords`, so that a result over the scan has `ds.density`. The coordinate has the path in its attribute `parameter`.
- `Scan.points`, `Scan.sizes` and `Scan.coords`: the values that made each case, and the dimensions and coordinates of a result over the scan, as `xarray.Dataset(coords=scan.coords)` takes them.
- `read_case_file(path, changes)`: the content of a case file with other values for some of its parameters, to write it again.
- `plasma_params.shapes`: the geometry of an object is in the case, `CaseObject("probe", shape=Circle(midpoint=[...], radius=...))`. There are `Line`, `Rectangle`, `Circle`, `Triangle`, `Polygon`, `Aperture2D`, `Cuboid`, `Sphere`, `Aperture3D` and `EmitterTip`; a file names one by its `type`. `Capabilities.shapes` has those that a code knows. A `shape` was the id of a geometry that each code kept elsewhere.
- `Case.collisions`: a list of `Collision`, one process of a species with a gas of `backgrounds`: its `type`, its `cross_section` (a constant or a table of `energy` [eV] and `sigma` [m^2]), the `threshold`, the `energy_loss` and the species of its `products`. `Capabilities.collisions` has the types that a code knows.
- `VolumeSource.pair`: a label. Sources with the same one add their particles at the same places, an electron with its ion. `Capabilities.source_pairs` tells whether a code does that.
- `Case.from_file(path, changes)`: read a file with other values for some of its parameters, by their dotted paths, e.g. `{"timing.dt": "1 ps"}`. They are set together and may be parameters that the file does not have.
- `Case.codes`: the settings that only one code has (its model, its solver), by the name of the code. Each code reads its own, so that one file runs in several codes. The keys next to it stay checked.
- `InitialLoading.temperature_perturbations` (`TemperaturePerturbation`): cosine profiles of the temperature of a Maxwellian load, written as the density's `perturbations` are; `Capabilities.temperature_perturbations` tells whether a code takes them.
- `Case.electrodes`: a list of `Electrode`, each a `face` of the domain or an `object` of the case at the `voltage` of its generator (a number or a waveform). An optional `Circuit` between the two has a blocking `capacitance`, a series `resistance`, the `area` of the electrode where the domain does not give it, and an `initial_bias`, the start value of the bias; the self-bias itself is a result of the run. A circuit is refused in a case with a normalization. Also `Capabilities.electrodes` and `Capabilities.circuits`.
- `Dirichlet()` without a value: a face that takes its voltage from the electrode on it, `{type: dirichlet}` in a file. The value was 0 V before; write `Dirichlet(0.0)` for a grounded face.
- `Case.objects`: a list of `CaseObject`, solids inside the domain such as electrodes, walls and probes. An object has a `name`, either a `shape` or the path of a `file` (kept as written), an optional `material`, the potential it holds in `field_bc` (a number, an expression or a waveform; without it the object does not fix the potential) and a `particle_bc` (`kill`, the default, `reflect` or `reinject`). `Case.object_named(name)` returns one. Also `Capabilities.objects`; an object's potential and particle condition are checked like those of a face.
- `Case.sources`: a list of particle sources, `VolumeSource` (a `rate_density` [m^-3 s^-1] in a `region`, by default the whole domain) and `SurfaceSource` (a `flux` [m^-2 s^-1] through a `face` such as `x/min`), told apart by `type` in a file. Both name a `species` of the case and may have a `loading` and a `temperature` of their own (`Source.distribution_over`); `rate(domain)` gives the particles per second over the axes of the domain, also in a cylindrical one. The case refuses a region outside the domain and a face that is periodic or the axis r = 0. Also `Domain.face_area`, `Capabilities.sources`, and `Normalization.rate_density` and `flux`; `Domain.check_region` names the axes along which a region leaves the domain and accepts a bound on the face up to rounding (1e-9 of the length), and `Domain.region_bounds` gives the corners of a region in the domain. `Domain.volume` refuses a cylindrical domain with three axes, whose angle it counted on top of the full turn.
- `Case.backgrounds`: a list of `BackgroundGas`, neutral gases the species collide with. A gas has a `particle` (or a `name` and a `mass`, for a molecule), a `temperature`, and a `pressure` [Pa] or a `number_density` [m^-3], from which the other follows by p = n k_B T; the file form writes the one that was given. Optional are a dimensionless density `profile` of x, y, z and a `drift`; `BackgroundGas.density_on` gives the density on the nodes of a `UniformGrid`. Also `Capabilities.backgrounds` and `background_profiles`, and `Normalization.pressure`.
- `Case.external_field`: an `ExternalField` with a `magnetic` [T] and an `electric` [V/m] field, each given by its components `x`, `y`, `z` (a number, a quantity or an expression) or by the `file` of a field map, whose path is held and not opened. The largest `|B|` (`Case.max_magnetic_field`) goes to the gyrofrequency and gyroradius criteria and scales unless `magnetic_field=` is given; where it is not known (a map, a time-dependent expression, no grid) they are warnings of value nan. Also `Capabilities.external_fields`, `Normalization.magnetic_field`, `UniformGrid.node_positions` and `SpaceFunction.coordinates`.
- `Case` files carry `schema_version`, the current version of the file form (`plasma_params.SCHEMA_VERSION`); `Case.to_dict` writes it, `Case.from_dict` checks and strips it and refuses an unknown version naming the found and expected ones, and `Case.json_schema` has it as a `const`. A file without it is read as the latest version. The JSON Schema of `Case` is published at `docs/public/case.schema.json` (served at `https://max-models.github.io/plasma-params/case.schema.json`), which the `yaml-language-server` header of case files names.
- `Case.to_file(path, provenance=...)` writes an optional mapping of run metadata (`code`, `code_version`, `plasma_params_version`, `git_hash`, optional ISO 8601 UTC `date`) in the sibling `<stem>.provenance.yaml`; invalid provenance (not a mapping, unknown keys, missing required keys, non-string values, a non-UTC date) raises `ValueError` before writing, and a failed write leaves no case without its metadata.
- A library of verification cases in `plasma_params.cases` next to `two_stream.yaml`: `landau_damping`, `ion_acoustic_wave`, `buneman`, `diocotron`, `collisionless_sheath` and `turner_ccp`, each a valid `Case` whose leading comments carry its expected result; `case_names`, `case_files` and `case_note` list them and read the notes, and duplicate case names, missing notes and malformed or unknown fields name the file. The example "Verification cases".
- `Case.from_file` names the file in malformed, unknown-field and validation errors; `FieldBCs.from_dict` rejects unknown keys inside an axis mapping and axis entries that are not mappings.
- `Case.replace(path, value)` returns a validated new case with one parameter changed by its dotted file path (a mapping key, a sequence index or a species name, e.g. `"species.e.temperature"`); `plasma_params.Scan` expands a case over named parameters with lists of values as products and equal-length zips.
- `Axis`: the face condition at r = 0 of a cylindrical domain for `FieldBCs` and `ParticleBCs`, only on one lower face; `Case` checks cylindrical coordinates and a zero lower bound and derives `Case.radial_axis`, and `scales.cell_volume` / the resolution checks use the cylindrical cell volume of that radial axis.
- `plasma_params.distributions` and `InitialLoading.distribution`: `Maxwellian` (the default), `Kappa`, `Beam`, `LossCone` and `Tabulated` velocity distributions with their moments (`density`, `drift`, temperatures, thermal speeds) and `evaluate(v)`; `Species.thermal_speed`, `temperatures` and the resolution checks use the distribution's moments.
- `plasma_params.boundary` waveforms: `DC`, `RF`, `DCRF`, `MultiFrequency`, `Pulse` and `Ramp`, typed time-dependent boundary values of `Dirichlet` and `Neumann` in the unit of the condition, evaluated at `t` [s] and written to the file as their parameters (`{"waveform": {"kind": ..., ...}}`); `Capabilities.waveforms` (all kinds by default), `field_values` `"waveform"` and `value_kind` name waveform support.
- `plasma_params.schema.validate(data, cls=Case)` and `validation_errors(data, cls=Case)` check a configuration mapping against the group's JSON Schema, naming each offending key and path (`SchemaError`); jsonschema is a runtime dependency.
- `Output.product_every`: a per-product interval in steps (the global `every` is the default), `Output.interval(product)` and `Output.records(step, num_steps, product)`; `path` is the run directory.

### Added

- `LoadingRegion.bounds(ndim, domain_lower=None, domain_upper=None)` expands the region to one lower and upper value per axis, with the whole domain when no box is given.

### Added

- `Case.from_file(path)` and `Case.to_file(path)` read and write a run as YAML, with the `# yaml-language-server: $schema=case.schema.json` header; pyyaml is a runtime dependency.
- `plasma_params.boundary.SpaceFunction`: a boundary value given as a typed Python function `def f(x: float, y: float, z: float, t: float) -> float` with its constants inside; its source is stored in the file, compared and evaluated, and a one-line expression is wrapped into the same form. Outside variables and a wrong signature are refused.

### Changed

- `FieldBCs.periodic(ndim)`, `FieldBCs.grounded(ndim)`, `ParticleBCs.periodic(ndim)`, `ParticleBCs.absorbing(ndim)` and `uniform` of both are removed. Give a case the one condition, `field_bcs=Dirichlet(0.0), particle_bcs=Kill()`; elsewhere name the axes, `FieldBCs(x=Periodic(), y=Periodic())`, or use `for_box(condition, ndim)`.
- A function given as a value (`Dirichlet(f)`, `MagneticField(z=f)`) is a plain `def f(x, y, z)`: its parameters are those of `x`, `y`, `z` and `t` that it needs, in any order, and annotations are optional. It had to be `def f(x: float, y: float, z: float, t: float) -> float`. Lambdas are still refused, as their source cannot be written to a file.
- A temperature given as a bare number above 1e-9 J is refused: `temperature=3` was 3 J (2e19 eV) where 3 eV was meant. Write `"3 eV"` or `3 * u.eV`; a number of joules such as `4.8e-19` is taken as before, and so are the plain numbers of a case with a `normalization`.
- The library cases ask for the product `density`, the name that a run's dataset has for it, instead of `number_density`. `Species.number_density` keeps its name.
- `plasma_params.boundary` imports astropy only for a value or a unit that needs a conversion.
- The docstrings follow the NumPy format, with the parameters, return values and errors of the public API; the API reference shows them as tables.
- CI: a pull request into `devel` runs the tests not marked `slow` on Python 3.13, and only the notebooks it changes. All of
  them run every night on `devel` and on pull requests into `main`. A failure of the nightly run opens an issue.
- The test coverage has a threshold: `pytest --cov` fails below 95 %.
- `RandomParams.generator` is the `Generator` enum (`PCG64`, `PCG64DXSM`, `MT19937`, `Philox`, `SFC64`), exported from `plasma_params`; the file form stays the plain names and a string in Python is converted. `GENERATORS` is removed.
- `SymbolicSpaceFunction` and the sympy dependency are gone; a boundary value is a number, a `SpaceFunction` or a `FaceProfile`, and the `func` entry of the file form holds `source` (plus `unit` and `length_unit`).

## [0.2.0] - 2026-12-19

### Added

- `plasma_params.domain.Domain`: the box (number of axes, bounds in metres, coordinates), which a code extends with its resolution.
- `debye_length` and `plasma_frequency` take arrays (numpy, cupy) elementwise; numpy 2 or newer is required.
- `plasma_params.domain.UniformGrid`: a `Domain` with `num_gridpoints` evenly spaced nodes per axis; `node_spacing` and `num_cells` count `n` cells on a periodic axis and `n - 1` on a bounded one, the periodic axes from flags or `FieldBCs.periodic_axes` (new). `Case.check_resolution` takes its spacing from a `UniformGrid` domain when `dx` is not given.
- `plasma_params.timing.Timing`: the time axis from any two of `dt`, `t_end` and `num_steps`.
- `plasma_params.species.Species`: a particle species, with mass and charge from the particle name, density, temperature, marker weight and particles per cell. A custom species has no particle: a name, a mass and a charge (`charge` in C or `charge_number`, any real number); `is_custom`, `is_electron` and `particle_data` tell what it is.
- `plasma_params.particle` (`plasma_params.particles`): particles by name (`"e-"`, `"Ar+"`, `"He-4 2+"`) with their mass, charge, element and isotope, moved from plasmacoll; it gives PlasmaPy's masses without PlasmaPy, which is no longer a dependency.
- `plasma_params.constants`: the elementary charge, the electronvolt, the vacuum permittivity, the Boltzmann constant, the electron mass and the speed of light.
- `Timing.t_start` (default 0) for a restart; `Timing.duration`.
- `plasma_params.case.Case`: the groups of a run together (domain, timing, species, field and particle boundaries, random numbers, `nvel`), read from and written to one mapping, and checked against each other: the boundaries along the axes of the domain, periodic field axes with periodic particles (also for the faces a species sets itself), complete run particle boundaries, species boundaries along the domain axes, distinct species names, loadings that fit `ndim` and `nvel`. `Case.group_classes` lets a code use its own groups.
- `plasma_params.capabilities.Capabilities`: what a code supports; `Case.check(capabilities)` raises one `UnsupportedError` that lists every unsupported feature.
- `plasma_params.scales`: Debye length (per species and total), plasma and cyclotron frequencies, also as `Species` properties, and `resolution_issues` / `Case.check_resolution(dx)`: the Debye length, plasma and cyclotron frequency, particle and light CFL and markers-per-Debye-length criteria a grid spacing and a time step breach.
- `plasma_params.schema` and `Params.json_schema()`: the JSON Schema of the file form of every group and of `Case`, from the dataclass fields (a field with a unit takes a number or a string with a unit, and names the unit in `x-unit`); `python -m plasma_params.schema Case` prints it.
- `Domain.check_region(region)`: a `LoadingRegion` inside the box.
- The example "Checks of a case"; "A run in YAML" uses `Case`.
- `ParticleBCs` may leave faces unset (`x: {max: reflect}`); `over(default)` fills them from the run's conditions, and `is_complete`, `unset_faces` and `check_complete` tell what is missing.
- `Species.particle_bcs`: a species' own conditions at the faces it names. `Species.temperatures(nvel)` and `thermal_speeds(nvel)`: per velocity component, from the loading's `temperatures` if given.
- `plasma_params.loading`: `InitialLoading`, `DensityPerturbation` and `LoadingRegion`, moved from picnic.
- `plasma_params.rng.RandomParams`: the seed and the bit generator, with independent streams per offset.
- `Params.normalize`, the step between the unit conversion and `validate`, and `Params.from_value` (`None`, an instance or its mapping).
- The examples "Domain and time", "Species and loading" and "A run in YAML".
- `plasma_params.output.Output`: what a run records (`products`, `None` for all), how often (`every` steps) and where (`path`, `None` keeps the records in memory); a `Case` group.
- `plasma_params.cases.case_file(name)`: case files that every code reads, starting with `two_stream` (two electron beams over cold protons, 2D); a `Case` written with a `UniformGrid` domain reads back as one.

### Changed

- The boundary conditions moved from `plasma_params.bc_params` to the package `plasma_params.boundary` (`values`, `field`, `particle`, `axes`). `Dirichlet`, `Neumann`, `Periodic`, `FieldBCs` and `ParticleBCs` are frozen `Params` dataclasses: they compare equal by value and round-trip through `to_dict` and `from_dict`.
- A constant boundary value is stored as a float in the unit of the condition (`Dirichlet("5 kV").value == 5000.0`); an expression stays a `SymbolicSpaceFunction`, a table a `FaceProfile`. `FieldBoundaryCondition.default_unit` is the unit.
- `SymbolicSpaceFunction` takes an expression only (a constant is a float), compares by expression and units, and raises `ValueError` for a coordinate the expression needs but was not given, or for symbols other than x, y, z and t.

### Fixed

- `ParticleBCs.to_dict` writes an axis with both faces unset as `{min: null, max: null}` (it wrote `{}`, which `from_dict` refuses); found by the round-trip tests.
- A temperature written in eV reads back as exactly the same number of joules (`with_unit_exact`: the shortest number in eV that reads back exactly, else joules; it could move by an ulp, and `0.03 eV` was written `0.029999999999999995 eV`); found by the new property-based round-trip tests of every group and of `Case`.
- `Timing` with steps too small to change a large `t_start` in floating point raises a clear error.
- `Domain.volume` is a method, `volume(radial_axis=None)`: a cylindrical domain gives its true volume about the radial axis the code names, and raises without one (it returned the Cartesian product).
- `Timing.times()` returns a numpy array instead of a list.
- `FieldBCs.from_dict` raises `ValueError` (not `AssertionError`) for an axis without `min` or `max`, names value, func and profile in its errors, and rejects keys other than x, y and z.

## [0.1.0] - 2026-12-18

### Added

- `plasma_params.units`, moved from `plasmacoll.units`: physical settings as astropy quantities, strings or bare numbers, stored as plain floats in the declared unit.
- `plasma_params.bc_params`, moved from `picnic.parameters.bc_params`: `FieldBCs`, `ParticleBCs`, `SymbolicSpaceFunction` and `FaceProfile`, in the form of picnic#774: `Dirichlet`, `Neumann` and `Periodic` conditions and the `ParticleBC` enum, given per axis (`FieldBCs(x=(Dirichlet(0.0), Dirichlet("5 kV")), y=Periodic())`).
- `plasma_params.Params`, the base class of a parameter group (unit fields converted, `validate`, `to_dict`, `from_dict`), and `plasma_params.testing.assert_roundtrip`.
