# Changelog

All notable changes to this project are documented in this file and maintained manually. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.1.0] - 2026-12-18

### Added

- `plasma_params.units`, moved from `plasmacoll.units`: physical settings as astropy quantities, strings or bare numbers, stored as plain floats in the declared unit.
- `plasma_params.bc_params`, moved from `picnic.parameters.bc_params`: `FieldBCs`, `ParticleBCs`, `SymbolicSpaceFunction` and `FaceProfile`, in the form of picnic#774: `Dirichlet`, `Neumann` and `Periodic` conditions and the `ParticleBC` enum, given per axis (`FieldBCs(x=(Dirichlet(0.0), Dirichlet("5 kV")), y=Periodic())`).
- `plasma_params.Params`, the base class of a parameter group (unit fields converted, `validate`, `to_dict`, `from_dict`), and `plasma_params.testing.assert_roundtrip`.
