"""The boundary-condition classes: per-axis arguments, checks and the file form."""

import astropy.units as u
import numpy as np
import pytest

from plasma_params import (
    Dirichlet,
    FieldBCs,
    Neumann,
    ParticleBC,
    ParticleBCs,
    Periodic,
)


def test_one_condition_covers_both_faces_and_a_pair_differs() -> None:
    """``x=c`` sets both faces; ``x=(lower, upper)`` each."""
    bcs = FieldBCs(x=(Neumann(), Dirichlet(-1 * u.kV)), y=Periodic())
    assert bcs.ndim == 2
    assert bcs.get_bc("x", "min").bc_type == "neumann"
    assert bcs.get_bc("x", "max").evaluate(x=0.0) == pytest.approx(-1000.0)
    assert bcs.get_bc("y", "max").bc_type == "periodic"


def test_a_periodic_face_needs_a_periodic_partner() -> None:
    """Periodic on one face only is rejected, as is a non-condition."""
    with pytest.raises(ValueError, match="periodic on both faces"):
        FieldBCs(x=(Periodic(), Dirichlet()))
    with pytest.raises(TypeError, match="Dirichlet, Neumann or Periodic"):
        FieldBCs(x="dirichlet")
    with pytest.raises(ValueError, match="needs a y"):
        FieldBCs(x=Dirichlet(), z=Dirichlet())


def test_an_unknown_particle_condition_is_rejected() -> None:
    """A misspelt name fails when the conditions are built."""
    with pytest.raises(ValueError, match="periodc"):
        ParticleBCs(x=(ParticleBC.PERIODIC, "periodc"))
    bcs = ParticleBCs(x=(ParticleBC.REFLECT, ParticleBC.KILL), y=ParticleBC.PERIODIC)
    assert bcs.get_bc("x", "min") is ParticleBC.REFLECT
    # simgeometry reads the name as ``bc_type``
    assert bcs.get_bc("y", "max").bc_type == "periodic"


def test_with_face_replaces_one_face() -> None:
    """The copy changes one face and leaves the original as it was."""
    bcs = FieldBCs.grounded(2)
    driven = bcs.with_face("y", "max", Dirichlet(5.0))
    assert driven.get_bc("y", "max").evaluate(x=0.0) == pytest.approx(5.0)
    assert bcs.get_bc("y", "max").evaluate(x=0.0) == pytest.approx(0.0)


def test_strings_with_units_and_expressions() -> None:
    """``"5 kV"`` is a quantity, an expression keeps its unit and length unit."""
    assert Dirichlet("5 kV").evaluate(x=0.0) == pytest.approx(5000.0)
    with pytest.raises(ValueError, match="in units of V"):
        Dirichlet(5 * u.m)
    wave = Dirichlet("cos((y / 20) * 2 * pi) + 9", unit="kV", length_unit="mm")
    assert wave.evaluate(y=np.array(0.010)) == pytest.approx(8000.0)
    assert Dirichlet("450 * sin(t)").is_time_dependent


def test_the_file_form_round_trips() -> None:
    """``to_dict`` and ``from_dict`` are inverse, ``length_unit`` included."""
    field = FieldBCs(
        x=(
            Neumann(),
            Dirichlet("cos((y / 20) * 2 * pi) + 9", unit="kV", length_unit="mm"),
        ),
        y=Periodic(),
    )
    params = field.to_dict()
    assert params["x"]["max"]["func"]["length_unit"] == "mm"
    again = FieldBCs.from_dict(params)
    assert again.to_dict() == params
    assert again.get_bc("x", "max").evaluate(y=np.array(0.010)) == pytest.approx(8000.0)
    particles = ParticleBCs(x=(ParticleBC.REFLECT, ParticleBC.KILL), y=ParticleBC.KILL)
    assert ParticleBCs.from_dict(particles.to_dict()).to_dict() == particles.to_dict()
