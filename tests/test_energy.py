
"""
Tests for the TRSW energy diagnostics.
"""

import numpy as np
import pytest

from energy import compute_energy


def test_energy_for_uniform_state():
    """Test energy calculation for uniform fields."""

    Ny, Nx = 4, 6

    D = np.full((Ny, Nx), 2.0)
    u = np.full((Ny, Nx + 1), 3.0)
    v = np.full((Ny + 1, Nx), 4.0)
    theta = np.full((Ny + 1, Nx + 1), 5.0)

    dx = 0.5
    dy = 0.25
    epsilon = 0.2
    F = 2.0

    energy = compute_energy(
        D, u, v, theta, dx, dy, epsilon, F
    )

    domain_area = Nx * dx * Ny * dy

    expected_kinetic = (
        0.5 * epsilon * 2.0 * (3.0**2 + 4.0**2)
        * domain_area
    )

    expected_potential = (
        2.0**2 * 5.0 / (2.0 * F**2)
        * domain_area
    )

    assert energy["kinetic_energy"] == pytest.approx(
        expected_kinetic
    )

    assert energy["potential_energy"] == pytest.approx(
        expected_potential
    )

    assert energy["total_energy"] == pytest.approx(
        expected_kinetic + expected_potential
    )


def test_zero_velocity_gives_zero_kinetic_energy():
    """Test that zero velocity produces zero kinetic energy."""

    Ny, Nx = 3, 5

    D = np.ones((Ny, Nx))
    u = np.zeros((Ny, Nx + 1))
    v = np.zeros((Ny + 1, Nx))
    theta = np.ones((Ny + 1, Nx + 1))

    energy = compute_energy(
        D, u, v, theta, 1.0, 1.0, 1.0, 1.0
    )

    assert energy["kinetic_energy"] == pytest.approx(0.0)


def test_zero_theta_gives_zero_potential_energy():
    """Test that zero buoyancy gives zero potential energy."""

    Ny, Nx = 3, 4

    D = np.ones((Ny, Nx))
    u = np.ones((Ny, Nx + 1))
    v = np.ones((Ny + 1, Nx))
    theta = np.zeros((Ny + 1, Nx + 1))

    energy = compute_energy(
        D, u, v, theta, 1.0, 1.0, 1.0, 2.0
    )

    assert energy["potential_energy"] == pytest.approx(0.0)


def test_invalid_u_shape_raises_error():
    """Test that an incorrect u shape raises ValueError."""

    D = np.ones((3, 4))
    u = np.ones((3, 4))
    v = np.ones((4, 4))
    theta = np.ones((4, 5))

    with pytest.raises(ValueError, match="u must have shape"):
        compute_energy(
            D, u, v, theta, 1.0, 1.0, 1.0, 1.0
        )


def test_zero_F_raises_error():
    """Test that F=0 raises ValueError."""

    D = np.ones((3, 4))
    u = np.ones((3, 5))
    v = np.ones((4, 4))
    theta = np.ones((4, 5))

    with pytest.raises(ValueError, match="F must be nonzero"):
        compute_energy(
            D, u, v, theta, 1.0, 1.0, 1.0, 0.0
        )
