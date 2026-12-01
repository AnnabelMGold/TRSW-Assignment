
"""
Energy diagnostics for the Thermal Rotating Shallow Water (TRSW) model.

This module calculates the kinetic, potential and total energy of the
TRSW model on the staggered grid.

The discrete energy is evaluated at cell centres. The velocity
components and buoyancy are interpolated from their staggered
locations to cell centres before evaluating the energy density.

The continuous energy expression is:

    E = integral [
        epsilon / 2 * D * (u**2 + v**2)
        + D**2 * theta / (2 * F**2)
    ] dA

The discrete energy is calculated by summing the energy density
over the cell-centred grid, multiplied by the cell area.

Inputs:
    D       : Cell-centred depth, shape (Ny, Nx).
    u       : Vertical-face velocity, shape (Ny, Nx+1).
    v       : Horizontal-face velocity, shape (Ny+1, Nx).
    theta   : Vertex-centred buoyancy, shape (Ny+1, Nx+1).
    dx, dy  : Grid spacings.
    epsilon : Rossby number.
    F       : Parameter in gamma = sqrt(theta) / F.

Outputs:
    A dictionary containing:
        kinetic_energy
        potential_energy
        total_energy
"""


import numpy as np


def compute_energy(D, u, v, theta, dx, dy, epsilon, F):
    """
    Calculate kinetic, potential and total energy.

    The velocity components and buoyancy are interpolated to
    cell centres using arithmetic averages.

    Parameters
    ----------
    D : numpy.ndarray
        Cell-centred depth, shape (Ny, Nx).

    u : numpy.ndarray
        Velocity in the x-direction, defined on vertical faces,
        shape (Ny, Nx+1).

    v : numpy.ndarray
        Velocity in the y-direction, defined on horizontal faces,
        shape (Ny+1, Nx).

    theta : numpy.ndarray
        Vertex-centred buoyancy, shape (Ny+1, Nx+1).

    dx, dy : float
        Grid spacings.

    epsilon : float
        Rossby number.

    F : float
        Parameter in gamma = sqrt(theta) / F.
        Must be nonzero.

    Returns
    -------
    dict
        Dictionary containing kinetic_energy, potential_energy
        and total_energy, each as a float.

    Raises
    ------
    ValueError
        If array shapes are inconsistent or F is zero.
    """

    D = np.asarray(D, dtype=float)
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    theta = np.asarray(theta, dtype=float)

    if D.ndim != 2:
        raise ValueError("D must be a two-dimensional array.")

    Ny, Nx = D.shape

    if u.shape != (Ny, Nx + 1):
        raise ValueError(
            f"u must have shape {(Ny, Nx + 1)}, "
            f"but has shape {u.shape}."
        )

    if v.shape != (Ny + 1, Nx):
        raise ValueError(
            f"v must have shape {(Ny + 1, Nx)}, "
            f"but has shape {v.shape}."
        )

    if theta.shape != (Ny + 1, Nx + 1):
        raise ValueError(
            f"theta must have shape {(Ny + 1, Nx + 1)}, "
            f"but has shape {theta.shape}."
        )

    if F == 0:
        raise ValueError("F must be nonzero.")

    # Interpolate u from vertical faces to cell centres.
    u_c = 0.5 * (u[:, :-1] + u[:, 1:])

    # Interpolate v from horizontal faces to cell centres.
    v_c = 0.5 * (v[:-1, :] + v[1:, :])

    # Interpolate theta from vertices to cell centres.
    theta_c = 0.25 * (
        theta[:-1, :-1]
        + theta[:-1, 1:]
        + theta[1:, :-1]
        + theta[1:, 1:]
    )

    # Cell-centred kinetic energy density.
    kinetic_energy_density = (
        0.5 * epsilon * D * (u_c**2 + v_c**2)
    )

    # Cell-centred potential energy density.
    potential_energy_density = (
        D**2 * theta_c / (2.0 * F**2)
    )

    # Integrate over the domain.
    cell_area = dx * dy

    kinetic_energy = float(
        np.sum(kinetic_energy_density) * cell_area
    )

    potential_energy = float(
        np.sum(potential_energy_density) * cell_area
    )

    total_energy = kinetic_energy + potential_energy

    return {
        "kinetic_energy": kinetic_energy,
        "potential_energy": potential_energy,
        "total_energy": total_energy,
    }
