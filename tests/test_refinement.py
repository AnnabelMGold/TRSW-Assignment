"""
Quantitative grid-refinement test for the coupled TRSW solver.
"""

import numpy as np

from config import ModelConfig
from solver import run_simulation


def _run_refinement_case(Nx, Ny, Nt):
    """Run the coupled solver on a specified grid resolution."""

    config = ModelConfig(
        Lx=2.0,
        Ly=1.0,
        Nx=Nx,
        Ny=Ny,
        epsilon=1.0,
        f=1.0,
        F=1.0,
        t_end=0.1,
        Nt=Nt,
    )

    D0 = lambda X, Y: 1.0 + 0.1 * np.cos(
        2.0 * np.pi * X / 2.0
    ) * np.cos(2.0 * np.pi * Y / 1.0)

    u0 = lambda X, Y: 0.5 * np.sin(
        np.pi * X / 2.0
    ) * np.sin(2.0 * np.pi * Y / 1.0)

    v0 = lambda X, Y: 0.5 * np.sin(
        2.0 * np.pi * X / 2.0
    ) * np.sin(np.pi * Y / 1.0)

    theta0 = lambda X, Y: 1.0 + 0.2 * np.sin(
        np.pi * X / 2.0
    ) * np.sin(np.pi * Y / 1.0)

    result = run_simulation(
        config,
        D0=D0,
        u0=u0,
        v0=v0,
        theta0=theta0,
    )

    return result["final_state"][0]


def test_grid_refinement_convergence_rate():
    """Compare depth fields across successive grid refinements."""

    D_coarse = _run_refinement_case(16, 8, 100)
    D_medium = _run_refinement_case(32, 16, 200)
    D_fine = _run_refinement_case(64, 32, 400)

    # Average the finer cell-centred depth values onto the coarser grid.
    D_medium_on_coarse = D_medium.reshape(
        8, 2, 16, 2
    ).mean(axis=(1, 3))

    D_fine_on_medium = D_fine.reshape(
        16, 2, 32, 2
    ).mean(axis=(1, 3))

    D_fine_on_coarse = D_fine_on_medium.reshape(
        8, 2, 16, 2
    ).mean(axis=(1, 3))

    error_coarse_medium = np.linalg.norm(
        D_coarse - D_medium_on_coarse
    )

    error_medium_fine = np.linalg.norm(
        D_medium - D_fine_on_medium
    )

    error_coarse_fine = np.linalg.norm(
        D_coarse - D_fine_on_coarse
    )

    print("\nGrid-refinement errors:")
    print(f"Coarse-medium: {error_coarse_medium:.8e}")
    print(f"Medium-fine:   {error_medium_fine:.8e}")
    print(f"Coarse-fine:   {error_coarse_fine:.8e}")

    assert error_medium_fine < error_coarse_medium