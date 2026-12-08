
"""
Run TRSW simulations for a list of bathymetry scales
and visualise the results.
"""

import numpy as np

from config import ModelConfig
from solver import run_simulation
from validation import validate_simulation

from visualisation import (
    plot_initial_and_final,
    plot_states_at_times,
    animate_simulation,
    plot_depth_diagnostics,
    plot_energy_diagnostics,
    report_state_changes,
)


# ============================================================
# USER SETTINGS
# ============================================================

# Bathymetry scales to investigate.
b_scales = [1.0]

# Times at which to save plots.
plot_times = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]

# Simulation parameters.
Lx = 1.0
Ly = 1.0
Nx = 100
Ny = 100
epsilon = 0.05
f = 1.0
F = 1.0
t_end = 1.0
Nt = 10000

# Snapshot settings.
snapshot_interval = 100

# Visualisation settings.
save_directory = "visualisations"
animation_interval = 500


# ============================================================
# INITIAL CONDITIONS
# ============================================================

D0 = lambda X, Y: (
    1.0
    + 0.1 * np.cos(2.0 * np.pi * X / Lx)
    * np.cos(2.0 * np.pi * Y / Ly)
)

u0 = lambda X, Y: (
    0.5 * np.sin(np.pi * X / Lx)
    * np.sin(2.0 * np.pi * Y / Ly)
)

v0 = lambda X, Y: (
    0.5 * np.sin(2.0 * np.pi * X / Lx)
    * np.sin(np.pi * Y / Ly)
)

theta0 = lambda X, Y: (
    1.0
    + 0.2 * np.sin(np.pi * X / Lx)
    * np.sin(np.pi * Y / Ly)
)


# ============================================================
# RUN SIMULATIONS
# ============================================================

for b_scale in b_scales:

    print("\n" + "=" * 60)
    print(f"Running simulation: b_scale = {b_scale}")
    print("=" * 60)

    # Create filename identifier.
    filename_middle = f"{b_scale:g}bathymetry"

    # Define Gaussian seamount bathymetry.
    bathymetry = lambda x, y: (
        b_scale * np.exp(
            -((x - 0.5)**2 + (y - 0.5)**2) / 0.02
        )
    )

    # Configure the simulation.
    config = ModelConfig(
        Lx=Lx,
        Ly=Ly,
        Nx=Nx,
        Ny=Ny,
        epsilon=epsilon,
        f=f,
        F=F,
        t_end=t_end,
        Nt=Nt,
        bathymetry=bathymetry,
    )

    # Run simulation and save snapshots.
    results = run_simulation(
        config,
        D0=D0,
        u0=u0,
        v0=v0,
        theta0=theta0,
        save_snapshots=True,
        snapshot_interval=snapshot_interval,
    )

    # Optional validation.
    # validate_simulation(results)

    # Plot initial and final states.
    plot_initial_and_final(
        results,
        save_directory=save_directory,
        filename_middle=filename_middle,
    )

    # Plot states at selected simulation times.
    plot_states_at_times(
        results,
        times=plot_times,
        save_directory=save_directory,
        filename_middle=filename_middle,
    )

    # Report changes between initial and final states.
    #report_state_changes(results)

    # Optional depth diagnostics.
    # plot_depth_diagnostics(
    #     results,
    #     save_path=f"{save_directory}/depth_{filename_middle}.png",
    # )

    # Optional energy diagnostics.
    # plot_energy_diagnostics(
    #     results,
    #     save_path=f"{save_directory}/energy_{filename_middle}.png",
    # )

    # Animate the simulation.
    # animate_simulation(
    #     results,
    #     interval=animation_interval,
    #     save_path=f"{save_directory}/animation_{filename_middle}.gif",
    # )

    print(f"Finished simulation: b_scale = {b_scale}")


print("\nAll simulations completed.")
