
"""
Run a TRSW simulation and visualise its initial and final states.
"""

import numpy as np
from config import ModelConfig
from solver import run_simulation
from validation import validate_simulation
from visualisation import (
    plot_initial_and_final,
    animate_simulation,
    plot_depth_diagnostics,
    plot_energy_diagnostics,
    report_state_changes,
)

# Configure the simulation.
config = ModelConfig(
    Lx=1.0,
    Ly=1.0,
    Nx=100,
    Ny=100,
    epsilon=0.1,
    f=1.0,
    F=1.0,
    t_end=1,
    Nt=10000,
)


# Define initial conditions.
D0 = lambda X, Y: (
    1.0
    + 0.1 * np.cos(2.0 * np.pi * X / config.Lx)
    * np.cos(2.0 * np.pi * Y / config.Ly)
)

u0 = lambda X, Y: (
    0.5 * np.sin(np.pi * X / config.Lx)
    * np.sin(2.0 * np.pi * Y / config.Ly)
)

v0 = lambda X, Y: (
    0.5 * np.sin(2.0 * np.pi * X / config.Lx)
    * np.sin(np.pi * Y / config.Ly)
)

theta0 = lambda X, Y: (
    1.0
    + 0.2 * np.sin(np.pi * X / config.Lx)
    * np.sin(np.pi * Y / config.Ly)
)

# Run the simulation and save selected snapshots.
results = run_simulation(
    config,
    D0=D0,
    u0=u0,
    v0=v0,
    theta0=theta0,
    save_snapshots=True,
    snapshot_interval=10,
)

#validation
validate_simulation(results)

# Plot the initial and final states as before.
plot_initial_and_final(
    results,
    save_directory="visualisations",
)

report_state_changes(results)

plot_depth_diagnostics(
    results,
    save_path="visualisations/depth_diagnostics.png",
)

plot_energy_diagnostics(
    results,
    save_path="visualisations/energy_diagnostics.png",
)

# Animate the simulation.
animate_simulation(
    results,
    interval=100,
    save_path="visualisations/trsw_animation.gif",
)
