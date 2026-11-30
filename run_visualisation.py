
"""
Run a TRSW simulation and visualise its initial and final states.
"""

import numpy as np
from config import ModelConfig
from solver import run_simulation
from visualisation import plot_initial_and_final


# Configure the simulation.
config = ModelConfig(
    Lx=2.0,
    Ly=1.0,
    Nx=64,
    Ny=32,
    epsilon=1.0,
    f=1.0,
    F=1.0,
    t_end=0.1,
    Nt=400,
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


# Run the simulation.
results = run_simulation(
    config,
    D0=D0,
    u0=u0,
    v0=v0,
    theta0=theta0,
)


# Plot and save the initial and final states.
plot_initial_and_final(
    results,
    save_directory="visualisations",
)
