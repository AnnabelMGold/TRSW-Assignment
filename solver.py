"""
Main simulation driver for the staggered-grid TRSW model.

This module assembles the grid, initial conditions, RHS and
time integrator into a complete simulation.
"""

import numpy as np

from grid import create_staggered_grid
from initial_conditions import create_initial_conditions
from rhs_trsw import compute_trsw_rhs
from time_integrator import ssprk3_step
from energy import compute_energy


def run_simulation(
    config,
    D0=1.0,
    u0=0.0,
    v0=0.0,
    theta0=1.0,
    save_snapshots=False,
    snapshot_interval=1,
):
    """
    Run the TRSW model from t=0 to t_end.

    Parameters
    ----------
    config : ModelConfig
        Model configuration.

    D0 : float or callable
        Initial depth.

    u0 : float or callable
        Initial horizontal velocity.

    v0 : float or callable
        Initial vertical velocity.

    theta0 : float or callable
        Initial buoyancy.

    Returns
    -------
    dict
        Simulation results containing the grid, final state
        and time information.
    """

    # Create the staggered grid.
    grid = create_staggered_grid(config)

    # Generate the initial conditions on the grid.
    initial = create_initial_conditions(
        grid,
        D0=D0,
        u0=u0,
        v0=v0,
        theta0=theta0,
    )

    # Assemble the state in the order expected by the RHS.
    state = (
        initial.D.copy(),
        initial.u.copy(),
        initial.v.copy(),
        initial.theta.copy(),
    )

    # Time-step size.
    dt = config.compute_dt()

    #Bathymetry
    b = config.bathymetry(grid["Xc"], grid["Yc"])

    # Store the initial state for reference.
    initial_state = tuple(q.copy() for q in state)

    # Prepare energy storage.
    energy_history = {
        "time": [0.0],
        "kinetic_energy": [],
        "potential_energy": [],
        "total_energy": [],
        "relative_error": [],
    }

    # Calculate initial energy.
    initial_energy = compute_energy(
        state[0],
        state[1],
        state[2],
        state[3],
        grid["dx"],
        grid["dy"],
        config.epsilon,
        config.F,
    )

    initial_total_energy = initial_energy["total_energy"]

    # Record initial energy components.
    energy_history["kinetic_energy"].append(
        initial_energy["kinetic_energy"]
    )
    energy_history["potential_energy"].append(
        initial_energy["potential_energy"]
    )
    energy_history["total_energy"].append(
        initial_total_energy
    )
    energy_history["relative_error"].append(0.0)

    # Prepare optional storage for animation snapshots.
    snapshots = []
    snapshot_times = []

    if save_snapshots:
        if not isinstance(snapshot_interval, int) or snapshot_interval < 1:
            raise ValueError("snapshot_interval must be a positive integer.")

        snapshots.append(tuple(q.copy() for q in state))
        snapshot_times.append(0.0)

    # Model parameters passed to the combined RHS.
    rhs_args = (
        grid["dx"],
        grid["dy"],
        config.epsilon,
        config.f,
        config.F,
        b
    )

    # Advance the model in time.
    for step in range(config.Nt):

        # Print progress every 100 time steps.
        if step % 2500 == 0:
            print(f"Simulation progress: {step/config.Nt*100:.1f}%")

        state = ssprk3_step(
            state,
            dt,
            compute_trsw_rhs,
            *rhs_args,
        )

        # Calculate energy after the time step.
        current_energy = compute_energy(
            state[0],
            state[1],
            state[2],
            state[3],
            grid["dx"],
            grid["dy"],
            config.epsilon,
            config.F,
        )

        # Record energy components.
        energy_history["kinetic_energy"].append(
            current_energy["kinetic_energy"]
        )
        energy_history["potential_energy"].append(
            current_energy["potential_energy"]
        )
        energy_history["total_energy"].append(
            current_energy["total_energy"]
        )

        # Calculate relative energy error.
        if initial_total_energy != 0.0:
            relative_error = (
                abs(current_energy["total_energy"] - initial_total_energy)
                / abs(initial_total_energy)
            )
        else:
            relative_error = np.nan

        energy_history["relative_error"].append(relative_error)
        energy_history["time"].append((step + 1) * dt)

        # Save selected states for animation.
        if save_snapshots:
            if (step + 1) % snapshot_interval == 0 or step + 1 == config.Nt:
                snapshots.append(tuple(q.copy() for q in state))
                snapshot_times.append((step + 1) * dt)

    # Convert energy histories to NumPy arrays.
    energy_history = {
        key: np.asarray(values, dtype=float)
        for key, values in energy_history.items()
    }
    # Final time.
    final_time = config.Nt * dt

    # Package the results.
    return {
        "grid": grid,
        "initial_state": initial_state,
        "final_state": state,
        "dt": dt,
        "final_time": final_time,
        "snapshots": snapshots,
        "snapshot_times": snapshot_times,
        "energy": energy_history,
    }