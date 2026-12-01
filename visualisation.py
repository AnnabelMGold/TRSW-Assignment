
"""
Visualisation tools for the Thermal Rotating Shallow Water model.

This module plots the initial and final states of a TRSW simulation.

Fields are plotted at their native staggered-grid locations:
    D     : cell centres
    u     : vertical faces
    v     : horizontal faces
    theta : grid vertices
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


def plot_state(grid, state, title="TRSW state", save_path=None):
    """
    Plot all four TRSW fields at their native grid locations.

    Parameters
    ----------
    grid : dict
        Grid dictionary returned by create_staggered_grid().

    state : tuple
        State tuple in the order (D, u, v, theta).

    title : str
        Overall title for the figure.

    save_path : str or Path, optional
        If provided, save the figure to this location.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The generated figure.

    axes : numpy.ndarray
        Array containing the four plot axes.
    """

    D, u, v, theta = state

    # Create a 2-by-2 figure.
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8),
        constrained_layout=True,
    )

    fig.suptitle(title, fontsize=16)

    # Depth: cell-centred.
    plot = axes[0, 0].pcolormesh(
        grid["Xc"],
        grid["Yc"],
        D,
        shading="auto",
    )
    axes[0, 0].set_title("Depth D")
    fig.colorbar(plot, ax=axes[0, 0], label="D")

    # Horizontal velocity: vertical faces.
    plot = axes[0, 1].pcolormesh(
        grid["Xu"],
        grid["Yu"],
        u,
        shading="auto",
    )
    axes[0, 1].set_title("Horizontal velocity u")
    fig.colorbar(plot, ax=axes[0, 1], label="u")

    # Vertical velocity: horizontal faces.
    plot = axes[1, 0].pcolormesh(
        grid["Xv"],
        grid["Yv"],
        v,
        shading="auto",
    )
    axes[1, 0].set_title("Vertical velocity v")
    fig.colorbar(plot, ax=axes[1, 0], label="v")

    # Buoyancy: grid vertices.
    plot = axes[1, 1].pcolormesh(
        grid["Xtheta"],
        grid["Ytheta"],
        theta,
        shading="auto",
    )
    axes[1, 1].set_title("Buoyancy theta")
    fig.colorbar(plot, ax=axes[1, 1], label="theta")

    # Consistent axis formatting.
    for ax in axes.flat:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")

    # Save the figure if a path was supplied.
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, axes


def plot_initial_and_final(results, save_directory=None):
    """
    Plot the initial and final states from a simulation.

    Parameters
    ----------
    results : dict
        Dictionary returned by run_simulation().

    save_directory : str or Path, optional
        Directory in which to save the two figures.
        If omitted, figures are displayed but not saved.

    Returns
    -------
    tuple
        The initial and final matplotlib figures.
    """

    grid = results["grid"]
    initial_state = results["initial_state"]
    final_state = results["final_state"]
    final_time = results["final_time"]

    if save_directory is not None:
        save_directory = Path(save_directory)

        initial_path = save_directory / "initial_state.png"
        final_path = save_directory / "final_state.png"
    else:
        initial_path = None
        final_path = None

    # Plot the initial conditions.
    initial_fig, _ = plot_state(
        grid,
        initial_state,
        title="Initial TRSW state (t = 0)",
        save_path=initial_path,
    )

    # Plot the final conditions.
    final_fig, _ = plot_state(
        grid,
        final_state,
        title=f"Final TRSW state (t = {final_time:.4f})",
        save_path=final_path,
    )

    plt.show()

    return initial_fig, final_fig


def animate_simulation(results, interval=100, save_path=None):
    """
    Animate the evolution of all four TRSW fields.

    Parameters
    ----------
    results : dict
        Results returned by run_simulation(), with snapshots enabled.

    interval : int
        Delay between animation frames in milliseconds.

    save_path : str or Path, optional
        If provided, save the animation as a GIF.
        Requires Pillow to be installed.

    Returns
    -------
    animation : matplotlib.animation.FuncAnimation
        Animation object.
    """

    grid = results["grid"]
    snapshots = results["snapshots"]
    snapshot_times = results["snapshot_times"]

    # Calculate fixed colour limits across all animation frames.
    D_min = min(np.min(snapshot[0]) for snapshot in snapshots)
    D_max = max(np.max(snapshot[0]) for snapshot in snapshots)

    u_min = min(np.min(snapshot[1]) for snapshot in snapshots)
    u_max = max(np.max(snapshot[1]) for snapshot in snapshots)

    v_min = min(np.min(snapshot[2]) for snapshot in snapshots)
    v_max = max(np.max(snapshot[2]) for snapshot in snapshots)

    theta_min = min(np.min(snapshot[3]) for snapshot in snapshots)
    theta_max = max(np.max(snapshot[3]) for snapshot in snapshots)

    if not snapshots:
        raise ValueError(
            "No snapshots found. Run the simulation with save_snapshots=True."
        )

    # Create the figure and four plotting axes.
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8),
        constrained_layout=True,
    )

    fig.suptitle("TRSW simulation", fontsize=16)

    # Plot the first snapshot to initialise the animation.
    D, u, v, theta = snapshots[0]

    plot_D = axes[0, 0].pcolormesh(
        grid["Xc"], grid["Yc"], D, shading="auto", vmin=D_min, vmax=D_max
    )
    axes[0, 0].set_title("Depth D")
    fig.colorbar(plot_D, ax=axes[0, 0], label="D")

    plot_u = axes[0, 1].pcolormesh(
        grid["Xu"], grid["Yu"], u, shading="auto", vmin=u_min, vmax=u_max
    )
    axes[0, 1].set_title("Horizontal velocity u")
    fig.colorbar(plot_u, ax=axes[0, 1], label="u")

    plot_v = axes[1, 0].pcolormesh(
        grid["Xv"], grid["Yv"], v, shading="auto", vmin=v_min, vmax=v_max
    )
    axes[1, 0].set_title("Vertical velocity v")
    fig.colorbar(plot_v, ax=axes[1, 0], label="v")

    plot_theta = axes[1, 1].pcolormesh(
        grid["Xtheta"], grid["Ytheta"], theta, shading="auto", vmin=theta_min, vmax=theta_max
    )
    axes[1, 1].set_title("Buoyancy theta")
    fig.colorbar(plot_theta, ax=axes[1, 1], label="theta")

    for ax in axes.flat:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")

    # Update all four fields for each animation frame.
    def update(frame):
        D, u, v, theta = snapshots[frame]

        plot_D.set_array(D.ravel())
        plot_u.set_array(u.ravel())
        plot_v.set_array(v.ravel())
        plot_theta.set_array(theta.ravel())

        fig.suptitle(
            f"TRSW simulation: t = {snapshot_times[frame]:.4f}",
            fontsize=16,
        )

        return plot_D, plot_u, plot_v, plot_theta

    animation = FuncAnimation(
        fig,
        update,
        frames=len(snapshots),
        interval=interval,
        blit=False,
        repeat=True,
    )

    # Save as GIF if a path is provided.
    if save_path is not None:
        animation.save(
            save_path,
            writer="pillow",
            fps=max(1, 1000 // interval),
        )

    plt.show()

    return animation


def plot_depth_diagnostics(results, save_path=None):
    """
    Plot minimum and maximum depth throughout a TRSW simulation.

    Parameters
    ----------
    results : dict
        Dictionary returned by run_simulation. Must contain
        snapshots and snapshot_times.
    save_path : str or Path, optional
        File path at which to save the diagnostic figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The diagnostic figure.
    axes : numpy.ndarray
        Array containing the two plot axes.
    """
    snapshots = results["snapshots"]
    times = np.asarray(results["snapshot_times"])

    if not snapshots:
        raise ValueError(
            "No snapshots available. Run the simulation with "
            "save_snapshots=True."
        )

    minimum_depth = [
        np.min(snapshot[0])
        for snapshot in snapshots
    ]

    maximum_depth = [
        np.max(snapshot[0])
        for snapshot in snapshots
    ]

    fig, axes = plt.subplots(2, 1, figsize=(9, 7))

    axes[0].plot(times, minimum_depth)
    axes[0].set_title("Minimum depth")
    axes[0].set_ylabel("Minimum D")
    axes[0].set_xlabel("Time")
    axes[0].grid(True)

    axes[1].plot(times, maximum_depth)
    axes[1].set_title("Maximum depth")
    axes[1].set_ylabel("Maximum D")
    axes[1].set_xlabel("Time")
    axes[1].grid(True)

    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()

    return fig, axes

def plot_energy_diagnostics(results, save_path=None):
    """
    Plot total energy and relative energy error throughout a simulation.

    Parameters
    ----------
    results : dict
        Dictionary returned by run_simulation().
    save_path : str or Path, optional
        File path at which to save the diagnostic figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The diagnostic figure.
    axes : numpy.ndarray
        Array containing the two plot axes.
    """
    energy = results["energy"]

    times = energy["time"]
    total_energy = energy["total_energy"]
    relative_error = energy["relative_error"]

    fig, axes = plt.subplots(2, 1, figsize=(9, 7))

    axes[0].plot(times, total_energy)
    axes[0].set_title("Total energy")
    axes[0].set_ylabel("Energy")
    axes[0].set_xlabel("Time")
    axes[0].grid(True)

    axes[1].plot(times, relative_error)
    axes[1].set_title("Relative energy error")
    axes[1].set_ylabel("Relative error")
    axes[1].set_xlabel("Time")
    axes[1].grid(True)

    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()

    return fig, axes

def report_state_changes(results):
    """
    Report the maximum absolute change in each model variable
    between the initial and final states.
    """
    initial = results["initial_state"]
    final = results["final_state"]

    names = ["D", "u", "v", "theta"]

    print("\nMaximum absolute changes")
    print("------------------------")

    for name, initial_field, final_field in zip(
        names, initial, final
    ):
        change = np.max(np.abs(final_field - initial_field))
        initial_max = np.max(np.abs(initial_field))

        print(f"{name:8s}: {change:.8e}")
        print(f"         Initial maximum magnitude: {initial_max:.8e}")