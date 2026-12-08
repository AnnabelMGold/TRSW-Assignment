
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




def plot_state(
    grid,
    state,
    title=None,
    save_path=None,
    time=None,
    colour_limits=None,
    show_colourbars=True,
):
    """
    Plot all four TRSW fields at their native grid locations,
    arranged vertically in a single column.

    Parameters
    ----------
    grid : dict
        Grid dictionary returned by create_staggered_grid().

    state : tuple
        State tuple in the order (D, u, v, theta).

    title : str, optional
        Overall figure title.

    save_path : str or Path, optional
        If provided, save the figure to this location.

    time : float, optional
        Simulation time displayed at the bottom of the figure.

    colour_limits : list of tuples, optional
        Fixed (minimum, maximum) colour limits for each field,
        in the order (D, u, v, theta).

    show_colourbars : bool
        Whether to display colourbars for the four fields.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The generated figure.

    axes : numpy.ndarray
        Array containing the four plot axes.
    """

    D, u, v, theta = state

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(16, 10),
        constrained_layout=True,
    )

    # Overall title, when supplied.
    if title is not None:
        fig.suptitle(title, fontsize=16)

    # Simulation time, when supplied.
    if time is not None:
        fig.text(
            0.5,
            0.01,
            f"t = {time:.1f}",
            ha="center",
            fontsize=14,
        )

    # Depth: cell-centred.
    plot = axes[0].pcolormesh(
        grid["Xc"],
        grid["Yc"],
        D,
        shading="auto",
        vmin=None if colour_limits is None else colour_limits[0][0],
        vmax=None if colour_limits is None else colour_limits[0][1],
    )
    axes[0].set_title("D")
    if show_colourbars:
        fig.colorbar(plot, ax=axes[0], label="D", shrink=0.4)

    # Horizontal velocity: vertical faces.
    plot = axes[1].pcolormesh(
        grid["Xu"],
        grid["Yu"],
        u,
        shading="auto",
        vmin=None if colour_limits is None else colour_limits[1][0],
        vmax=None if colour_limits is None else colour_limits[1][1],
    )
    axes[1].set_title("u")
    if show_colourbars:
        fig.colorbar(plot, ax=axes[1], label="u", shrink=0.4)

    # Vertical velocity: horizontal faces.
    plot = axes[2].pcolormesh(
        grid["Xv"],
        grid["Yv"],
        v,
        shading="auto",
        vmin=None if colour_limits is None else colour_limits[2][0],
        vmax=None if colour_limits is None else colour_limits[2][1],
    )
    axes[2].set_title("v")
    if show_colourbars:
        fig.colorbar(plot, ax=axes[2], label="v", shrink=0.4)

    # Buoyancy: grid vertices.
    plot = axes[3].pcolormesh(
        grid["Xtheta"],
        grid["Ytheta"],
        theta,
        shading="auto",
        vmin=None if colour_limits is None else colour_limits[3][0],
        vmax=None if colour_limits is None else colour_limits[3][1],
    )
    axes[3].set_title("theta")
    if show_colourbars:
        fig.colorbar(plot, ax=axes[3], label="theta", shrink=0.4)

    # Consistent axis formatting.
    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")

    # Save the figure if a path was supplied.
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, axes




def plot_initial_and_final(results, save_directory=None, filename_middle=""):
    """
    Plot the initial and final states from a simulation.

    Parameters
    ----------
    results : dict
        Dictionary returned by run_simulation().

    save_directory : str or Path, optional
        Directory in which to save the two figures.

    filename_middle : str
        Custom text inserted into the filenames.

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

        initial_path = save_directory / f"initial_{filename_middle}.png"
        final_path = save_directory / f"final_{filename_middle}.png"
    else:
        initial_path = None
        final_path = None

    # Plot the initial conditions.
    initial_fig, _ = plot_state(
        grid,
        initial_state,
        title= "Initial TRSW state",
        time=0.0,
        save_path=initial_path,
    )

    # Plot the final conditions.
    final_fig, _ = plot_state(
        grid,
        final_state,
        title="Final TRSW state",
        time=final_time,
        save_path=final_path,
    )

    plt.show()

    return initial_fig, final_fig



def plot_states_at_times(
    results,
    times,
    save_directory,
    filename_middle="",
):
    """
    Save visualisations at specified simulation times.

    The closest available snapshot is selected for each
    requested time. All plots use consistent colour limits.

    Only the final generated plot displays colourbars.

    Parameters
    ----------
    results : dict
        Dictionary returned by run_simulation(), with snapshots enabled.

    times : list of float
        Simulation times at which to generate plots.

    save_directory : str or Path
        Directory in which to save the figures.

    filename_middle : str
        Custom text inserted into the filenames.

    Returns
    -------
    list of Path
        Paths to the saved figures.
    """

    grid = results["grid"]
    snapshots = results["snapshots"]
    snapshot_times = np.asarray(results["snapshot_times"])

    if not snapshots:
        raise ValueError(
            "No snapshots available. Run the simulation with "
            "save_snapshots=True."
        )

    if len(snapshots) != len(snapshot_times):
        raise ValueError(
            "The number of snapshots does not match "
            "the number of snapshot times."
        )

    times = list(times)

    if not times:
        raise ValueError("At least one plotting time must be supplied.")

    # Calculate fixed colour limits across all snapshots.
    colour_limits = []

    for field_index in range(4):
        field_min = min(
            np.min(snapshot[field_index])
            for snapshot in snapshots
        )

        field_max = max(
            np.max(snapshot[field_index])
            for snapshot in snapshots
        )

        colour_limits.append((field_min, field_max))

    save_directory = Path(save_directory)
    save_directory.mkdir(parents=True, exist_ok=True)

    saved_paths = []

    for time_index, requested_time in enumerate(times):

        # Find the closest available snapshot.
        index = np.argmin(
            np.abs(snapshot_times - requested_time)
        )

        actual_time = snapshot_times[index]
        state = snapshots[index]

        # Construct the filename.
        filename = (
            f"TRSW_{filename_middle}_t_{actual_time:.2f}.png"
        )

        save_path = save_directory / filename

        # Display colourbars only on the final requested plot.
        show_colourbars = time_index == len(times) - 1

        # Generate and save the figure.
        fig, _ = plot_state(
            grid,
            state,
            time=actual_time,
            save_path=save_path,
            colour_limits=colour_limits,
            show_colourbars=show_colourbars,
        )

        plt.close(fig)

        saved_paths.append(save_path)

        print(
            f"Saved plot at t = {actual_time:.4f}: {save_path}"
        )

    return saved_paths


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