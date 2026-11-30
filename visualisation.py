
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
