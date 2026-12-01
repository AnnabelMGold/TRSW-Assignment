
"""
Numerical validation checks for the TRSW model.

Checks conservation, positivity, finite values and consistency
of the saved simulation snapshots.
"""

import numpy as np


def validate_simulation(
    results,
    mass_rtol=1e-8,
    mass_atol=1e-12,
    energy_rtol=1e-3,
):
    """
    Validate the numerical behaviour of a completed TRSW simulation.

    Parameters
    ----------
    results : dict
        Dictionary returned by run_simulation. Must contain
        grid, snapshots and snapshot_times.
    mass_rtol : float
        Relative tolerance for total depth conservation.
    mass_atol : float
        Absolute tolerance for total depth conservation.
    energy_rtol : float
        Relative tolerance for total energy conservation.

    Returns
    -------
    dict
        Summary of the validation results.

    Raises
    ------
    ValueError
        If snapshots are missing or incorrectly structured.
    FloatingPointError
        If a variable contains NaN or infinite values.
    RuntimeError
        If positivity or mass conservation checks fail.
    """
    snapshots = results["snapshots"]
    times = results["snapshot_times"]
    energy = results["energy"]
    energy_times = energy["time"]
    total_energy = energy["total_energy"]
    energy_relative_error = energy["relative_error"]

    if not snapshots:
        raise ValueError(
            "No snapshots available. Run with save_snapshots=True."
        )

    if len(snapshots) != len(times):
        raise ValueError(
            "The number of snapshots and snapshot times differs."
        )

    if not (
        len(energy_times)
        == len(total_energy)
        == len(energy_relative_error)
    ):
        raise ValueError(
            "The energy history arrays have inconsistent lengths."
        )

    if not np.all(np.isfinite(total_energy)):
        raise FloatingPointError(
            "Total energy contains NaN or infinite values."
        )

    grid = results["grid"]
    dx = grid["dx"]
    dy = grid["dy"]

    variable_names = ["D", "u", "v", "theta"]

    initial_shapes = [
        np.asarray(field).shape for field in snapshots[0]
    ]

    initial_total_depth = (
        np.sum(snapshots[0][0]) * dx * dy
    )

    max_relative_mass_error = 0.0
    minimum_depth = np.inf
    minimum_buoyancy = np.inf

    for step, (snapshot, time) in enumerate(
        zip(snapshots, times)
    ):
        if len(snapshot) != 4:
            raise ValueError(
                f"Snapshot at time {time} does not contain "
                "four model variables."
            )

        for index, (name, field) in enumerate(
            zip(variable_names, snapshot)
        ):
            field = np.asarray(field)

            if field.shape != initial_shapes[index]:
                raise ValueError(
                    f"{name} has an unexpected shape at time {time}."
                )

            if not np.all(np.isfinite(field)):
                raise FloatingPointError(
                    f"{name} contains NaN or infinite values "
                    f"at time {time}."
                )

        D, u, v, theta = snapshot

        if np.min(D) <= 0:
            raise RuntimeError(
                f"Depth positivity violated at time {time}. "
                f"Minimum depth: {np.min(D):.8e}"
            )

        if np.min(theta) <= 0:
            raise RuntimeError(
                f"Buoyancy positivity violated at time {time}. "
                f"Minimum buoyancy: {np.min(theta):.8e}"
            )

        total_depth = np.sum(D) * dx * dy
        mass_error = abs(total_depth - initial_total_depth)
        max_relative_energy_error = np.max(
            energy_relative_error
        )

        if max_relative_energy_error > energy_rtol:
            raise RuntimeError(
                "Energy conservation check failed. "
                f"Maximum relative error: "
                f"{max_relative_energy_error:.8e}, "
                f"tolerance: {energy_rtol:.8e}"
            )

        allowed_error = (
            mass_atol
            + mass_rtol * abs(initial_total_depth)
        )

        relative_error = mass_error / max(
            abs(initial_total_depth), mass_atol
        )

        max_relative_mass_error = max(
            max_relative_mass_error,
            relative_error,
        )

        if mass_error > allowed_error:
            raise RuntimeError(
                f"Depth conservation check failed at time {time}. "
                f"Relative error: {relative_error:.8e}"
            )

        minimum_depth = min(minimum_depth, np.min(D))
        minimum_buoyancy = min(
            minimum_buoyancy, np.min(theta)
        )

    summary = {
        "initial_total_depth": initial_total_depth,
        "max_relative_mass_error": max_relative_mass_error,
        "minimum_depth": minimum_depth,
        "minimum_buoyancy": minimum_buoyancy,
        "max_relative_energy_error": max_relative_energy_error,
    }

    print("\nTRSW numerical validation")
    print("--------------------------")
    print("Mass conservation: PASS")
    print("Energy conservation: PASS")
    print("Depth positivity:  PASS")
    print("Buoyancy positivity: PASS")
    print("Finite values:     PASS")
    print(
        f"Maximum relative mass error: "
        f"{max_relative_mass_error:.8e}"
    )
    print(
        f"Maximum relative energy error: "
        f"{max_relative_energy_error:.8e}"
    )
    print(f"Minimum depth:     {minimum_depth:.8e}")
    print(f"Minimum buoyancy:  {minimum_buoyancy:.8e}")

    return summary
