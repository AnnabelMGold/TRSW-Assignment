import numpy as np

from config import ModelConfig
from solver import run_simulation


def test_solver_shapes():
    config = ModelConfig(
        Lx=2.0,
        Ly=1.0,
        Nx=6,
        Ny=5,
        epsilon=1.0,
        f=1.0,
        F=1.0,
        t_end=0.1,
        Nt=10,
    )

    result = run_simulation(config)

    D, u, v, theta = result["final_state"]

    assert D.shape == (5, 6)
    assert u.shape == (5, 7)
    assert v.shape == (6, 6)
    assert theta.shape == (6, 7)


def test_stationary_uniform_state():
    config = ModelConfig(
        Lx=1.0,
        Ly=1.0,
        Nx=6,
        Ny=5,
        epsilon=1.0,
        f=1.0,
        F=1.0,
        t_end=0.1,
        Nt=10,
        bathymetry= lambda x, y: 0.0
    )

    result = run_simulation(config)

    D, u, v, theta = result["final_state"]

    assert np.allclose(D, 1.0)
    assert np.allclose(u, 0.0)
    assert np.allclose(v, 0.0)
    assert np.allclose(theta, 1.0)


def test_initial_and_final_state():
    config = ModelConfig(
        Lx=1.0,
        Ly=1.0,
        Nx=6,
        Ny=5,
        epsilon=1.0,
        f=1.0,
        F=1.0,
        t_end=0.2,
        Nt=20,
    )

    result = run_simulation(config)

    initial_state = result["initial_state"]
    final_state = result["final_state"]

    assert len(initial_state) == 4
    assert len(final_state) == 4

    for q_initial, q_final in zip(initial_state, final_state):
        assert q_initial.shape == q_final.shape


def test_final_time_and_dt():
    config = ModelConfig(
        Lx=1.0,
        Ly=1.0,
        Nx=6,
        Ny=5,
        epsilon=1.0,
        f=1.0,
        F=1.0,
        t_end=0.2,
        Nt=20,
    )

    result = run_simulation(config)

    assert np.isclose(result["dt"], 0.01)
    assert np.isclose(result["final_time"], config.t_end)


def test_initial_conditions_passed_to_solver():
    config = ModelConfig(
        Lx=2.0,
        Ly=1.0,
        Nx=6,
        Ny=5,
        epsilon=1.0,
        f=1.0,
        F=1.0,
        t_end=0.1,
        Nt=10,
    )

    result = run_simulation(
        config,
        D0=2.0,
        u0=0.0,
        v0=0.0,
        theta0=3.0,
    )

    D, u, v, theta = result["initial_state"]

    assert np.allclose(D, 2.0)
    assert np.allclose(theta, 3.0)
    assert np.allclose(u, 0.0)
    assert np.allclose(v, 0.0)

def test_buoyancy_boundary_preserved_during_simulation():
    """The buoyancy boundary values should remain unchanged during evolution."""
    config = ModelConfig(
        Lx=2.0,
        Ly=1.0,
        Nx=6,
        Ny=5,
        epsilon=1.0,
        f=1.0,
        F=1.0,
        t_end=0.001,
        Nt=10,
    )

    theta0 = lambda X, Y: (
        2.0
        + np.sin(np.pi * X / config.Lx)
        * np.sin(np.pi * Y / config.Ly)
    )

    u0 = lambda X, Y: np.sin(np.pi * X / config.Lx)

    result = run_simulation(
        config,
        theta0=theta0,
        u0=u0,
    )

    theta_initial = result["initial_state"][3]
    theta_final = result["final_state"][3]

    np.testing.assert_allclose(theta_final[0, :], theta_initial[0, :])
    np.testing.assert_allclose(theta_final[-1, :], theta_initial[-1, :])
    np.testing.assert_allclose(theta_final[:, 0], theta_initial[:, 0])
    np.testing.assert_allclose(theta_final[:, -1], theta_initial[:, -1])

    assert not np.allclose(
        theta_final[1:-1, 1:-1],
        theta_initial[1:-1, 1:-1],
    )

def test_depth_conservation_over_simulation():
    """Verify that total depth is conserved throughout a simulation."""

    config = ModelConfig(
        Lx=2.0,
        Ly=1.0,
        Nx=20,
        Ny=12,
        epsilon=1.0,
        f=1.0,
        F=1.0,
        t_end=0.1,
        Nt=100,
    )

    # Nonuniform initial depth.
    D0 = lambda X, Y: (
        1.0
        + 0.1
        * np.cos(2 * np.pi * X / config.Lx)
        * np.cos(2 * np.pi * Y / config.Ly)
    )

    # Initial velocities satisfying the impermeable wall condition.
    u0 = lambda X, Y: (
        np.sin(np.pi * X / config.Lx)
        * np.sin(2 * np.pi * Y / config.Ly)
    )

    v0 = lambda X, Y: (
        np.sin(2 * np.pi * X / config.Lx)
        * np.sin(np.pi * Y / config.Ly)
    )

    result = run_simulation(
        config,
        D0=D0,
        u0=u0,
        v0=v0,
        theta0=1.0,
    )

    D_initial = result["initial_state"][0]
    D_final = result["final_state"][0]

    dx = result["grid"]["dx"]
    dy = result["grid"]["dy"]

    mass_initial = np.sum(D_initial) * dx * dy
    mass_final = np.sum(D_final) * dx * dy

    assert np.isclose(
        mass_final,
        mass_initial,
        rtol=1e-12,
        atol=1e-12,
    )

def test_normal_velocity_boundary_preserved_during_simulation():
    """Verify that normal velocities remain zero at all walls."""

    config = ModelConfig(
        Lx=2.0,
        Ly=1.0,
        Nx=20,
        Ny=12,
        epsilon=1.0,
        f=1.0,
        F=1.0,
        t_end=0.1,
        Nt=100,
    )

    u0 = lambda X, Y: (
        np.sin(np.pi * X / config.Lx)
        * np.sin(2 * np.pi * Y / config.Ly)
    )

    v0 = lambda X, Y: (
        np.sin(2 * np.pi * X / config.Lx)
        * np.sin(np.pi * Y / config.Ly)
    )

    result = run_simulation(
        config,
        u0=u0,
        v0=v0,
    )

    u_final = result["final_state"][1]
    v_final = result["final_state"][2]

    # Normal velocity must remain zero on the left and right walls.
    np.testing.assert_allclose(u_final[:, 0], 0.0)
    np.testing.assert_allclose(u_final[:, -1], 0.0)

    # Normal velocity must remain zero on the bottom and top walls.
    np.testing.assert_allclose(v_final[0, :], 0.0)
    np.testing.assert_allclose(v_final[-1, :], 0.0)

import pytest


@pytest.mark.parametrize("Nt", [20, 40, 80, 160])
def test_timestep_stability_sweep(Nt):
    """Test coupled solver stability at varying time-step sizes."""

    config = ModelConfig(
        Lx=2.0,
        Ly=1.0,
        Nx=20,
        Ny=12,
        epsilon=1.0,
        f=1.0,
        F=1.0,
        t_end=0.1,
        Nt=Nt,
    )

    D0 = lambda X, Y: (
        1.0
        + 0.1
        * np.cos(2 * np.pi * X / config.Lx)
        * np.cos(2 * np.pi * Y / config.Ly)
    )

    u0 = lambda X, Y: (
        0.5
        * np.sin(np.pi * X / config.Lx)
        * np.sin(2 * np.pi * Y / config.Ly)
    )

    v0 = lambda X, Y: (
        0.5
        * np.sin(2 * np.pi * X / config.Lx)
        * np.sin(np.pi * Y / config.Ly)
    )

    theta0 = lambda X, Y: (
        1.0
        + 0.2
        * np.sin(np.pi * X / config.Lx)
        * np.sin(np.pi * Y / config.Ly)
    )

    result = run_simulation(
        config,
        D0=D0,
        u0=u0,
        v0=v0,
        theta0=theta0,
    )

    D, u, v, theta = result["final_state"]

    for name, field in (
        ("D", D),
        ("u", u),
        ("v", v),
        ("theta", theta),
    ):
        assert np.all(np.isfinite(field)), (
            f"{name} became non-finite for Nt={Nt}"
        )

    assert np.min(D) > 0.0, f"Non-positive depth for Nt={Nt}"
    assert np.min(theta) > 0.0, f"Non-positive buoyancy for Nt={Nt}"

@pytest.mark.parametrize("Nt", [10, 5, 2, 1])
def test_large_timestep_diagnostic(Nt):
    """Explore larger time steps without failing the test suite."""

    config = ModelConfig(
        Lx=2.0,
        Ly=1.0,
        Nx=20,
        Ny=12,
        epsilon=1.0,
        f=1.0,
        F=1.0,
        t_end=0.1,
        Nt=Nt,
    )

    D0 = lambda X, Y: (
        1.0
        + 0.1
        * np.cos(2 * np.pi * X / config.Lx)
        * np.cos(2 * np.pi * Y / config.Ly)
    )

    u0 = lambda X, Y: (
        0.5
        * np.sin(np.pi * X / config.Lx)
        * np.sin(2 * np.pi * Y / config.Ly)
    )

    v0 = lambda X, Y: (
        0.5
        * np.sin(2 * np.pi * X / config.Lx)
        * np.sin(np.pi * Y / config.Ly)
    )

    theta0 = lambda X, Y: (
        1.0
        + 0.2
        * np.sin(np.pi * X / config.Lx)
        * np.sin(np.pi * Y / config.Ly)
    )

    try:
        result = run_simulation(
            config,
            D0=D0,
            u0=u0,
            v0=v0,
            theta0=theta0,
        )

        D, u, v, theta = result["final_state"]

        finite = all(
            np.all(np.isfinite(field))
            for field in (D, u, v, theta)
        )

        print(f"\nNt={Nt}, dt={result['dt']:.6e}")
        print(f"Finite: {finite}")

        if finite:
            print(f"Minimum depth: {np.min(D):.6e}")
            print(f"Minimum buoyancy: {np.min(theta):.6e}")
            print(f"Maximum |u|: {np.max(np.abs(u)):.6e}")
            print(f"Maximum |v|: {np.max(np.abs(v)):.6e}")

    except Exception as exc:
        print(f"\nNt={Nt}: simulation failed: {exc}")

# ---------------------------------------------------------------------------
# Additional coupled-solver validation tests
# ---------------------------------------------------------------------------

import numpy as np
import pytest

from config import ModelConfig
from solver import run_simulation


def _validation_config(Nx, Ny, Nt):
    """Create a configuration for additional numerical validation."""
    return ModelConfig(
        Lx=2.0,
        Ly=1.0,
        Nx=Nx,
        Ny=Ny,
        epsilon=1.0,
        f=1.0,
        F=1.0,
        t_end=0.1,
        Nt=Nt,
        bathymetry= lambda x, y: 0.0
    )


def _validation_initial_conditions(Lx=2.0, Ly=1.0):
    """Return smooth, positive, boundary-compatible initial fields."""

    D0 = lambda X, Y: 1.0 + 0.1 * np.cos(
        2.0 * np.pi * X / Lx
    ) * np.cos(2.0 * np.pi * Y / Ly)

    u0 = lambda X, Y: 0.5 * np.sin(
        np.pi * X / Lx
    ) * np.sin(2.0 * np.pi * Y / Ly)

    v0 = lambda X, Y: 0.5 * np.sin(
        2.0 * np.pi * X / Lx
    ) * np.sin(np.pi * Y / Ly)

    theta0 = lambda X, Y: 1.0 + 0.2 * np.sin(
        np.pi * X / Lx
    ) * np.sin(np.pi * Y / Ly)

    return D0, u0, v0, theta0


def _run_validation_simulation(Nx, Ny, Nt):
    """Run the coupled solver using the shared validation initial conditions."""

    config = _validation_config(Nx, Ny, Nt)
    D0, u0, v0, theta0 = _validation_initial_conditions(
        config.Lx, config.Ly
    )

    return run_simulation(
        config,
        D0=D0,
        u0=u0,
        v0=v0,
        theta0=theta0,
    )


def test_timestep_accuracy_against_reference():
    """Compare time-step accuracy against a finer time-step reference."""

    results = {
        Nt: _run_validation_simulation(20, 12, Nt)["final_state"]
        for Nt in [80, 160, 320, 640]
    }

    reference = results[640]

    errors = {}

    for Nt in [80, 160, 320]:
        errors[Nt] = sum(
            np.linalg.norm(field - ref)
            for field, ref in zip(results[Nt], reference)
        )

    print("\nTime-step accuracy errors:")
    for Nt, error in errors.items():
        print(f"Nt={Nt}: {error:.8e}")

    assert errors[320] < errors[160]
    assert errors[160] < errors[80]


@pytest.mark.parametrize("Nx,Ny,Nt", [
    (16, 8, 100),
    (32, 16, 200),
    (64, 32, 400),
])
def test_coupled_solver_depth_positivity(Nx, Ny, Nt):
    """Verify that depth remains positive after a coupled simulation."""

    result = _run_validation_simulation(Nx, Ny, Nt)
    D, u, v, theta = result["final_state"]

    assert np.all(np.isfinite(D))
    assert np.all(D > 0.0)


@pytest.mark.parametrize("Nx,Ny,Nt", [
    (16, 8, 100),
    (32, 16, 200),
    (64, 32, 400),
])
def test_coupled_solver_buoyancy_positivity(Nx, Ny, Nt):
    """Verify that buoyancy remains positive after a coupled simulation."""

    result = _run_validation_simulation(Nx, Ny, Nt)
    D, u, v, theta = result["final_state"]

    assert np.all(np.isfinite(theta))
    assert np.all(theta > 0.0)


@pytest.mark.parametrize("Nx,Ny,Nt", [
    (16, 8, 100),
    (32, 16, 200),
    (64, 32, 400),
])
def test_depth_conservation_under_grid_refinement(Nx, Ny, Nt):
    """Check total depth conservation at multiple grid resolutions."""

    result = _run_validation_simulation(Nx, Ny, Nt)

    D_initial = result["initial_state"][0]
    D_final = result["final_state"][0]

    initial_mass = np.sum(D_initial)
    final_mass = np.sum(D_final)

    relative_error = abs(final_mass - initial_mass) / abs(initial_mass)

    assert relative_error < 1.0e-10


@pytest.mark.parametrize("Nx,Ny,Nt", [
    (16, 8, 100),
    (32, 16, 200),
    (64, 32, 400),
])
def test_stationary_state_preservation_under_refinement(Nx, Ny, Nt):
    """Verify a uniform stationary state across different grid resolutions."""

    config = _validation_config(Nx, Ny, Nt)

    result = run_simulation(
        config,
        D0=1.0,
        u0=0.0,
        v0=0.0,
        theta0=1.0,
    )

    D, u, v, theta = result["final_state"]

    assert np.allclose(D, 1.0, atol=1.0e-12)
    assert np.allclose(u, 0.0, atol=1.0e-12)
    assert np.allclose(v, 0.0, atol=1.0e-12)
    assert np.allclose(theta, 1.0, atol=1.0e-12)

def test_energy_history_shapes_and_times():
    """Verify energy is recorded at every time step."""

    config = ModelConfig(
        Lx=1.0,
        Ly=1.0,
        Nx=6,
        Ny=5,
        epsilon=1.0,
        f=1.0,
        F=1.0,
        t_end=0.1,
        Nt=10,
    )

    result = run_simulation(config)
    energy = result["energy"]

    for key in (
        "time",
        "kinetic_energy",
        "potential_energy",
        "total_energy",
        "relative_error",
    ):
        assert len(energy[key]) == config.Nt + 1

    assert energy["time"][0] == 0.0
    assert np.isclose(energy["time"][-1], config.t_end)


def test_stationary_state_energy_conservation():
    """Verify energy remains constant for a stationary uniform state."""

    config = ModelConfig(
        Lx=1.0,
        Ly=1.0,
        Nx=6,
        Ny=5,
        epsilon=1.0,
        f=1.0,
        F=1.0,
        t_end=0.1,
        Nt=10,
        bathymetry= lambda x, y: 0.0
    )

    result = run_simulation(config)
    energy = result["energy"]

    assert np.allclose(energy["total_energy"], energy["total_energy"][0])
    assert np.allclose(energy["relative_error"], 0.0)