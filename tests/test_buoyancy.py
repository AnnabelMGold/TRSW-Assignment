import numpy as np
import pytest

from rhs_buoyancy import compute_buoyancy_rhs


@pytest.fixture
def fields():
    Ny, Nx = 5, 6

    theta = np.ones((Ny+1, Nx+1))
    u = np.zeros((Ny, Nx + 1))
    v = np.zeros((Ny + 1, Nx))

    return theta, u, v


def test_rhs_shape(fields):
    theta, u, v = fields

    dthetadt = compute_buoyancy_rhs(
        theta, u, v, dx=0.2, dy=0.25
    )

    assert dthetadt.shape == theta.shape


def test_uniform_buoyancy_and_zero_velocity(fields):
    theta, u, v = fields

    dthetadt = compute_buoyancy_rhs(
        theta, u, v, dx=0.2, dy=0.25
    )

    assert np.allclose(dthetadt, 0.0)


def test_uniform_buoyancy_with_velocity(fields):
    theta, u, v = fields

    u[:, 1:-1] = 1.0
    v[1:-1, :] = -0.5

    dthetadt = compute_buoyancy_rhs(
        theta, u, v, dx=0.2, dy=0.25
    )

    # A uniform buoyancy field has zero gradient.
    assert np.allclose(dthetadt, 0.0)


def test_x_advection():
    Ny, Nx = 5, 6

    dx = 0.5
    dy = 0.5

    x = np.arange(Nx + 1) * dx
    theta = np.tile(2.0 + 3.0 * x, (Ny + 1, 1))

    u = np.full((Ny, Nx + 1), 2.0)
    v = np.zeros((Ny + 1, Nx))

    dthetadt = compute_buoyancy_rhs(
        theta, u, v, dx, dy
    )

    # dtheta/dx = 3 and u = 2 at interior vertices.
    expected = -6.0

    assert np.allclose(dthetadt[1:-1, 1:-1], expected)
    assert np.allclose(dthetadt[[0, -1], :], 0.0)
    assert np.allclose(dthetadt[:, [0, -1]], 0.0)


def test_y_advection():
    Ny, Nx = 5, 6

    dx = 0.5
    dy = 0.5

    y = np.arange(Ny + 1) * dy
    theta = np.tile((2.0 + 4.0 * y)[:, None], (1, Nx + 1))

    u = np.zeros((Ny, Nx + 1))
    v = np.full((Ny + 1, Nx), 1.5)

    dthetadt = compute_buoyancy_rhs(
        theta, u, v, dx, dy
    )

    # dtheta/dy = 4 and v = 1.5 at interior vertices.
    expected = -6.0

    assert np.allclose(dthetadt[1:-1, 1:-1], expected)
    assert np.allclose(dthetadt[[0, -1], :], 0.0)
    assert np.allclose(dthetadt[:, [0, -1]], 0.0)


def test_invalid_velocity_shapes():
    theta = np.ones((5, 6))
    u = np.zeros((4, 5))
    v = np.zeros((5, 5))

    with pytest.raises(ValueError):
        compute_buoyancy_rhs(
            theta, u, v, dx=1.0, dy=1.0
        )


def test_invalid_spacing():
    theta = np.ones((5, 6))
    u = np.zeros((4, 6))
    v = np.zeros((5, 5))

    with pytest.raises(ValueError):
        compute_buoyancy_rhs(
            theta, u, v, dx=0.0, dy=1.0
        )

    with pytest.raises(ValueError):
        compute_buoyancy_rhs(
            theta, u, v, dx=1.0, dy=-1.0
        )


def test_nonfinite_values():
    theta = np.ones((5, 6))
    u = np.zeros((4, 6))
    v = np.zeros((5, 5))

    theta[1, 1] = np.nan

    with pytest.raises(ValueError):
        compute_buoyancy_rhs(
            theta, u, v, dx=1.0, dy=1.0
        )

@pytest.mark.parametrize(
    "Nx, Ny, Nt",
    [
        (16, 8, 100),
        (16, 8, 200),
        (16, 8, 400),
        (32, 16, 200),
        (32, 16, 400),
        (32, 16, 800),
        (64, 32, 400),
        (64, 32, 800),
        (64, 32, 1600),
    ],
)
def test_buoyancy_positivity(Nx, Ny, Nt):
    """Test positivity of buoyancy during SSP-RK3 advection."""

    Lx = 2.0
    Ly = 1.0
    t_end = 0.1
    U = 1.0
    V = 1.0

    dx = Lx / Nx
    dy = Ly / Ny
    dt = t_end / Nt

    # Vertex coordinates and initial buoyancy.
    x_theta = np.linspace(0.0, Lx, Nx + 1)
    y_theta = np.linspace(0.0, Ly, Ny + 1)

    Xtheta, Ytheta = np.meshgrid(x_theta, y_theta)

    theta = (
        1.0
        + 0.5
        * np.sin(np.pi * Xtheta / Lx)
        * np.sin(np.pi * Ytheta / Ly)
    )

    # u on vertical faces.
    x_u = np.linspace(0.0, Lx, Nx + 1)
    y_u = (np.arange(Ny) + 0.5) * dy
    Xu, Yu = np.meshgrid(x_u, y_u)

    u = U * np.sin(np.pi * Xu / Lx)

    # v on horizontal faces.
    x_v = (np.arange(Nx) + 0.5) * dx
    y_v = np.linspace(0.0, Ly, Ny + 1)
    Xv, Yv = np.meshgrid(x_v, y_v)

    v = V * np.sin(np.pi * Yv / Ly)

    def rhs(theta):
        return compute_buoyancy_rhs(theta, u, v, dx, dy)

    min_theta = np.min(theta)

    for _ in range(Nt):

        # SSP-RK3 stage 1.
        k1 = rhs(theta)
        theta1 = theta + dt * k1
        min_theta = min(min_theta, np.min(theta1))

        # SSP-RK3 stage 2.
        k2 = rhs(theta1)
        theta2 = 0.75 * theta + 0.25 * (theta1 + dt * k2)
        min_theta = min(min_theta, np.min(theta2))

        # SSP-RK3 stage 3.
        k3 = rhs(theta2)
        theta3 = (1.0 / 3.0) * theta + (2.0 / 3.0) * (
            theta2 + dt * k3
        )
        min_theta = min(min_theta, np.min(theta3))

        theta = theta3

    assert min_theta > 0.0, (
        f"Buoyancy became non-positive: minimum = {min_theta:.6e}, "
        f"grid = {Nx}x{Ny}, Nt = {Nt}"
    )