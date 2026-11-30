import numpy as np
import pytest

from rhs_depth import compute_depth_rhs


@pytest.fixture
def fields():
    Ny, Nx = 4, 6

    D = np.full((Ny, Nx), 2.0)
    u = np.zeros((Ny, Nx + 1))
    v = np.zeros((Ny + 1, Nx))

    return D, u, v


def test_rhs_shape(fields):
    D, u, v = fields

    dDdt = compute_depth_rhs(D, u, v, dx=0.2, dy=0.25)

    assert dDdt.shape == D.shape


def test_zero_velocity(fields):
    D, u, v = fields

    dDdt = compute_depth_rhs(D, u, v, dx=0.2, dy=0.25)

    assert np.allclose(dDdt, 0.0)


def test_uniform_depth_and_velocity():
    Ny, Nx = 4, 6

    D = np.full((Ny, Nx), 3.0)

    u = np.full((Ny, Nx + 1), 2.0)
    v = np.full((Ny + 1, Nx), -1.0)

    # Impermeable walls.
    u[:, 0] = 0.0
    u[:, -1] = 0.0

    v[0, :] = 0.0
    v[-1, :] = 0.0

    dDdt = compute_depth_rhs(D, u, v, dx=1.0, dy=1.0)

    # Expected divergence contributions from the x-direction.
    expected_x = np.zeros((Ny, Nx))
    expected_x[:, 0] = -6.0
    expected_x[:, -1] = 6.0

    # Expected divergence contributions from the y-direction.
    expected_y = np.zeros((Ny, Nx))
    expected_y[0, :] = 3.0
    expected_y[-1, :] = -3.0

    expected = expected_x + expected_y

    assert np.allclose(dDdt, expected)
    


def test_mass_conservation():
    Ny, Nx = 5, 8

    D = np.ones((Ny, Nx))

    rng = np.random.default_rng(42)

    u = rng.normal(size=(Ny, Nx + 1))
    v = rng.normal(size=(Ny + 1, Nx))

    # Enforce impermeable boundaries.
    u[:, 0] = 0.0
    u[:, -1] = 0.0

    v[0, :] = 0.0
    v[-1, :] = 0.0

    dx = 0.3
    dy = 0.2

    dDdt = compute_depth_rhs(D, u, v, dx, dy)

    # Integral of the depth tendency over the domain.
    total_change = np.sum(dDdt) * dx * dy

    # Internal fluxes cancel and wall fluxes are zero.
    assert np.isclose(total_change, 0.0, atol=1e-12)


def test_invalid_spacing():
    D = np.ones((3, 4))
    u = np.zeros((3, 5))
    v = np.zeros((4, 4))

    with pytest.raises(ValueError):
        compute_depth_rhs(D, u, v, dx=0.0, dy=1.0)

    with pytest.raises(ValueError):
        compute_depth_rhs(D, u, v, dx=1.0, dy=-1.0)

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
def test_depth_positivity(Nx, Ny, Nt):
    """Test depth positivity during SSP-RK3 evolution."""

    Lx = 2.0
    Ly = 1.0
    t_end = 0.1
    U = 1.0
    V = 1.0

    dx = Lx / Nx
    dy = Ly / Ny
    dt = t_end / Nt

    # Cell-centred coordinates and initial depth.
    xc = (np.arange(Nx) + 0.5) * dx
    yc = (np.arange(Ny) + 0.5) * dy
    Xc, Yc = np.meshgrid(xc, yc)

    D = (
        1.0
        + 0.5
        * np.sin(np.pi * Xc / Lx)
        * np.sin(np.pi * Yc / Ly)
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

    def rhs(D):
        return compute_depth_rhs(D, u, v, dx, dy)

    min_depth = np.min(D)

    for _ in range(Nt):

        # SSP-RK3 stage 1.
        k1 = rhs(D)
        D1 = D + dt * k1
        min_depth = min(min_depth, np.min(D1))

        # SSP-RK3 stage 2.
        k2 = rhs(D1)
        D2 = 0.75 * D + 0.25 * (D1 + dt * k2)
        min_depth = min(min_depth, np.min(D2))

        # SSP-RK3 stage 3.
        k3 = rhs(D2)
        D3 = (1.0 / 3.0) * D + (2.0 / 3.0) * (
            D2 + dt * k3
        )
        min_depth = min(min_depth, np.min(D3))

        D = D3

    assert min_depth > 0.0, (
        f"Depth became non-positive: minimum = {min_depth:.6e}, "
        f"grid = {Nx}x{Ny}, Nt = {Nt}"
    )