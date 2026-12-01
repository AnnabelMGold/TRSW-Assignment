# Thermal Rotating Shallow Water (TRSW) Model

A Python implementation of the Thermal Rotating Shallow Water model using a staggered grid and SSP-RK3 time integration.

## Governing equations

The model solves:

**Momentum equation**

\[
\epsilon \frac{D\mathbf{u}}{Dt}
+f\mathbf{n}\times\mathbf{u}
+\gamma\nabla(D\gamma)=0
\]

**Depth equation**

\[
D_t+\nabla\cdot(D\mathbf{u})=0
\]

**Buoyancy equation**

\[
\frac{D\gamma}{Dt}=0
\]

Subject to:

\[
\mathbf{n}\cdot\mathbf{u}=0,
\qquad
\mathbf{n}\times\nabla\theta=0
\]

where \(\gamma=\sqrt{\theta}/F\).

## Project structure

| File | Description |
|---|---|
| `config.py` | Model parameters and timestep calculation |
| `grid.py` | Staggered grid construction |
| `initial_conditions.py` | Initial condition generation |
| `boundary_conditions.py` | Boundary condition implementation |
| `rhs_depth.py` | Depth equation |
| `rhs_momentum.py` | Momentum equation |
| `rhs_buoyancy.py` | Buoyancy equation |
| `rhs_trsw.py` | Combined TRSW RHS |
| `time_integrator.py` | SSP-RK3 time integration |
| `solver.py` | Main simulation solver |
| `energy.py` | Energy calculation |
| `validation.py` | Numerical validation |
| `visualisation.py` | Plotting and animation tools |
| `run_visualisation.py` | Main script for running and visualising simulations |
| `tests/` | Automated test suite |

## Running simulations

Simulations are configured and run through `run_visualisation.py`. This is the main file to edit when setting up a new simulation.

### 1. Set the parameters

Edit the `ModelConfig` section to specify the domain, resolution and simulation parameters:

```python
config = ModelConfig(
    Lx=2.0,
    Ly=1.0,
    Nx=64,
    Ny=32,
    epsilon=1.0,
    f=1.0,
    F=1.0,
    t_end=0.5,
    Nt=400,
)
```

- `Lx`, `Ly`: Domain dimensions.
- `Nx`, `Ny`: Number of grid cells in each direction.
- `epsilon`, `f`, `F`: Model parameters.
- `t_end`: Final simulation time.
- `Nt`: Number of timesteps.

### 2. Define initial conditions

The initial conditions for depth, horizontal velocity, vertical velocity and buoyancy are defined using `D0`, `u0`, `v0` and `theta0`.

Each can be defined as a function of the grid coordinates `X` and `Y`, or as a constant.

For example:

```python
D0 = lambda X, Y: (
    1.0
    + 0.1 * np.cos(2.0 * np.pi * X / config.Lx)
    * np.cos(2.0 * np.pi * Y / config.Ly)
)
```

Modify these definitions to investigate different initial states.

### 3. Run the simulation

The simulation is run using:

```python
results = run_simulation(
    config,
    D0=D0,
    u0=u0,
    v0=v0,
    theta0=theta0,
    save_snapshots=True,
    snapshot_interval=10,
)
```

Snapshots are saved every `snapshot_interval` timesteps and are used for diagnostics and animation.

### 4. Validation and visualisation

The script automatically:

- Validates the simulation, checking mass and energy conservation, positivity and finite values.
- Plots the initial and final states.
- Reports maximum changes in the model variables.
- Plots minimum and maximum depth.
- Plots total energy and relative energy error.

Figures are saved in the `visualisations/` directory.

### 5. Animation

To generate an animation, uncomment the `animate_simulation()` call at the bottom of the script.

The `interval` parameter controls the delay between animation frames, and `save_path` specifies where the animation is saved.

### 6. Run the script

From the project directory, with the virtual environment activated:

```powershell
python run_visualisation.py
```

## Running tests

Run the full test suite from the project directory:

```powershell
python -m pytest
```
