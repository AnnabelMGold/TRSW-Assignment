# Thermal Rotating Shallow Water (TRSW) Model

A Python implementation of the Thermal Rotating Shallow Water (TRSW) model using a staggered spatial grid and SSP-RK3 time integration.

This repository contains two versions of the model, maintained on separate Git branches.

## Model Versions

| Branch | Model | Description |
|---|---|---|
| `main` | Original TRSW model | Solves the TRSW equations without bathymetry, corresponding to a flat bottom. |
| `most_recent` | TRSW model with bathymetry | Extends the original model to include spatially varying bathymetry, allowing simulations with features such as Gaussian seamounts. |

Both branches share the same underlying numerical approach, including the staggered grid and SSP-RK3 time integration. The main difference is the inclusion of bathymetry in the extended model.

### Choosing a version

**Original model – `main`**

Use this branch to investigate the TRSW model without bathymetry.

```bash
git switch main
```

**Extended model – `most_recent`**

Use this branch to investigate the effect of bathymetry on the TRSW model.

```bash
git switch most_recent
```

To obtain the latest remote branches when cloning or updating the repository:

```bash
git fetch origin
```

## Governing Equations

### Original model (`main`)

The original model solves:

\[
\epsilon\frac{D\mathbf{u}}{Dt}
+f\mathbf{z}\times\mathbf{u}
+\gamma\nabla(D\gamma)=0
\]

\[
D_t+\nabla\cdot(D\mathbf{u})=0
\]

\[
\frac{D\gamma}{Dt}=0
\]

### Extended model (`most_recent`)

The extended model includes bathymetry \(b(x,y)\) in the momentum equation:

\[
\epsilon\frac{D\mathbf{u}}{Dt}
+f\mathbf{z}\times\mathbf{u}
+\nabla[(D-b)\gamma^2]
-\frac{(D-b)^2}{2D}\nabla\gamma^2=0
\]

The depth and buoyancy equations remain unchanged.

For both models, the boundary conditions are:

\[
\mathbf{n}\cdot\mathbf{u}=0,
\qquad
\mathbf{n}\times\nabla\theta=0
\]

where

\[
\gamma=\frac{\sqrt{\theta}}{F}.
\]

Here, \(D\) is fluid depth, \(\mathbf{u}\) is horizontal velocity, \(\theta\) is buoyancy, \(b\) is bathymetry, \(\epsilon\) is the Rossby number, \(f\) is the Coriolis parameter and \(F\) is the Froude number.

## Numerical Method

Both versions use a staggered spatial grid:

| Variable | Grid location |
|---|---|
| \(D\) | Cell centres |
| \(u\) | Vertical faces |
| \(v\) | Horizontal faces |
| \(\theta\) | Vertices |

Time integration uses the third-order Strong Stability Preserving Runge–Kutta method (SSP-RK3).

## Project Structure

The project is organised into separate modules for grid construction, initial conditions, equation tendencies, time integration, simulation, energy calculation, validation and visualisation.

The `most_recent` branch additionally includes bathymetry in the model configuration and momentum calculation.

## Running Simulations

Both branches use `run_visualisation.py` as the main script for configuring and running simulations.

### 1. Set model parameters

Edit the `ModelConfig` object to specify the domain, resolution and simulation parameters.

For example:

```python
config = ModelConfig(
    Lx=1.0,
    Ly=1.0,
    Nx=100,
    Ny=100,
    epsilon=0.05,
    f=1.0,
    F=1.0,
    t_end=1.0,
    Nt=10000,
)
```

### 2. Define initial conditions

Initial conditions are specified using `D0`, `u0`, `v0` and `theta0`. Each can be a constant or a function of the grid coordinates `X` and `Y`.

### 3. Configure bathymetry (`most_recent` only)

The extended model accepts a bathymetry function through `ModelConfig`.

For example, a Gaussian seamount:

```python
bathymetry = lambda X, Y: (
    b_scale
    * np.exp(-((X - 0.5)**2 + (Y - 0.5)**2) / 0.02)
)
```

Setting `b_scale = 0` gives a flat bottom, while increasing it increases the seamount amplitude.

The original `main` branch does not include bathymetry.

### 4. Run the simulation

Simulations are run using `run_simulation()`:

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

### 5. Visualisation and validation

The project includes tools for:

- Checking mass and energy conservation.
- Checking positivity and finite values.
- Plotting initial and final states.
- Plotting depth and energy diagnostics.
- Visualising states at selected times.
- Animating simulation snapshots.

Figures are saved in the `visualisations/` directory.

### 6. Run the script

With the virtual environment activated:

```powershell
python run_visualisation.py
```

## Running Tests

Run the test suite from the project directory:

```powershell
python -m pytest
```

Each branch has its own implementation and corresponding tests.