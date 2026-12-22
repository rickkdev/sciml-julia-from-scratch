# 02 — Fast PDE Surrogate (`NeuralPDE.jl`)

Replace a slow numerical solver for the **parametric 1D viscous Burgers' equation** with a **Physics-Informed Neural Network (PINN)** built in Julia's SciML stack (`ModelingToolkit.jl` + `NeuralPDE.jl` + `Lux.jl`), achieving **millisecond CPU predictions** across unseen viscosities while obeying the governing PDE — trained with **zero simulation data**.

## The physical problem

Every time an engineer wants to test a new fluid viscosity, material parameter, or operating condition, a classical PDE simulator has to discretize space into a fine grid and march forward in time with an implicit ODE solver. When you need to sweep 50 parameters or query a single slice inside a real-time loop, that time-marching becomes a bottleneck.

Here we study the **1D viscous Burgers' equation** on $x \in [-1, 1],\; t \in [0, 1]$ with variable kinematic viscosity $\nu \in [0.03, 0.15]$:

$$\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} = \nu \frac{\partial^2 u}{\partial x^2}$$

with initial condition $u(0, x) = -\sin(\pi x)$ and Dirichlet boundary conditions $u(t, -1) = u(t, 1) = 0$.

- The **nonlinear advection** term $u\,\partial_x u$ pushes faster fluid into slower fluid, steepening the sine wave into a sharp shock-like front at $x = 0$.
- The **viscous diffusion** term $\nu\,\partial_{xx} u$ smooths that front. Low viscosity ($\nu = 0.03$) produces a steep shock; high viscosity ($\nu = 0.15$) damps it quickly.
- Because the viscous Burgers' equation has an exact analytical solution via the **Cole–Hopf transformation**, we can validate our reference Method-of-Lines (`DifferentialEquations.jl` `Rodas5P()`) simulator against exact math before benchmarking any neural surrogate.

## How the SciML PINN works

Instead of training on precomputed simulations, we treat viscosity $\nu$ as an **extra input coordinate** alongside $(t, x)$ and train a single `Lux.jl` network $\hat{u}_\theta(t, x, \nu)$ to satisfy the PDE directly:

1. **Symbolic PDE definition (`ModelingToolkit.jl`)**: Write $\partial_t u + u\,\partial_x u - \nu\,\partial_{xx} u = 0$, the initial condition, and both boundary conditions symbolically over $(t, x, \nu) \in [0, 1] \times [-1, 1] \times [0.03, 0.15]$.
2. **Physics-informed discretization (`NeuralPDE.jl`)**: `PhysicsInformedNN` + `GridTraining` converts the symbolic PDE into a differentiable loss over collocation points. Every derivative ($\partial_t \hat{u}$, $\partial_x \hat{u}$, $\partial_{xx} \hat{u}$) is computed automatically from the neural network.
3. **Two-stage optimization (`Optimization.jl`)**: 400 steps of `Adam(0.01)` find the basin of attraction, then 1,000 steps of `L-BFGS` polish the PDE residual down by more than three orders of magnitude (`2.31 → 3.56e-4`).
4. **Fast CPU inference (`Lux.jl` Float32)**: After training, the learned weights are unpacked into a Float32 `ComponentArray` so the surrogate evaluates arbitrary $(t, x, \nu)$ queries or entire batched parameter sweeps directly through `Lux.jl` in milliseconds — no time-marching required.

To see what the physics loss actually buys us, we also train a **data-only baseline** with the exact same `Lux.jl` architecture on 315 sparse reference snapshots ($\nu \in \{0.03, 0.09, 0.15\}$, 5 time steps, 21 spatial points) and evaluate both models on **6 unseen viscosities** ($\nu \in \{0.04, 0.05, 0.06, 0.08, 0.11, 0.13\}$).

## Results (reproduced on CPU)

### Reference solver validation (Method of Lines vs. exact Cole–Hopf)

| Viscosity $\nu$ | MOL vs. Cole–Hopf relative $L_2$ error |
| --- | --- |
| `0.03` | `3.62e-4` (0.036%) |
| `0.06` | `1.73e-4` (0.017%) |
| `0.15` | `8.61e-5` (0.009%) |

### Accuracy and PDE compliance on unseen viscosities

| Metric | PINN (`NeuralPDE.jl`, 0 sim data) | Data-only MLP (315 snapshots) |
| --- | --- | --- |
| Mean relative $L_2$ error (6 unseen $\nu$) | **0.57%** | 2.32% |
| Mean relative $L_2$ error (all 9 $\nu$) | **0.71%** | 2.17% |
| Mean PDE residual RMS $\|u_t + u u_x - \nu u_{xx}\|$ | **0.0223** | 0.2390 (**10.7× higher**) |
| Training wall time (CPU) | 196.3 s (1,402 steps) | 15.7 s (802 steps) |

Even without seeing a single simulation trajectory, the PINN achieves **4× lower error** on unseen viscosities and obeys the governing Burgers' PDE **10.7× more closely** than the data-only network.

### CPU inference speed

| Query | Reference MOL (`Rodas5P`, $N_x = 201$) | PINN (`Lux.jl` Float32) | Speedup |
| --- | --- | --- | --- |
| Single time slice ($t = 0.6$, 101 points; MOL integrates $0 \to 0.6$) | 17.07 ms | **0.024 ms** | **717×** |
| Full space-time field ($101 \times 51 = 5{,}151$ points; MOL integrates $0 \to 1.0$) | 22.36 ms | **0.994 ms** | **22.5×** |
| Batched 50-viscosity sweep ($257{,}550$ points) | 1,222.8 ms | **67.25 ms** | **18.2×** |

### Figures

![PINN training loss and unseen-viscosity solution](outputs/01_pinn_training_and_solution.png)

*Left: Two-stage `Adam` → `L-BFGS` physics loss convergence. Middle & right: Reference MOL solution vs. PINN prediction and pointwise error at unseen viscosity $\nu = 0.04$ (0.93% relative $L_2$ error).*

![PINN vs data-only accuracy and PDE residual](outputs/02_pinn_vs_data_only_physics.png)

*Across the full viscosity range (including unseen values between the dashed training lines), the PINN maintains sub-1% relative $L_2$ error and an order-of-magnitude lower PDE residual than the sparse data-only MLP.*

![CPU runtime speedup and shock profiles](outputs/03_speedup_and_shock_profiles.png)

*Left: Accurate shock-front profiles at $t = 0.6$ across low, medium, and high viscosities. Right: Sub-millisecond single-slice (0.024 ms) and full-field (0.994 ms) queries plus 18.2× faster 50-viscosity sweeps on CPU.*

## Project layout

```text
02-fast-pde-surrogate/
├── Project.toml                     # Julia SciML environment (NeuralPDE, ModelingToolkit, Lux, DifferentialEquations, ...)
├── src/
│   └── FastPDESurrogate.jl          # Exact Cole-Hopf solver, MOL solver, NeuralPDE PINN, data-only baseline, residual & timing benchmarks
├── scripts/
│   └── run_surrogate.jl             # End-to-end CPU pipeline: validate, train, evaluate, benchmark, save JSON & figures
├── test/
│   └── runtests.jl                  # Unit and end-to-end verification tests (29 checks)
└── outputs/
    ├── results.json                 # Saved metrics for every viscosity, training run, and CPU benchmark
    ├── 01_pinn_training_and_solution.png
    ├── 02_pinn_vs_data_only_physics.png
    └── 03_speedup_and_shock_profiles.png
```

## Run it yourself

Instantiate the environment and run the full CPU pipeline (regenerates `outputs/results.json` and all three PNGs):

```sh
julia --project=02-fast-pde-surrogate -e 'using Pkg; Pkg.instantiate()'
julia --project=02-fast-pde-surrogate 02-fast-pde-surrogate/scripts/run_surrogate.jl
```

Run the test suite:

```sh
julia --project=02-fast-pde-surrogate -e 'using Pkg; Pkg.test()'
```
