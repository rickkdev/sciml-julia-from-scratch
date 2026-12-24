# sciml-julia-from-scratch

Build three hands-on **Scientific Machine Learning (SciML)** projects from scratch in Julia, all runnable on CPU with reproducible outputs and tests.

**Series complete:** all three projects are available.

This series complements [`rickkdev/neural-odes-from-scratch`](https://github.com/rickkdev/neural-odes-from-scratch): where that repository builds solvers and adjoints by hand in PyTorch, this repository uses [Julia's SciML ecosystem](https://sciml.ai/) to combine known physical equations with neural networks, symbolic discovery, surrogates, and structure-preserving control.

## Why Julia SciML?

A pure black-box neural network ignores physics we already know and often fails when extrapolating beyond the training window. A pure mechanistic model requires writing down every term by hand, including effects like nonlinear friction, turbulence, or unmodeled contact forces.

**Scientific Machine Learning** bridges both worlds by keeping the known equations and letting machine learning fill in only what is missing or too slow to compute:

- **`DifferentialEquations.jl`** integrates the known and hybrid dynamics with adaptive, high-order solvers.
- **`Lux.jl`** defines explicit, stateless neural networks whose parameters live in plain arrays (`ComponentArrays.jl`) — ideal for passing directly into differential equation solvers.
- **`SciMLSensitivity.jl`** differentiates through the ODE solver (via adjoint sensitivity methods) so gradients flow from trajectory losses back to neural network weights.
- **`Optimization.jl`** pairs first-order optimizers (`Adam`) with quasi-Newton refinement (`L-BFGS`) under one interface.
- **`ModelingToolkit.jl` & `NeuralPDE.jl`** turn symbolic PDEs, initial conditions, and boundary conditions into physics-informed neural network (PINN) losses trained without simulation data.
- **Sparse Identification of Nonlinear Dynamics (SINDy)** distills a trained neural residual back into a compact, human-readable symbolic equation that extrapolates cleanly.
- **Hamiltonian neural networks** learn an energy function rather than an arbitrary vector field. A symplectic solver preserves Hamiltonian structure on unforced rollouts, and differentiating through the forced ODE helps plan control.

## The projects

| # | Project | What you build | Status |
| - | - | - | - |
| 01 | [Missing-physics discovery](01-missing-physics/) | Embed a `Lux.jl` network inside a damped pendulum ODE (`DifferentialEquations.jl` + `SciMLSensitivity.jl`) to learn unknown nonlinear friction and aerodynamic drag from noisy trajectories, then recover the exact symbolic law with SINDy. | Available |
| 02 | [Fast PDE surrogate](02-fast-pde-surrogate/) | Train a parametric `NeuralPDE.jl` physics-informed neural network for the 1D viscous Burgers' equation with zero simulation data, compare PDE compliance against a data-only MLP, and benchmark millisecond CPU inference against a Method-of-Lines solver. | Available |
| 03 | [Energy-conserving robot control](03-energy-conserving-control/) | Learn a pendulum's Hamiltonian, compare long symplectic rollouts with a plain Neural ODE, and differentiate through a solver to plan a swing-up. | Available |

## Run locally

Install [Julia](https://julialang.org/downloads/) (1.10+ recommended, tested on Julia 1.13). Each project has its own `Project.toml` environment and generates its own synthetic data locally — no GPU or external downloads required.

### Project 1 — Missing-physics discovery

```sh
julia --project=01-missing-physics -e 'using Pkg; Pkg.instantiate()'
julia --project=01-missing-physics 01-missing-physics/scripts/run_discovery.jl
julia --project=01-missing-physics -e 'using Pkg; Pkg.test()'
```

### Project 2 — Fast PDE surrogate

```sh
julia --project=02-fast-pde-surrogate -e 'using Pkg; Pkg.instantiate()'
julia --project=02-fast-pde-surrogate 02-fast-pde-surrogate/scripts/run_surrogate.jl
julia --project=02-fast-pde-surrogate -e 'using Pkg; Pkg.test()'
```

### Project 3 — Energy-conserving robot control

```sh
julia --project=03-energy-conserving-control -e 'using Pkg; Pkg.instantiate()'
julia --project=03-energy-conserving-control 03-energy-conserving-control/scripts/run_control.jl
julia --project=03-energy-conserving-control -e 'using Pkg; Pkg.test()'
```

## Further reading

- [Universal Differential Equations for Scientific Machine Learning](https://arxiv.org/abs/2001.04385) (Rackauckas et al., 2020)
- [Physics-Informed Neural Networks: A Deep Learning Framework for Solving Forward and Inverse Problems Involving Nonlinear Partial Differential Equations](https://www.sciencedirect.com/science/article/pii/S0021999118307125) (Raissi, Perdikaris & Karniadakis, 2019)
- [Discovering governing equations from data by sparse identification of nonlinear dynamical systems (SINDy)](https://www.pnas.org/doi/10.1073/pnas.1517384113) (Brunton et al., 2016)
- [Hamiltonian Neural Networks](https://arxiv.org/abs/1906.01563) (Greydanus, Dzamba & Yosinski, 2019)
- [SciML Documentation](https://docs.sciml.ai/)
