# 01 — Missing-Physics Discovery (UDE + SINDy)

Learn unknown nonlinear friction and aerodynamic drag from noisy pendulum trajectories by embedding a `Lux.jl` neural network inside `DifferentialEquations.jl` (a **Universal Differential Equation**), differentiating through the solver with `SciMLSensitivity.jl`, and distilling the learned neural residual into an exact symbolic equation with **SINDy**.

## The idea

Suppose we know most of a physical system's governing equation, but a piece is missing. For a damped pendulum of state \(u = (\theta, \omega)\):

\[
\dot{\theta} = \omega, \qquad
\dot{\omega} = -\frac{g}{L}\sin(\theta) + \underbrace{D(\theta, \omega)}_{\text{unknown damping}}
\]

In our synthetic benchmark, the hidden damping law combines **linear viscous friction** and **quadratic aerodynamic drag**:

\[
D_{\text{true}}(\theta, \omega) = -0.25\,\omega - 0.40\,\omega|\omega|
\]

We only observe **3 short, noisy trajectories** (\(t \in [0, 5]\text{ s}\), \(\sigma = 0.02\)) and pretend we do not know \(D(\theta, \omega)\). How do we recover it?

1. **Universal Differential Equation (UDE):** Keep the known gravity term \(-\frac{g}{L}\sin(\theta)\) fixed, and replace the missing term with a small neural network \(f_\phi(\theta, \omega)\) built with `Lux.jl`:
   \[
   \dot{\omega} = -\frac{g}{L}\sin(\theta) + f_\phi(\theta, \omega)
   \]
   Integrate this hybrid ODE with `Tsit5()` from `DifferentialEquations.jl`, compare the predicted trajectories to the noisy measurements, and backpropagate through the solver using `SciMLSensitivity.jl` (`InterpolatingAdjoint` + `ReverseDiffVJP`). We optimize with **Adam** warm-up (250 steps) followed by **L-BFGS** refinement (150 steps) via `Optimization.jl`.

2. **Sparse Symbolic Recovery (SINDy):** A trained `tanh` neural network fits the training window accurately, but saturates at velocities outside the training distribution. Instead of estimating noisy derivatives from raw data by finite differences, we evaluate the trained neural residual \(f_{\phi^*}(\theta, \omega)\) along the UDE's **denoised** trajectories and regress it onto a 10-term candidate library:
   \[
   \Theta(\theta, \omega) = \bigl[1,\; \theta,\; \omega,\; \theta^2,\; \theta\omega,\; \omega^2,\; \omega|\omega|,\; \omega^3,\; \sin(\theta),\; \cos(\theta)\bigr]
   \]
   Using **Sequentially Thresholded Least Squares (STLSQ)** with a BIC-style sparsity selection, all 8 spurious terms are pruned to zero and the exact symbolic law emerges.

## Results (CPU end-to-end run)

Running `scripts/run_discovery.jl` on CPU (~46 s training time) recovers:

- **True missing law:** \(D(\theta, \omega) = -0.2500\,\omega - 0.4000\,\omega|\omega|\)
- **Recovered symbolic law:** \(D(\theta, \omega) = -0.2505\,\omega - 0.3996\,\omega|\omega|\)
- **Parameter error:** `0.20%` on \(c_1\) (viscous friction), `0.10%` on \(c_2\) (quadratic drag)
- **Neural residual fit:** \(R^2 = 0.999422\) (selected threshold \(\lambda = 0.04\))

| Model | Train RMSE | Long-Horizon (`t ∈ [0, 12]`) | Unseen High-Energy IC (`u₀ = [2.2, 3.8]`) | Residual RMSE (ID `\|ω\| ≤ 3.5`) | Residual RMSE (OOD `3.5 < \|ω\| ≤ 6.5`) |
| - | -: | -: | -: | -: | -: |
| Incomplete physics (gravity only) | 1.52586 | 2.33839 | 15.53286 | 2.71818 | 12.31030 |
| Trained UDE (`Lux.jl` MLP) | 0.00376 | 0.01186 | 0.16755 | 0.10150 | 5.74089 |
| **SINDy Symbolic ODE** | **0.00013** | **0.00013** | **0.00069** | **0.00122** | **0.00829** |

Notice the key lesson of SciML:
- **UDE vs. Incomplete Physics:** Adding a small neural network inside the ODE reduces trajectory error by more than **100×** even from noisy observations.
- **SINDy vs. UDE on extrapolation:** On the unseen high-energy initial condition (where \(|\omega|\) exceeds the training range), the `tanh` neural network saturates (`OOD residual RMSE = 5.74`), whereas the recovered symbolic equation extrapolates cleanly (`OOD residual RMSE = 0.0083`, nearly **700× lower**).

### 1. Noisy data and two-stage UDE training

![Noisy trajectory fit and UDE optimization curve](outputs/01_noisy_data_and_ude_fit.png)

### 2. Learned neural residual vs. SINDy symbolic recovery

![Missing physics recovery and sparse SINDy support](outputs/02_missing_physics_recovery.png)

### 3. Long-horizon and high-energy extrapolation

![Extrapolation comparison across models](outputs/03_extrapolation_comparison.png)

## Project layout

```text
01-missing-physics/
├── Project.toml                 # Julia environment & dependencies
├── README.md                    # This walkthrough
├── src/
│   └── MissingPhysics.jl        # Data generation, UDE training, STLSQ SINDy, evaluation
├── scripts/
│   └── run_discovery.jl         # End-to-end CPU script (generates metrics & plots)
├── test/
│   └── runtests.jl              # Unit, adjoint-gradient, SINDy, and end-to-end tests
└── outputs/
    ├── results.json             # Saved quantitative metrics and recovered coefficients
    ├── 01_noisy_data_and_ude_fit.png
    ├── 02_missing_physics_recovery.png
    └── 03_extrapolation_comparison.png
```

## Run it yourself

From the repository root:

```sh
# Install dependencies
julia --project=01-missing-physics -e 'using Pkg; Pkg.instantiate()'

# Run the full UDE + SINDy pipeline and regenerate outputs/
julia --project=01-missing-physics 01-missing-physics/scripts/run_discovery.jl

# Run the test suite (physics checks, adjoint gradient check, SINDy, end-to-end)
julia --project=01-missing-physics -e 'using Pkg; Pkg.test()'
```

## Ideas to explore next

1. **Try a different missing law:** Swap `-c2 * ω * |ω|` for Coulomb dry friction (`-c2 * tanh(20 * ω)`) or a state-dependent damping term (`-c2 * cos(θ) * ω`) and expand `CANDIDATE_NAMES`.
2. **Increase measurement noise:** Raise `noise_std` from `0.02` to `0.08` and see how the UDE's implicit ODE smoothing keeps SINDy stable compared to finite-differencing raw data.
3. **Compare sensitivity algorithms:** Swap `InterpolatingAdjoint(autojacvec=ReverseDiffVJP(true))` for `QuadratureAdjoint` or `BacksolveAdjoint` and measure runtime vs. gradient accuracy.
