# 03 — Energy-Conserving Robot Control

Learn an undamped pendulum's energy with a **Hamiltonian neural network** in Lux, roll it out with a **symplectic integrator**, then differentiate through a SciML ODE solve to plan a swing-up.

## The idea

A pendulum without friction doesn't lose energy. It trades height for speed and back again. A plain Neural ODE can learn to predict the next few swings, but even a small error in its vector field can act like a tiny motor or brake. After enough swings, that error adds up.

We use the angle $q$ (zero at the bottom) and angular momentum $p$. With mass and length both set to one, the pendulum's true energy is

$$
H(q,p) = \tfrac12 p^2 + 9.81(1-\cos q).
$$

1. **Learn the motion two ways.** From six clean 4 s trajectories, estimate state derivatives by centered differences. The plain Neural ODE uses a Lux MLP that predicts both rates directly. Warm-start it on those rate targets, then refine it against the observed trajectories with Tsit5 and a SciMLSensitivity adjoint. The Hamiltonian neural network (HNN) instead learns two scalar functions, kinetic energy $T_\theta(p)$ and potential energy $V_\theta(q)$. Each is a small Lux MLP with a linear skip path and a regularized nonlinear correction. We feed them $p^2/20$ and $(1-\cos q)/2$ so the energy is even in momentum and periodic and even in angle. These features give the HNN a pendulum-specific prior, but the energy weights are learned from the rate targets, not the true energy values.

   The learned dynamics come from the slopes of those two functions, computed with ForwardDiff:

   $$
   \dot q = \partial_p T_\theta(p), \qquad \dot p = -\partial_q V_\theta(q).
   $$

2. **Roll out for 60 s from a held-out state.** The HNN and KahanLi6, a fixed-step symplectic solver, preserve Hamiltonian structure together. The solver does not make energy exactly constant, and a learned energy isn't necessarily the true one. We report *true* energy drift for all models and separately measure *learned* energy drift for the same HNN with KahanLi6 and Tsit5. That second comparison isolates the solver from the model.
3. **Plan the swing-up.** Add torque to $\dot p$ and start at $(0,0)$. The plan is a smooth blend of 15 time-centered Gaussian weights; their coefficients are the optimization variables. Start from a torque guess built from a smooth path to $(\pi,0)$, then improve it with Adam and L-BFGS. The loss rewards arriving upright and nearly still, staying there near the end of the 4 s window, and spending less squared torque. SciMLSensitivity's discrete forward sensitivity differentiates the fixed-step Tsit5 trajectory with respect to the torque coefficients. Finally, replay the same torque on the true pendulum without refitting.

## Results (CPU end-to-end run)

Starting from an unseen state $(q,p)=(2.05,-0.35)$, we roll out for 60 s, 15× the length of a training trajectory. The symplectic solver takes 0.025 s steps; both learned Tsit5 rollouts use a tolerance of $10^{-7}$.

| Model | 60 s trajectory RMSE | Max true-energy drift (J) | Mean true-energy drift (J) |
| - | -: | -: | -: |
| True pendulum (reference) | — | 3.09e-11 | 1.21e-11 |
| **HNN + KahanLi6** | **0.000407** | **3.48e-5** | **1.45e-5** |
| Same HNN + Tsit5 | 0.000390 | 3.91e-5 | 1.68e-5 |
| Plain Neural ODE + Tsit5 | 3.378 | 4.168 | 2.603 |

The HNN + KahanLi6 has about **120,000× less peak true-energy drift** than the plain Neural ODE in this benchmark. The same HNN with Tsit5 also beats the baseline, so most of the improvement comes from learning an energy function with the pendulum prior. On the *learned* Hamiltonian, KahanLi6 reduces max drift from **5.96e-6 J** to **1.15e-9 J** relative to Tsit5 at the settings above.

The optimized torque lowers the planning loss from **32.70** to **1.95** and uses **82.31 (N·m)²·s** of integrated squared torque. Replaying it on the true pendulum finishes within **0.00776 rad** (about **0.44°**) of upright.

| Swing-up replay | Final angle error (rad) | Final \|p\| | Max angle error over the last 0.5 s (rad) |
| - | -: | -: | -: |
| Learned pendulum | 0.00140 | 0.00187 | 0.00355 |
| True pendulum | 0.00776 | 0.01807 | 0.00776 |

![Angle and momentum over a 60-second rollout](outputs/01_hnn_vs_neural_ode_rollout.png)

![Phase-space orbits and true-energy drift](outputs/02_energy_conservation_and_phase_space.png)

![Learned and true swing-up, planned torque, and optimization loss](outputs/03_differentiable_control_swingup.png)

The unforced experiment is about conserving energy. The swing-up is different: torque adds energy to get the pendulum to the top. This is **open-loop** planning on a finite window, not a feedback controller that can balance indefinitely or reject disturbances.

## Run locally

From the repository root:

```sh
julia --project=03-energy-conserving-control -e 'using Pkg; Pkg.instantiate()'
julia --project=03-energy-conserving-control 03-energy-conserving-control/scripts/run_control.jl
julia --project=03-energy-conserving-control -e 'using Pkg; Pkg.test()'
```

The script generates its own data and writes the figures and [metrics](outputs/results.json) under `outputs/`. Tests verify the physical equations, the learned Hamiltonian's gradients and energy drift, the control gradient against finite differences, and the swing-up on the true pendulum.
