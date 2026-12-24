#!/usr/bin/env julia

ENV["GKSwstype"] = "100"

using EnergyConservingControl
using JSON
using Plots
using Printf
using Statistics

const OUTPUT_DIR = joinpath(@__DIR__, "..", "outputs")
const ROLLOUT_LABELS = (
    reference="True pendulum",
    hnn_symplectic="HNN + KahanLi6",
    hnn_tsit5="HNN + Tsit5",
    neural_ode="Plain Neural ODE",
)

function save_rollout_figures(rollouts)
    p1 = plot(; ylabel="Angle q (rad)", title="60-second rollout from an unseen initial state")
    p2 = plot(; xlabel="Time (s)", ylabel="Momentum p")
    phase = plot(; xlabel="Angle q (rad)", ylabel="Momentum p", title="Phase space")
    energy = plot(; xlabel="Time (s)", ylabel="Absolute true-energy drift (J)",
                  title="True-energy drift", yscale=:log10)
    for (key, color, style) in (
        (:reference, :black, :solid),
        (:hnn_tsit5, :green, :dot),
        (:hnn_symplectic, :blue, :dash),
        (:neural_ode, :red, :solid),
    )
        u = rollouts.states[key]
        label = ROLLOUT_LABELS[key]
        plot!(p1, rollouts.t, u[1, :]; label, color, linestyle=style)
        plot!(p2, rollouts.t, u[2, :]; label=false, color, linestyle=style)
        plot!(phase, u[1, :], u[2, :]; label, color, linestyle=style)
        plot!(energy, rollouts.t, max.(rollouts.drift[key], 1e-12); label, color, linestyle=style)
    end
    savefig(plot(p1, p2; layout=(2, 1), size=(1000, 620)),
            joinpath(OUTPUT_DIR, "01_hnn_vs_neural_ode_rollout.png"))
    savefig(plot(phase, energy; layout=(1, 2), size=(1080, 420)),
            joinpath(OUTPUT_DIR, "02_energy_conservation_and_phase_space.png"))
end

function save_control_figure(plan)
    angle = plot(; title="Swing-up", xlabel="Time (s)", ylabel="Angle q (rad)")
    momentum = plot(; xlabel="Time (s)", ylabel="Momentum p")
    for (u, label, color, linestyle) in (
        (plan.learned, "Learned pendulum", :blue, :solid),
        (plan.physical, "True pendulum", :red, :dash),
    )
        plot!(angle, plan.t, u[1, :]; label, color, linestyle)
        plot!(momentum, plan.t, u[2, :]; label, color, linestyle)
    end
    hline!(angle, [π]; label="Upright", linestyle=:dot, color=:black)
    action = plot(plan.t, plan.torque_values; label=false, xlabel="Time (s)",
                  ylabel="Torque (N·m)", title="Planned torque")
    objective = plot(0:(length(plan.history) - 1), plan.history; label=false, yscale=:log10,
                     xlabel="Optimizer callback", ylabel="Objective", title="Planning loss")
    savefig(plot(angle, momentum, action, objective; layout=(2, 2), size=(1000, 700)),
            joinpath(OUTPUT_DIR, "03_differentiable_control_swingup.png"))
end

function main()
    mkpath(OUTPUT_DIR)
    println("Project 03: Energy-conserving robot control")
    data = generate_data()
    println("1. Training the separable HNN on rates estimated from clean trajectories...")
    hnn = train_hnn(data)
    @printf("   HNN objective: %.6g → %.6g\n", first(hnn.history), last(hnn.history))
    println("2. Training the plain Neural ODE on the same data...")
    neural = train_neural_ode(data)
    @printf("   Neural ODE trajectory objective: %.6g → %.6g\n", first(neural.history), last(neural.history))
    println("3. Comparing unforced rollouts on the held-out initial state...")
    rollouts = benchmark_rollouts(hnn.model, neural)
    for (name, m) in pairs(rollouts.metrics)
        @printf("   %-15s RMSE %.6g | max true-energy drift %.6g J | mean %.6g J\n",
                name, m.trajectory_rmse, m.max_energy_drift, m.mean_energy_drift)
    end
    println("4. Optimizing torque through the learned pendulum's ODE solver...")
    plan = plan_control(hnn.model)
    control = control_metrics(plan)
    for (label, m) in (("Learned", control.learned), ("True", control.physical))
        @printf("   %-7s | final angle error %.6g rad | final momentum %.6g | last 0.5 s max error %.6g rad, max |p| %.6g\n",
                label, m.final_angle_error, m.final_momentum, m.hold_max_angle_error, m.hold_max_momentum)
    end
    @printf("   Control effort %.6g (N·m)²·s | objective %.6g → %.6g\n",
            control.control_effort, control.initial_loss, control.final_loss)
    learned_energy = map(rollouts.learned_drift) do d
        (; max_energy_drift=maximum(d), mean_energy_drift=mean(d))
    end
    results = (
        training=(;
            trajectory_count=length(data.trajectories), horizon_seconds=last(data.t),
            hnn_initial_loss=first(hnn.history), hnn_final_loss=last(hnn.history),
            neural_ode_initial_trajectory_loss=first(neural.history),
            neural_ode_final_trajectory_loss=last(neural.history),
        ),
        rollout=(;
            initial_state=rollouts.states.reference[:, 1], horizon_seconds=last(rollouts.t),
            metrics=rollouts.metrics, learned_energy_metrics=learned_energy,
        ),
        control=(; horizon_seconds=last(plan.t), control..., torque_coefficients=plan.coeff),
    )
    open(joinpath(OUTPUT_DIR, "results.json"), "w") do io
        JSON.print(io, results, 2)
        println(io)
    end
    save_rollout_figures(rollouts)
    save_control_figure(plan)
    println("Saved results.json and 3 figures in ", normpath(OUTPUT_DIR))
end

main()
