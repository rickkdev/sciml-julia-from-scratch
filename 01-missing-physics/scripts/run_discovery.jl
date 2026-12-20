#!/usr/bin/env julia
# End-to-end missing-physics discovery (UDE + SINDy) in Julia SciML.
#
# Run from the repository root:
#   julia --project=01-missing-physics 01-missing-physics/scripts/run_discovery.jl

ENV["GKSwstype"] = "100"

using JSON
using MissingPhysics
using Plots
using Printf
using Statistics

const OUTPUT_DIR = joinpath(@__DIR__, "..", "outputs")
mkpath(OUTPUT_DIR)

function main()
    println("="^72)
    println("Project 01: Missing-Physics Discovery (UDE + SINDy in Julia SciML)")
    println("="^72)

    cfg = PendulumConfig(g_over_L = 9.81, c1 = 0.25, c2 = 0.40)
    noise_std = 0.02
    println("\n1. Generating noisy damped-pendulum trajectories (σ = $(noise_std))...")
    println("   Known physics  : dω/dt = -$(cfg.g_over_L)*sin(θ) + D(θ, ω)")
    println("   Hidden physics : D(θ, ω) = -$(cfg.c1)*ω - $(cfg.c2)*ω*|ω|")
    dataset = generate_dataset(; config=cfg, noise_std=noise_std, seed=42)
    println("   Training set   : $(length(dataset.train)) trajectories, t ∈ [0, 5] s ($(length(dataset.train[1].t)) pts each)")
    println("   Test set 1     : Long-horizon rollout, t ∈ [0, 12] s")
    println("   Test set 2     : Unseen high-energy IC u0 = $(dataset.high_energy.u0), t ∈ [0, 10] s")

    println("\n2. Training Universal Differential Equation (Lux + DifferentialEquations + SciMLSensitivity)...")
    t_start = time()
    ude = train_ude(
        dataset;
        hidden_dim = 16,
        adam_iters = 250,
        lbfgs_iters = 150,
        lr = 0.01,
        weight_decay = 1e-5,
        seed = 123,
        verbose = true,
    )
    train_secs = round(time() - t_start; digits=2)
    println("   Training finished in $(train_secs) s (final loss = $(round(ude.loss_history[end]; sigdigits=4)))")

    println("\n3. Recovering exact symbolic equation with SINDy (STLSQ)...")
    sindy = discover_missing_physics(ude, dataset)
    println("   Selected threshold λ = $(sindy.threshold)")
    println("   True missing law      : D(θ, ω) = -$(cfg.c1)*ω - $(cfg.c2)*ω*|ω|")
    println("   Recovered symbolic law: D(θ, ω) = $(sindy.expression)")
    println("   Fit to neural residual: R² = $(round(sindy.r2; digits=6)), RMSE = $(round(sindy.rmse; sigdigits=4))")

    c1_idx = findfirst(==("ω"), sindy.names)
    c2_idx = findfirst(==("ω*|ω|"), sindy.names)
    c1_hat = -sindy.coefficients[c1_idx]
    c2_hat = -sindy.coefficients[c2_idx]
    c1_rel_err = abs(c1_hat - cfg.c1) / cfg.c1 * 100
    c2_rel_err = abs(c2_hat - cfg.c2) / cfg.c2 * 100
    @printf("   c1 (viscous friction) : true = %.4f, recovered = %.4f (%.2f%% rel. error)\n", cfg.c1, c1_hat, c1_rel_err)
    @printf("   c2 (quadratic drag)   : true = %.4f, recovered = %.4f (%.2f%% rel. error)\n", cfg.c2, c2_hat, c2_rel_err)

    println("\n4. Evaluating models on training and extrapolation benchmarks...")
    metrics = evaluate_models(dataset, ude, sindy)
    println("\n   Model               | Train RMSE | Long-Horizon | High-Energy IC | Residual ID | Residual OOD")
    println("   --------------------+------------+--------------+----------------+-------------+-------------")
    for (label, m) in [
        ("Incomplete physics ", metrics.incomplete),
        ("Trained UDE (Lux)  ", metrics.ude),
        ("SINDy Symbolic ODE ", metrics.sindy),
    ]
        @printf(
            "   %s |   %.5f  |    %.5f   |     %.5f    |   %.5f   |   %.5f\n",
            label,
            m.train_rmse,
            m.long_horizon_rmse,
            m.high_energy_rmse,
            m.residual_id_rmse,
            m.residual_ood_rmse,
        )
    end

    # Save structured metrics JSON
    results = Dict(
        "config" => Dict(
            "g_over_L" => cfg.g_over_L,
            "c1_true" => cfg.c1,
            "c2_true" => cfg.c2,
            "noise_std" => noise_std,
        ),
        "training" => Dict(
            "wall_time_seconds" => train_secs,
            "iterations" => length(ude.loss_history),
            "initial_loss" => ude.loss_history[1],
            "final_loss" => ude.loss_history[end],
        ),
        "sindy" => Dict(
            "threshold" => sindy.threshold,
            "expression" => sindy.expression,
            "active_terms" => sindy.names[sindy.active_mask],
            "coefficients" => Dict(
                sindy.names[i] => sindy.coefficients[i]
                for i in eachindex(sindy.names) if sindy.active_mask[i]
            ),
            "c1_recovered" => c1_hat,
            "c2_recovered" => c2_hat,
            "c1_rel_error_pct" => c1_rel_err,
            "c2_rel_error_pct" => c2_rel_err,
            "residual_r2" => sindy.r2,
            "residual_rmse" => sindy.rmse,
        ),
        "metrics" => Dict(
            "incomplete_physics" => Dict(
                "train_rmse" => metrics.incomplete.train_rmse,
                "long_horizon_rmse" => metrics.incomplete.long_horizon_rmse,
                "high_energy_rmse" => metrics.incomplete.high_energy_rmse,
                "residual_id_rmse" => metrics.incomplete.residual_id_rmse,
                "residual_ood_rmse" => metrics.incomplete.residual_ood_rmse,
            ),
            "ude" => Dict(
                "train_rmse" => metrics.ude.train_rmse,
                "long_horizon_rmse" => metrics.ude.long_horizon_rmse,
                "high_energy_rmse" => metrics.ude.high_energy_rmse,
                "residual_id_rmse" => metrics.ude.residual_id_rmse,
                "residual_ood_rmse" => metrics.ude.residual_ood_rmse,
            ),
            "sindy" => Dict(
                "train_rmse" => metrics.sindy.train_rmse,
                "long_horizon_rmse" => metrics.sindy.long_horizon_rmse,
                "high_energy_rmse" => metrics.sindy.high_energy_rmse,
                "residual_id_rmse" => metrics.sindy.residual_id_rmse,
                "residual_ood_rmse" => metrics.sindy.residual_ood_rmse,
            ),
        ),
    )
    results_path = joinpath(OUTPUT_DIR, "results.json")
    open(results_path, "w") do io
        write(io, JSON.json(results, 2))
        write(io, "\n")
    end
    println("\n5. Saved metrics to $(results_path)")

    # Generate figures
    println("6. Generating figures in $(OUTPUT_DIR)...")
    default(
        fontfamily = "sans-serif",
        linewidth = 2.2,
        framestyle = :box,
        gridalpha = 0.25,
        legendfontsize = 8,
        guidefontsize = 10,
        titlefontsize = 11,
        dpi = 160,
    )

    # --- Figure 1: Noisy data, UDE fit, and training loss ---
    tr1 = dataset.train[1]
    inc_tr1 = MissingPhysics.predict_incomplete_trajectory(tr1.u0, tr1.t, cfg)
    ude_tr1 = predict_ude_trajectory(tr1.u0, tr1.t, ude; abstol=1e-8, reltol=1e-8)

    p1a = plot(
        tr1.t,
        tr1.u_true[1, :];
        label = "True θ(t)",
        color = :black,
        linestyle = :solid,
        xlabel = "Time t (s)",
        ylabel = "Angle θ (rad)",
        title = "Training Trajectory Fit (u₀ = [1.8, 0.0])",
    )
    scatter!(p1a, tr1.t, tr1.u_noisy[1, :]; label="Noisy measurements (σ=0.02)", color=:gray50, markersize=2.5, alpha=0.65, markerstrokewidth=0)
    plot!(p1a, tr1.t, inc_tr1[1, :]; label="Incomplete physics (no damping)", color=:crimson, linestyle=:dash, alpha=0.8)
    plot!(p1a, tr1.t, ude_tr1[1, :]; label="Trained UDE (Lux + SciML)", color=:royalblue, linewidth=2.4)

    p1b = plot(
        1:length(ude.loss_history),
        ude.loss_history;
        yscale = :log10,
        label = "Training MSE + L2",
        color = :royalblue,
        xlabel = "Optimization step",
        ylabel = "Loss (log scale)",
        title = "Two-Stage UDE Optimization (Adam → L-BFGS)",
    )
    vline!(p1b, [250]; label="Switch to L-BFGS", color=:darkorange, linestyle=:dot, linewidth=1.8)

    fig1 = plot(p1a, p1b; layout=(1, 2), size=(1100, 420), margin=5Plots.mm)
    savefig(fig1, joinpath(OUTPUT_DIR, "01_noisy_data_and_ude_fit.png"))

    # --- Figure 2: Missing-physics recovery (ID & OOD velocity range) ---
    ω_grid = collect(range(-6.0, 6.0; length=241))
    d_true = [true_missing_physics(0.5, ω, cfg) for ω in ω_grid]
    d_ude = [MissingPhysics.ude_missing_physics(0.5, ω, ude) for ω in ω_grid]
    d_sindy = [symbolic_missing_physics(0.5, ω, sindy) for ω in ω_grid]

    p2a = plot(
        ω_grid,
        d_true;
        label = "True: -$(cfg.c1)ω - $(cfg.c2)ω|ω|",
        color = :black,
        linewidth = 2.6,
        xlabel = "Angular velocity ω (rad/s)",
        ylabel = "Missing acceleration D(θ, ω)",
        title = "Learned vs. Recovered Missing Physics",
        legend = :topright,
    )
    vspan!(p2a, [-3.5, 3.5]; label="Training |ω| range", color=:lightgray, alpha=0.35)
    plot!(p2a, ω_grid, d_ude; label="Trained UDE (Lux NN)", color=:royalblue, linestyle=:dash, linewidth=2.3)
    plot!(p2a, ω_grid, d_sindy; label="SINDy: $(sindy.expression)", color=:forestgreen, linestyle=:dot, linewidth=2.6)

    # Bar chart of SINDy candidate coefficients
    p2b = bar(
        1:length(sindy.names),
        sindy.coefficients;
        xticks = (1:length(sindy.names), sindy.names),
        xrotation = 35,
        label = "SINDy coefficients",
        color = [m ? :forestgreen : :lightgray for m in sindy.active_mask],
        ylabel = "Coefficient value",
        title = "Sparse SINDy Support (2 of 10 Terms Active)",
        legend = false,
    )
    hline!(p2b, [0.0]; color=:black, linewidth=0.8)

    fig2 = plot(p2a, p2b; layout=(1, 2), size=(1100, 440), margin=6Plots.mm)
    savefig(fig2, joinpath(OUTPUT_DIR, "02_missing_physics_recovery.png"))

    # --- Figure 3: Extrapolation comparison (long-horizon + unseen high-energy IC) ---
    lh = dataset.long_horizon
    inc_lh = MissingPhysics.predict_incomplete_trajectory(lh.u0, lh.t, cfg)
    ude_lh = predict_ude_trajectory(lh.u0, lh.t, ude; abstol=1e-8, reltol=1e-8)
    sin_lh = predict_symbolic_trajectory(lh.u0, lh.t, sindy, cfg)

    p3a = plot(
        lh.t,
        lh.u_true[1, :];
        label = "Ground truth",
        color = :black,
        xlabel = "Time t (s)",
        ylabel = "Angle θ (rad)",
        title = "Long-Horizon Extrapolation (t ∈ [0, 12] s)",
    )
    vspan!(p3a, [0.0, 5.0]; label="Training window", color=:lightgray, alpha=0.35)
    plot!(p3a, lh.t, inc_lh[1, :]; label="Incomplete physics", color=:crimson, linestyle=:dash, alpha=0.7)
    plot!(p3a, lh.t, ude_lh[1, :]; label="Trained UDE", color=:royalblue, linestyle=:dashdot)
    plot!(p3a, lh.t, sin_lh[1, :]; label="SINDy Symbolic ODE", color=:forestgreen, linestyle=:dot, linewidth=2.5)

    he = dataset.high_energy
    inc_he = MissingPhysics.predict_incomplete_trajectory(he.u0, he.t, cfg)
    ude_he = predict_ude_trajectory(he.u0, he.t, ude; abstol=1e-8, reltol=1e-8)
    sin_he = predict_symbolic_trajectory(he.u0, he.t, sindy, cfg)

    p3b = plot(
        he.t,
        he.u_true[2, :];
        label = "Ground truth",
        color = :black,
        xlabel = "Time t (s)",
        ylabel = "Angular velocity ω (rad/s)",
        title = "Unseen High-Energy IC (u₀ = [2.2, 3.8])",
    )
    plot!(p3b, he.t, inc_he[2, :]; label="Incomplete physics", color=:crimson, linestyle=:dash, alpha=0.7)
    plot!(p3b, he.t, ude_he[2, :]; label="Trained UDE (NN extrapolates)", color=:royalblue, linestyle=:dashdot)
    plot!(p3b, he.t, sin_he[2, :]; label="SINDy Symbolic ODE", color=:forestgreen, linestyle=:dot, linewidth=2.5)

    fig3 = plot(p3a, p3b; layout=(1, 2), size=(1100, 420), margin=5Plots.mm)
    savefig(fig3, joinpath(OUTPUT_DIR, "03_extrapolation_comparison.png"))

    println("   Saved 3 plots to $(OUTPUT_DIR)/")
    println("\nDone!")
end

main()
