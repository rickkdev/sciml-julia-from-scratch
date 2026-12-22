#!/usr/bin/env julia
# End-to-end parametric 1D viscous Burgers' PDE surrogate (NeuralPDE.jl PINN vs. Data-Only MLP).
#
# Run from the repository root:
#   julia --project=02-fast-pde-surrogate 02-fast-pde-surrogate/scripts/run_surrogate.jl

ENV["GKSwstype"] = "100"

using FastPDESurrogate
using JSON
using LinearAlgebra
using Plots
using Printf
using Statistics

const OUTPUT_DIR = joinpath(@__DIR__, "..", "outputs")
mkpath(OUTPUT_DIR)

function metrics_to_dict(m::ViscosityMetrics)
    return Dict(
        "nu" => m.ν,
        "rel_l2_pct" => m.rel_l2 * 100.0,
        "rmse" => m.rmse,
        "max_err" => m.max_err,
        "ic_rmse" => m.ic_rmse,
        "bc_rmse" => m.bc_rmse,
        "pde_residual_rms" => m.pde_residual_rms,
    )
end

function main()
    println("="^76)
    println("Project 02: Fast PDE Surrogate (Parametric Burgers' PINN in Julia SciML)")
    println("="^76)

    cfg = BurgersConfig(ν_min = 0.03, ν_max = 0.15, t_max = 1.0, x_min = -1.0, x_max = 1.0)
    eval_νs = [0.03, 0.04, 0.05, 0.06, 0.08, 0.09, 0.11, 0.13, 0.15]
    unseen_νs = [0.04, 0.05, 0.06, 0.08, 0.11, 0.13]
    data_train_νs = [0.03, 0.09, 0.15]

    # 1. Validate reference MOL solver against exact Cole-Hopf analytical solution
    println("\n1. Validating Method-of-Lines PDE solver (Rodas5P, nx=201) against exact Cole-Hopf solution...")
    t_check = collect(range(0.0, cfg.t_max; length = 51))
    cole_hopf_errors = Dict{String, Float64}()
    for ν_val in [0.03, 0.06, 0.15]
        x_mol, _, U_mol = solve_burgers_mol(ν_val; nx = 201, t_eval = t_check)
        U_exact = solve_burgers_cole_hopf(ν_val, x_mol, t_check)
        rel_err = norm(U_mol - U_exact) / norm(U_exact)
        cole_hopf_errors[string(ν_val)] = rel_err
        @printf("   ν = %.2f | MOL vs. Cole-Hopf relative L2 error = %.4e\n", ν_val, rel_err)
    end

    # 2. Train parametric PINN with NeuralPDE.jl (zero simulation data)
    println("\n2. Training parametric PINN via NeuralPDE.jl + ModelingToolkit + Lux (zero simulation data)...")
    t_pinn_start = time()
    pinn = train_pinn(
        cfg;
        hidden_dim = 32,
        depth = 3,
        dt = 0.05,
        dx = 0.05,
        dν = 0.03,
        adam_iters = 400,
        lbfgs_iters = 1000,
        lr = 0.01,
        seed = 42,
        verbose = true,
    )
    pinn_train_secs = round(time() - t_pinn_start; digits = 2)
    @printf(
        "   PINN training finished in %.2f s (%d steps, final loss = %.4e)\n",
        pinn_train_secs,
        length(pinn.loss_history),
        pinn.loss_history[end],
    )

    # 3. Train Data-Only Lux MLP baseline on sparse snapshots
    println("\n3. Training Data-Only Lux MLP baseline on sparse snapshots (ν ∈ $(data_train_νs), 5 times × 21 x-pts)...")
    t_data_start = time()
    data_model = train_data_surrogate(
        cfg;
        train_νs = data_train_νs,
        n_t = 5,
        n_x = 21,
        hidden_dim = 32,
        depth = 3,
        adam_iters = 400,
        lbfgs_iters = 400,
        lr = 0.01,
        weight_decay = 1e-6,
        seed = 42,
        verbose = true,
    )
    data_train_secs = round(time() - t_data_start; digits = 2)
    @printf(
        "   Data-Only MLP finished in %.2f s (%d snapshots, final loss = %.4e)\n",
        data_train_secs,
        data_model.num_points,
        data_model.loss_history[end],
    )

    # 4. Evaluate accuracy and governing-PDE compliance across all viscosities
    println("\n4. Evaluating accuracy & governing PDE residual across ν ∈ [0.03, 0.15]...")
    pinn_metrics = evaluate_surrogate(pinn, eval_νs; nx = 101, nt = 51, mol_nx = 201)
    data_metrics = evaluate_surrogate(data_model, eval_νs; nx = 101, nt = 51, mol_nx = 201)

    println("\n     ν  | PINN Rel L2 | Data Rel L2 | PINN PDE Res | Data PDE Res | Regime")
    println("   -----+-------------+-------------+--------------+--------------+------------")
    for (mp, md) in zip(pinn_metrics, data_metrics)
        tag = mp.ν in data_train_νs ? "data-seen" : "unseen"
        @printf(
            "   %.2f |    %5.2f%%   |    %5.2f%%   |   %.4f     |   %.4f     | %s\n",
            mp.ν,
            mp.rel_l2 * 100,
            md.rel_l2 * 100,
            mp.pde_residual_rms,
            md.pde_residual_rms,
            tag,
        )
    end

    unseen_pinn = [m for m in pinn_metrics if m.ν in unseen_νs]
    unseen_data = [m for m in data_metrics if m.ν in unseen_νs]
    mean_pinn_unseen_l2 = mean(m.rel_l2 for m in unseen_pinn) * 100
    mean_data_unseen_l2 = mean(m.rel_l2 for m in unseen_data) * 100
    mean_pinn_res = mean(m.pde_residual_rms for m in pinn_metrics)
    mean_data_res = mean(m.pde_residual_rms for m in data_metrics)

    @printf("\n   Mean unseen Rel L2 : PINN = %.2f%% vs. Data-Only = %.2f%%\n", mean_pinn_unseen_l2, mean_data_unseen_l2)
    @printf("   Mean PDE residual  : PINN = %.4f vs. Data-Only = %.4f (%.1f× lower)\n",
        mean_pinn_res, mean_data_res, mean_data_res / mean_pinn_res)

    # 5. Benchmark wall-clock speedup vs. Method-of-Lines PDE solver
    println("\n5. Benchmarking inference speed on CPU (101 × 51 = 5,151 space-time points per query)...")
    bench = benchmark_speedup(pinn, cfg; nx = 101, nt = 51, mol_nx = 201, n_trials = 15, sweep_size = 50)
    @printf("   Single slice (t=0.6) : MOL = %.2f ms | PINN = %.3f ms (%.0f× speedup)\n",
        bench.mol_slice_ms, bench.pinn_slice_ms, bench.slice_speedup)
    @printf("   Full field (101×51)  : MOL = %.2f ms | PINN = %.3f ms (%.1f× speedup)\n",
        bench.mol_single_ms, bench.pinn_field_ms, bench.field_speedup)
    @printf("   %d-ν batched sweep   : MOL = %.1f ms | PINN = %.2f ms (%.1f× speedup)\n",
        bench.sweep_size, bench.mol_sweep_ms, bench.pinn_sweep_ms, bench.sweep_speedup)

    # 6. Save structured metrics JSON
    results = Dict(
        "config" => Dict(
            "nu_min" => cfg.ν_min,
            "nu_max" => cfg.ν_max,
            "t_max" => cfg.t_max,
            "x_min" => cfg.x_min,
            "x_max" => cfg.x_max,
            "data_train_viscosities" => data_train_νs,
            "unseen_test_viscosities" => unseen_νs,
        ),
        "cole_hopf_validation_rel_l2" => cole_hopf_errors,
        "training" => Dict(
            "pinn" => Dict(
                "wall_time_seconds" => pinn_train_secs,
                "steps" => length(pinn.loss_history),
                "adam_steps" => pinn.adam_steps,
                "initial_loss" => pinn.loss_history[1],
                "final_loss" => pinn.loss_history[end],
                "simulation_data_points" => 0,
            ),
            "data_only" => Dict(
                "wall_time_seconds" => data_train_secs,
                "steps" => length(data_model.loss_history),
                "initial_loss" => data_model.loss_history[1],
                "final_loss" => data_model.loss_history[end],
                "simulation_data_points" => data_model.num_points,
            ),
        ),
        "summary" => Dict(
            "pinn_mean_unseen_rel_l2_pct" => mean_pinn_unseen_l2,
            "data_mean_unseen_rel_l2_pct" => mean_data_unseen_l2,
            "pinn_mean_all_rel_l2_pct" => mean(m.rel_l2 for m in pinn_metrics) * 100,
            "data_mean_all_rel_l2_pct" => mean(m.rel_l2 for m in data_metrics) * 100,
            "pinn_mean_pde_residual_rms" => mean_pinn_res,
            "data_mean_pde_residual_rms" => mean_data_res,
            "pde_residual_reduction_factor" => mean_data_res / mean_pinn_res,
        ),
        "speedup" => Dict(
            "grid_points" => bench.grid_points,
            "mol_slice_ms" => bench.mol_slice_ms,
            "mol_single_ms" => bench.mol_single_ms,
            "pinn_slice_ms" => bench.pinn_slice_ms,
            "slice_speedup" => bench.slice_speedup,
            "pinn_field_ms" => bench.pinn_field_ms,
            "field_speedup" => bench.field_speedup,
            "sweep_size" => bench.sweep_size,
            "mol_sweep_ms" => bench.mol_sweep_ms,
            "pinn_sweep_ms" => bench.pinn_sweep_ms,
            "sweep_speedup" => bench.sweep_speedup,
        ),
        "per_viscosity" => Dict(
            "pinn" => [metrics_to_dict(m) for m in pinn_metrics],
            "data_only" => [metrics_to_dict(m) for m in data_metrics],
        ),
    )
    results_path = joinpath(OUTPUT_DIR, "results.json")
    open(results_path, "w") do io
        write(io, JSON.json(results, 2))
        write(io, "\n")
    end
    println("\n6. Saved metrics to $(results_path)")

    # 7. Generate publication-quality figures
    println("7. Generating figures in $(OUTPUT_DIR)...")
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

    # --- Figure 1: PINN training loss & space-time solution field at unseen ν = 0.04 ---
    ν_show = 0.04
    t_grid = collect(range(0.0, cfg.t_max; length = 51))
    x_mol, _, U_mol_show = solve_burgers_mol(ν_show; nx = 201, t_eval = t_grid)
    x_grid = x_mol[1:2:end]
    U_ref_show = U_mol_show[1:2:end, :]
    U_pinn_show = predict_field(pinn, x_grid, t_grid, ν_show)
    U_err_show = abs.(U_pinn_show .- U_ref_show)

    p1a = plot(
        1:length(pinn.loss_history),
        pinn.loss_history;
        yscale = :log10,
        color = :royalblue,
        label = "PINN loss (PDE + IC + BC)",
        xlabel = "Optimization step",
        ylabel = "Loss (log scale)",
        title = "Two-Stage PINN Training (Adam → L-BFGS)",
    )
    vline!(p1a, [pinn.adam_steps]; color = :darkorange, linestyle = :dot, linewidth = 1.8, label = "Switch to L-BFGS")

    p1b = heatmap(
        t_grid,
        x_grid,
        U_ref_show;
        color = :RdBu,
        clims = (-1.0, 1.0),
        xlabel = "Time t",
        ylabel = "Space x",
        title = "Reference MOL Solver (ν = $(ν_show), unseen)",
        colorbar_title = "u(t, x)",
    )

    p1c = heatmap(
        t_grid,
        x_grid,
        U_pinn_show;
        color = :RdBu,
        clims = (-1.0, 1.0),
        xlabel = "Time t",
        ylabel = "Space x",
        title = "NeuralPDE.jl PINN Surrogate (ν = $(ν_show))",
        colorbar_title = "u(t, x)",
    )

    p1d = heatmap(
        t_grid,
        x_grid,
        U_err_show;
        color = :viridis,
        xlabel = "Time t",
        ylabel = "Space x",
        title = @sprintf("Absolute Error |u_PINN - u_ref| (Rel L2 = %.2f%%)",
            norm(U_pinn_show - U_ref_show) / norm(U_ref_show) * 100),
        colorbar_title = "|error|",
    )

    fig1 = plot(p1a, p1b, p1c, p1d; layout = (2, 2), size = (1160, 780), margin = 6Plots.mm)
    savefig(fig1, joinpath(OUTPUT_DIR, "01_pinn_training_and_solution.png"))

    # --- Figure 2: PINN vs Data-Only MLP (time slices, accuracy, governing PDE residual) ---
    U_data_show = predict_field(data_model, x_grid, t_grid, ν_show)
    slice_times = [0.0, 0.3, 0.6, 1.0]
    slice_indices = [argmin(abs.(t_grid .- ts)) for ts in slice_times]
    palette = [:navy, :royalblue, :teal, :darkorange]

    p2a = plot(
        xlabel = "Space x",
        ylabel = "Velocity u(t, x)",
        title = "Unseen ν = $(ν_show): Time Slices",
        legend = :topright,
    )
    for (idx_t, col) in zip(slice_indices, palette)
        ts = t_grid[idx_t]
        plot!(p2a, x_grid, U_ref_show[:, idx_t]; color = col, linestyle = :solid, linewidth = 2.2,
            label = @sprintf("Ref t=%.1f", ts))
        plot!(p2a, x_grid, U_pinn_show[:, idx_t]; color = col, linestyle = :dash, linewidth = 2.0,
            label = idx_t == slice_indices[1] ? "PINN (dashed)" : "")
        plot!(p2a, x_grid, U_data_show[:, idx_t]; color = col, linestyle = :dot, linewidth = 2.0,
            label = idx_t == slice_indices[1] ? "Data-Only (dotted)" : "")
    end

    pinn_l2s = [m.rel_l2 * 100 for m in pinn_metrics]
    data_l2s = [m.rel_l2 * 100 for m in data_metrics]
    p2b = plot(
        eval_νs,
        pinn_l2s;
        marker = :circle,
        color = :royalblue,
        label = "NeuralPDE PINN (0 data pts)",
        xlabel = "Viscosity ν",
        ylabel = "Relative L2 error (%)",
        title = "Solution Error Across Viscosity",
        legend = :topright,
    )
    plot!(p2b, eval_νs, data_l2s; marker = :diamond, color = :crimson, linestyle = :dash,
        label = "Data-Only MLP ($(data_model.num_points) pts)")
    vline!(p2b, data_train_νs; color = :gray60, linestyle = :dot, linewidth = 1.3, label = "Data-Only train ν")

    pinn_res = [m.pde_residual_rms for m in pinn_metrics]
    data_res = [m.pde_residual_rms for m in data_metrics]
    p2c = plot(
        eval_νs,
        pinn_res;
        yscale = :log10,
        marker = :circle,
        color = :royalblue,
        label = "NeuralPDE PINN",
        xlabel = "Viscosity ν",
        ylabel = "RMS PDE residual (log scale)",
        title = "Governing PDE Compliance",
        legend = :topright,
    )
    plot!(p2c, eval_νs, data_res; marker = :diamond, color = :crimson, linestyle = :dash,
        label = "Data-Only MLP")
    vline!(p2c, data_train_νs; color = :gray60, linestyle = :dot, linewidth = 1.3, label = "Data-Only train ν")

    fig2 = plot(p2a, p2b, p2c; layout = (1, 3), size = (1380, 430), margin = 6Plots.mm)
    savefig(fig2, joinpath(OUTPUT_DIR, "02_pinn_vs_data_only_physics.png"))

    # --- Figure 3: Shock-front regimes & wall-clock speedup benchmark ---
    t_shock = 0.6
    t_shock_idx = argmin(abs.(t_grid .- t_shock))
    regime_νs = [0.03, 0.06, 0.15]
    regime_colors = [:crimson, :royalblue, :forestgreen]
    regime_labels = ["ν = 0.03 (sharp shock)", "ν = 0.06 (intermediate)", "ν = 0.15 (diffusive)"]

    p3a = plot(
        xlabel = "Space x",
        ylabel = "Velocity u(t = 0.6, x)",
        title = "Parametric PINN Across Viscosity Regimes (t = 0.6)",
        legend = :topright,
    )
    for (ν_val, col, lbl) in zip(regime_νs, regime_colors, regime_labels)
        x_m, _, U_m = solve_burgers_mol(ν_val; nx = 201, t_eval = t_grid)
        U_r = U_m[1:2:end, t_shock_idx]
        U_p = predict_field(pinn, x_m[1:2:end], [t_shock], ν_val)[:, 1]
        plot!(p3a, x_m[1:2:end], U_r; color = col, linestyle = :solid, linewidth = 2.4, label = "Ref: $(lbl)")
        plot!(p3a, x_m[1:2:end], U_p; color = col, linestyle = :dash, linewidth = 2.4,
            label = ν_val == regime_νs[1] ? "PINN (dashed)" : "")
    end

    bar_labels = [
        "PINN\n(t=0.6)",
        "MOL\n(t=0.6)",
        "PINN\n(field)",
        "MOL\n(field)",
        "PINN\n($(bench.sweep_size)-ν)",
        "MOL\n($(bench.sweep_size)-ν)",
    ]
    bar_vals = [
        bench.pinn_slice_ms,
        bench.mol_slice_ms,
        bench.pinn_field_ms,
        bench.mol_single_ms,
        bench.pinn_sweep_ms,
        bench.mol_sweep_ms,
    ]
    bar_colors = [:teal, :gray60, :royalblue, :gray45, :royalblue, :gray45]
    y_floor = 0.01
    p3b = bar(
        1:6,
        bar_vals;
        xticks = (1:6, bar_labels),
        yscale = :log10,
        fillrange = y_floor,
        color = bar_colors,
        ylabel = "Wall-clock time (ms, log scale)",
        title = @sprintf("CPU Speedup: %.0f× Slice | %.0f× Field | %.0f× Sweep",
            bench.slice_speedup, bench.field_speedup, bench.sweep_speedup),
        legend = false,
        ylims = (y_floor, bench.mol_sweep_ms * 4.5),
    )
    for (i, v) in enumerate(bar_vals)
        lbl = v < 1.0 ? @sprintf("%.2f ms", v) : @sprintf("%.1f ms", v)
        annotate!(p3b, i, v * 1.55, text(lbl, 8.5, :black, :center))
    end

    fig3 = plot(p3a, p3b; layout = (1, 2), size = (1140, 440), margin = 6Plots.mm)
    savefig(fig3, joinpath(OUTPUT_DIR, "03_speedup_and_shock_profiles.png"))

    println("   Saved 3 plots to $(OUTPUT_DIR)/")
    println("\nDone!")
end

main()
