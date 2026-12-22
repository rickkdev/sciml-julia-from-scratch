using Test
using LinearAlgebra
using Statistics
using FastPDESurrogate

@testset "FastPDESurrogate.jl" begin
    @testset "Exact Cole-Hopf solution & MOL PDE solver validation" begin
        t_eval = collect(range(0.0, 1.0; length = 21))

        for ν in (0.03, 0.12)
            x, t, U_mol = solve_burgers_mol(ν; nx = 201, t_eval = t_eval)
            U_exact = solve_burgers_cole_hopf(ν, x, t)

            # Exact solution satisfies IC and Dirichlet BCs (limited by Float64 dynamic range at ν=0.03)
            @test maximum(abs, U_exact[:, 1] .- initial_condition.(x)) < 1e-8
            @test maximum(abs, U_exact[1, :]) < 1e-12
            @test maximum(abs, U_exact[end, :]) < 1e-12

            # Odd spatial symmetry: u(t, -x) = -u(t, x)
            @test maximum(abs, U_exact .+ reverse(U_exact; dims = 1)) < 1e-11

            # Method-of-Lines solver closely matches Cole-Hopf analytical truth
            rel_l2 = norm(U_mol - U_exact) / norm(U_exact)
            @test rel_l2 < 5e-3

            # Viscous dissipation: L2 energy strictly decays over time
            energies = [sum(abs2, U_mol[:, j]) for j in eachindex(t)]
            @test all(diff(energies) .< 0.0)

            # Single-slice solve integrates from t=0 to t=0.6 accurately
            _, _, U_slice = solve_burgers_mol(ν; nx = 201, t_eval = [0.6])
            U_slice_exact = solve_burgers_cole_hopf(ν, x, [0.6])
            @test norm(U_slice - U_slice_exact) / norm(U_slice_exact) < 5e-3
        end
    end

    @testset "Sparse snapshot generation" begin
        cfg = BurgersConfig()
        X, y, νs = generate_sparse_snapshots(cfg; train_νs = [0.03, 0.09, 0.15], n_t = 5, n_x = 11)
        @test size(X) == (3, 3 * 5 * 11)
        @test size(y) == (1, 3 * 5 * 11)
        @test νs == [0.03, 0.09, 0.15]
        @test all(isfinite, X)
        @test all(isfinite, y)
    end

    @testset "End-to-end parametric NeuralPDE PINN vs. Data-Only baseline & speedup" begin
        cfg = BurgersConfig(ν_min = 0.03, ν_max = 0.15, t_max = 1.0)

        pinn = train_pinn(
            cfg;
            hidden_dim = 24,
            depth = 3,
            dt = 0.05,
            dx = 0.06,
            dν = 0.04,
            adam_iters = 250,
            lbfgs_iters = 500,
            lr = 0.01,
            seed = 42,
            verbose = false,
        )
        @test length(pinn.loss_history) > 250
        @test pinn.loss_history[end] < 0.01 * pinn.loss_history[1]

        data_model = train_data_surrogate(
            cfg;
            train_νs = [0.03, 0.09, 0.15],
            n_t = 5,
            n_x = 21,
            hidden_dim = 24,
            depth = 3,
            adam_iters = 250,
            lbfgs_iters = 250,
            lr = 0.01,
            seed = 42,
            verbose = false,
        )
        @test data_model.loss_history[end] < 0.05 * data_model.loss_history[1]

        test_νs = [0.04, 0.06, 0.11]
        pinn_metrics = evaluate_surrogate(pinn, test_νs; nx = 51, nt = 26, mol_nx = 201)
        data_metrics = evaluate_surrogate(data_model, test_νs; nx = 51, nt = 26, mol_nx = 201)

        # Accurate across unseen viscosities with zero simulation training data
        @test all(m.rel_l2 < 0.03 for m in pinn_metrics)
        @test all(m.ic_rmse < 0.03 for m in pinn_metrics)
        @test all(m.bc_rmse < 0.03 for m in pinn_metrics)

        # PINN obeys the governing Burgers PDE dramatically better than Data-Only MLP
        mean_pinn_res = mean(m.pde_residual_rms for m in pinn_metrics)
        mean_data_res = mean(m.pde_residual_rms for m in data_metrics)
        @test mean_pinn_res < 0.3 * mean_data_res

        # Surrogate inference achieves millisecond runtime and substantial speedup over MOL
        bench = benchmark_speedup(pinn, cfg; nx = 101, nt = 51, mol_nx = 201, n_trials = 5, sweep_size = 10)
        @test bench.pinn_slice_ms < 1.0
        @test bench.pinn_field_ms < 5.0
        @test bench.slice_speedup > 50.0
        @test bench.field_speedup > 5.0
        @test bench.sweep_speedup > 5.0
    end
end
