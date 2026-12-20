using Test
using LinearAlgebra
using Random
using Statistics
using Zygote
using MissingPhysics

@testset "MissingPhysics.jl" begin
    @testset "Dataset generation & physics properties" begin
        cfg = PendulumConfig(g_over_L=9.81, c1=0.25, c2=0.40)
        ds1 = generate_dataset(; config=cfg, noise_std=0.02, seed=42)
        ds2 = generate_dataset(; config=cfg, noise_std=0.02, seed=42)

        # Deterministic generation
        @test ds1.train[1].u_noisy == ds2.train[1].u_noisy
        @test length(ds1.train) == 3
        @test size(ds1.train[1].u_true) == (2, 101)
        @test size(ds1.long_horizon.u_true) == (2, 241)

        # Mechanical energy must strictly decrease under positive damping
        tr = ds1.long_horizon
        energy(u) = 0.5 * u[2]^2 + cfg.g_over_L * (1.0 - cos(u[1]))
        e_start = energy(tr.u_true[:, 1])
        e_end = energy(tr.u_true[:, end])
        @test e_end < 0.25 * e_start

        # Empirical noise scale close to requested σ
        empirical_std = std(vec(ds1.train[1].u_noisy .- ds1.train[1].u_true))
        @test 0.01 < empirical_std < 0.035
    end

    @testset "UDE forward pass and SciMLSensitivity gradient check" begin
        cfg = PendulumConfig()
        model, params, st = build_ude_network(; hidden_dim=8, seed=7)
        u0 = [1.2, 0.5]
        t = collect(0.0:0.1:1.0)

        pred = predict_ude_trajectory(u0, t, model, params, st, cfg.g_over_L)
        @test size(pred) == (2, length(t))
        @test all(isfinite, pred)

        # Compare adjoint gradient from SciMLSensitivity + Zygote against central finite differences
        loss(p) = sum(abs2, predict_ude_trajectory(u0, t, model, p, st, cfg.g_over_L; abstol=1e-9, reltol=1e-9))
        grad_ad = Zygote.gradient(loss, params)[1]
        @test all(isfinite, grad_ad)

        ε = 1e-6
        p_vec = Vector(params)
        for idx in (1, 10, length(p_vec))
            p_plus = copy(params)
            p_minus = copy(params)
            p_plus[idx] += ε
            p_minus[idx] -= ε
            fd = (loss(p_plus) - loss(p_minus)) / (2ε)
            @test isapprox(grad_ad[idx], fd; rtol=1e-3, atol=1e-4)
        end
    end

    @testset "SINDy STLSQ exact symbolic recovery" begin
        cfg = PendulumConfig(g_over_L=9.81, c1=0.25, c2=0.40)
        rng = MersenneTwister(99)
        states = vcat(
            rand(rng, 400)' .* 4.0 .- 2.0,
            rand(rng, 400)' .* 8.0 .- 4.0,
        )
        y_clean = [true_missing_physics(states[1, i], states[2, i], cfg) for i in 1:size(states, 2)]
        Θ = build_candidate_library(states)

        ξ, active = stlsq(Θ, y_clean; threshold=0.05)
        @test CANDIDATE_NAMES[active] == ["ω", "ω*|ω|"]
        @test isapprox(ξ[findfirst(==("ω"), CANDIDATE_NAMES)], -cfg.c1; atol=1e-10)
        @test isapprox(ξ[findfirst(==("ω*|ω|"), CANDIDATE_NAMES)], -cfg.c2; atol=1e-10)

        # Noisy residual recovery
        y_noisy = y_clean .+ 0.02 .* randn(rng, length(y_clean))
        ξ_n, active_n = stlsq(Θ, y_noisy; threshold=0.05)
        @test CANDIDATE_NAMES[active_n] == ["ω", "ω*|ω|"]
        @test isapprox(ξ_n[findfirst(==("ω"), CANDIDATE_NAMES)], -cfg.c1; atol=0.02)
        @test isapprox(ξ_n[findfirst(==("ω*|ω|"), CANDIDATE_NAMES)], -cfg.c2; atol=0.02)
    end

    @testset "End-to-end UDE + SINDy missing-physics discovery" begin
        cfg = PendulumConfig(g_over_L=9.81, c1=0.25, c2=0.40)
        ds = generate_dataset(; config=cfg, noise_std=0.02, seed=42)

        ude = train_ude(
            ds;
            hidden_dim=16,
            adam_iters=200,
            lbfgs_iters=100,
            lr=0.01,
            weight_decay=1e-5,
            seed=123,
            verbose=false,
        )
        @test ude.loss_history[end] < 0.05 * ude.loss_history[1]

        sindy = discover_missing_physics(ude, ds)
        @test sindy.names[sindy.active_mask] == ["ω", "ω*|ω|"]
        @test sindy.r2 > 0.99

        c1_hat = -sindy.coefficients[findfirst(==("ω"), sindy.names)]
        c2_hat = -sindy.coefficients[findfirst(==("ω*|ω|"), sindy.names)]
        @test isapprox(c1_hat, cfg.c1; rtol=0.10)
        @test isapprox(c2_hat, cfg.c2; rtol=0.10)

        metrics = evaluate_models(ds, ude, sindy)
        # Both UDE and SINDy should dramatically beat incomplete physics
        @test metrics.ude.long_horizon_rmse < 0.1 * metrics.incomplete.long_horizon_rmse
        @test metrics.sindy.long_horizon_rmse < 0.1 * metrics.incomplete.long_horizon_rmse
        # SINDy should beat the neural UDE on out-of-distribution velocity extrapolation
        @test metrics.sindy.residual_ood_rmse < metrics.ude.residual_ood_rmse
    end
end
