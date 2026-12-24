using Test
using ForwardDiff
using EnergyConservingControl
using Zygote

@testset "EnergyConservingControl.jl" begin
    @testset "Physical pendulum and symplectic integration" begin
        @test true_energy(0.0, 0.0) == 0.0
        @test true_energy(π, 0.0) ≈ 19.62
        @test true_dynamics(0.0, 0.0) == (0.0, 0.0)
        q, p = 1.1, -0.6
        dq, dp = true_dynamics(q, p)
        @test dq ≈ ForwardDiff.derivative(v -> true_energy(q, v), p)
        @test dp ≈ -ForwardDiff.derivative(x -> true_energy(x, p), q)

        t = collect(0.0:0.05:60.0)
        u0 = [2.05, -0.35]
        u = symplectic_rollout(identity, q -> last(true_dynamics(q, 0.0)), u0, t)
        @test size(u) == (2, length(t))
        @test u[:, 1] == u0
        @test maximum(v -> abs(true_energy(v...) - true_energy(u0...)), eachcol(u)) < 1e-5
    end

    @testset "Torque basis" begin
        basis = TorqueBasis()
        @test torque(basis, zeros(length(basis.centers)), 1.5) == 0.0
        @test torque(basis, ones(length(basis.centers)), 2.0) ≈ 1.0
        @test_throws ArgumentError TorqueBasis(; duration=0.0)
        @test_throws ArgumentError TorqueBasis(; count=1)
    end

    @testset "Learned dynamics, control sensitivity, and transfer" begin
        data = generate_data()
        @test length(data.trajectories) == 6
        @test size(data.states) == size(data.rates)
        @test all(isfinite, data.rates)
        fit = train_hnn(data)
        hnn = fit.model
        @test last(fit.history) < 1e-4 * first(fit.history)

        q, p = 0.7, 1.4
        dq, dp = hnn_dynamics(hnn, q, p)
        ε = 1e-5
        @test dq ≈ (hnn_energy(hnn, q, p + ε) - hnn_energy(hnn, q, p - ε)) / (2ε) rtol=1e-6
        @test dp ≈ -(hnn_energy(hnn, q + ε, p) - hnn_energy(hnn, q - ε, p)) / (2ε) rtol=1e-6
        @test hnn_energy(hnn, q + 2π, -p) ≈ hnn_energy(hnn, q, p)

        t = collect(0.0:0.02:1.0)
        basis = TorqueBasis(; duration=last(t), count=5)
        coeff = [0.5, -0.1, 0.8, 0.1, 0.3]
        direction = [1.0, 0.2, -0.7, 0.1, 0.5]
        loss(c) = control_loss(hnn, basis, c, t)
        ad = Zygote.gradient(α -> loss(coeff + α * direction), 0.0)[1]
        fd = (loss(coeff + ε * direction) - loss(coeff - ε * direction)) / (2ε)
        @test abs(ad) > 1e-3
        @test ad ≈ fd rtol=1e-4 atol=1e-5

        baseline = train_neural_ode(data)
        @test last(baseline.history) < first(baseline.history)
        rollout = benchmark_rollouts(hnn, baseline)
        structured = rollout.metrics.hnn_symplectic
        blackbox = rollout.metrics.neural_ode
        @test all(isfinite, rollout.states.hnn_symplectic)
        @test maximum(rollout.learned_drift.hnn_symplectic) < 1e-5
        @test structured.max_energy_drift < 0.01 * blackbox.max_energy_drift
        @test structured.mean_energy_drift < 0.01 * blackbox.mean_energy_drift
        @test structured.trajectory_rmse < blackbox.trajectory_rmse
        @test structured.trajectory_rmse < 0.1

        plan = plan_control(hnn)
        metrics = control_metrics(plan)
        @test metrics.final_loss < metrics.initial_loss
        @test isfinite(metrics.control_effort) && metrics.control_effort > 0
        for m in (metrics.learned, metrics.physical)
            @test m.final_angle_error < 0.05
            @test m.final_momentum < 0.15
            @test m.hold_max_angle_error < 0.1
            @test m.hold_max_momentum < 0.2
        end
    end
end
