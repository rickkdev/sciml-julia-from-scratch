module EnergyConservingControl

using ComponentArrays
using DifferentialEquations
using ForwardDiff
using LinearAlgebra
using Lux
using Optimization
using OptimizationOptimJL
using OptimizationOptimisers
using OrdinaryDiffEqSymplecticRK: KahanLi6
using Random
using SciMLBase: successful_retcode
using SciMLSensitivity
using Statistics
using Zygote

export true_energy, true_dynamics, generate_data, build_hnn, hnn_energy, hnn_dynamics,
       train_hnn, train_neural_ode, symplectic_rollout, benchmark_rollouts,
       TorqueBasis, torque, control_rollout, control_loss, plan_control, control_metrics

const GRAVITY = 9.81
const TRAIN_INITIAL_STATES = ([0.8, 0.0], [1.5, -0.8], [-1.8, 1.2],
                              [2.4, 0.0], [-2.8, 0.6], [3.02, 0.0])

true_energy(q, p) = p^2 / 2 + GRAVITY * (1 - cos(q))

true_dynamics(q, p) = (p, -GRAVITY * sin(q))

function tsit5_rollout(rhs, u0, t, params=nothing; tol=1e-9, kwargs...)
    prob = ODEProblem(rhs, u0, (first(t), last(t)), params)
    return solve(prob, Tsit5(); saveat=t, abstol=tol, reltol=tol, kwargs...)
end

function checked_array(sol)
    successful_retcode(sol) || error("ODE solve failed: $(sol.retcode)")
    return Array(sol)
end

function generate_data()
    t = collect(0.0:0.025:4.0)
    rhs(u, _, t) = collect(true_dynamics(u...))
    trajectories = [checked_array(tsit5_rollout(rhs, u0, t; tol=1e-12))
                    for u0 in TRAIN_INITIAL_STATES]

    # Five-point centered differences use only the observed states.
    i = 3:2:(length(t) - 2)
    states = hcat((u[:, i] for u in trajectories)...)
    rates = hcat(((u[:, i .- 2] - 8u[:, i .- 1] + 8u[:, i .+ 1] - u[:, i .+ 2]) /
                 (12 * (t[2] - t[1])) for u in trajectories)...)
    return (; t, trajectories, states, rates)
end

struct HNN{M,P,S}
    model::M
    params::P
    state::S
end

energy_features(nonlinear, input) = vcat(0.05 .* nonlinear, input)

function build_hnn(; seed=123)
    energy_network() = Lux.Chain(
        Lux.SkipConnection(Lux.Dense(1, 4, tanh; use_bias=false), energy_features),
        Lux.Dense(5, 1; use_bias=false),
    )
    model = (; kinetic=energy_network(), potential=energy_network())
    rng = MersenneTwister(seed)
    kp, ks = Lux.setup(rng, model.kinetic)
    vp, vs = Lux.setup(rng, model.potential)
    params = ComponentArray(Lux.f64((; kinetic=kp, potential=vp)))
    params.kinetic.layer_2.weight .= 0.0
    params.potential.layer_2.weight .= 0.0
    return HNN(model, params, (; kinetic=ks, potential=vs))
end

kinetic(h, p) = first(first(h.model.kinetic([p^2 / 20], h.params.kinetic, h.state.kinetic)))
potential(h, q) = first(first(h.model.potential([(1 - cos(q)) / 2], h.params.potential, h.state.potential)))

hnn_energy(h, q, p) = kinetic(h, p) + potential(h, q)

function hnn_dynamics(h, q, p)
    return (ForwardDiff.derivative(x -> kinetic(h, x), p),
            -ForwardDiff.derivative(x -> potential(h, x), q))
end

function optimize(loss, init, ad; adam_iters, lbfgs_iters, lr)
    history = [loss(init, nothing)]
    function record(_, value)
        push!(history, value)
        return false
    end
    f = OptimizationFunction(loss, ad)
    problem = OptimizationProblem(f, init)
    warmup = solve(problem, Adam(lr); maxiters=adam_iters, callback=record)
    refined = solve(remake(problem; u0=warmup.u), LBFGS(); maxiters=lbfgs_iters, callback=record)
    push!(history, loss(refined.u, nothing))
    return (; params=refined.u, history)
end

function train_hnn(data; seed=123, adam_iters=80, lbfgs_iters=100)
    h = build_hnn(; seed)
    function loss(params, _)
        candidate = HNN(h.model, params, h.state)
        error = sum(axes(data.states, 2)) do i
            q, p = data.states[:, i]
            dq, dp = hnn_dynamics(candidate, q, p)
            return (dq - data.rates[1, i])^2 + (dp - data.rates[2, i])^2
        end
        penalty = sum(abs2, params.kinetic.layer_2.weight[1:4]) +
                  sum(abs2, params.potential.layer_2.weight[1:4])
        return error / length(data.rates) + 1e-3 * penalty
    end
    fit = optimize(loss, h.params, Optimization.AutoForwardDiff();
                   adam_iters, lbfgs_iters, lr=0.08)
    return (; model=HNN(h.model, fit.params, h.state), history=fit.history)
end

neural_rhs(model, state, u, params) = [1.0, 3.0] .* first(model(u ./ [1.0, 3.0], params, state))

function train_neural_ode(data; seed=123, adam_iters=40, lbfgs_iters=80)
    model = Lux.Chain(Lux.Dense(2, 16, tanh), Lux.Dense(16, 2))
    ps, st = Lux.setup(MersenneTwister(seed), model)
    params = ComponentArray(Lux.f64(ps))

    function rate_loss(p, _)
        prediction = neural_rhs(model, st, data.states, p)
        return mean(abs2, (prediction - data.rates) ./ [1.0, 3.0])
    end
    warm = optimize(rate_loss, params, Optimization.AutoZygote();
                    adam_iters=120, lbfgs_iters=100, lr=0.02)

    rhs(u, p, t) = neural_rhs(model, st, u, p)
    function trajectory_loss(p, _)
        return mean(data.trajectories) do truth
            sol = tsit5_rollout(rhs, truth[:, 1], data.t, p; tol=1e-6,
                sensealg=InterpolatingAdjoint(autojacvec=ReverseDiffVJP(true)))
            successful_retcode(sol) || return Inf
            return mean(abs2, (Array(sol) - truth) ./ [1.0, 3.0])
        end
    end
    fit = optimize(trajectory_loss, warm.params, Optimization.AutoZygote();
                   adam_iters, lbfgs_iters, lr=0.001)
    return (; model, state=st, params=fit.params, history=fit.history, rate_history=warm.history)
end

function symplectic_rollout(dq, dp, u0, t; dt=0.025)
    force(p, q, _, t) = [dp(only(q))]
    velocity(p, q, _, t) = [dq(only(p))]
    prob = DynamicalODEProblem(force, velocity, u0[2:2], u0[1:1], (first(t), last(t)))
    pq = checked_array(solve(prob, KahanLi6(); dt, saveat=t))
    return pq[[2, 1], :]
end

energy_drift(energy, u) = abs.(map(v -> energy(v...), eachcol(u)) .- energy(u[:, 1]...))

function benchmark_rollouts(hnn, neural; u0=[2.05, -0.35], t=collect(0.0:0.05:60.0))
    physical(u, _, t) = collect(true_dynamics(u...))
    blackbox(u, p, t) = neural_rhs(neural.model, neural.state, u, p)
    learned(u, _, t) = collect(hnn_dynamics(hnn, u...))
    dq(p) = ForwardDiff.derivative(x -> kinetic(hnn, x), p)
    dp(q) = -ForwardDiff.derivative(x -> potential(hnn, x), q)
    states = (
        reference=checked_array(tsit5_rollout(physical, u0, t; tol=1e-12)),
        hnn_symplectic=symplectic_rollout(dq, dp, u0, t),
        hnn_tsit5=checked_array(tsit5_rollout(learned, u0, t; tol=1e-7)),
        neural_ode=checked_array(tsit5_rollout(blackbox, u0, t, neural.params; tol=1e-7)),
    )
    drift = map(u -> energy_drift(true_energy, u), states)
    learned_drift = map(u -> energy_drift((q, p) -> hnn_energy(hnn, q, p), u),
                        (; states.hnn_symplectic, states.hnn_tsit5))
    metrics = map(states, drift) do u, d
        (; trajectory_rmse=sqrt(mean(abs2, states.reference - u)),
           max_energy_drift=maximum(d), mean_energy_drift=mean(d))
    end
    return (; t, states, drift, learned_drift, metrics)
end

struct TorqueBasis
    centers::Vector{Float64}
    width::Float64
end

function TorqueBasis(; duration=4.0, count=15)
    duration > 0 || throw(ArgumentError("duration must be positive"))
    count >= 2 || throw(ArgumentError("use at least two torque centers"))
    centers = collect(range(0.0, duration; length=count))
    return TorqueBasis(centers, 0.8 * (centers[2] - centers[1]))
end

function basis_weights(basis, t)
    weights = exp.(-0.5 .* ((t .- basis.centers) ./ basis.width).^2)
    return weights / sum(weights)
end

torque(basis, coeff, t) = dot(coeff, basis_weights(basis, t))

function control_rollout(dynamics, basis, coeff, t)
    function rhs(u, p, τ)
        dq, dp = dynamics(u...)
        return [dq, dp + torque(basis, p, τ)]
    end

    u0 = [0.0, 0.0]
    return checked_array(tsit5_rollout(rhs, u0, t, coeff;
        adaptive=false, dt=0.01, sensealg=ForwardDiffSensitivity()))
end

trapezoid(t, y) = sum(diff(t) .* (y[1:(end - 1)] .+ y[2:end])) / 2

function control_loss(hnn, basis, coeff, t)
    u = control_rollout((q, p) -> hnn_dynamics(hnn, q, p), basis, coeff, t)
    tracking = (u[1, :] .- π).^2 .+ 0.25 .* u[2, :].^2
    hold_start = last(t) - 0.6
    hold = @. (1 + tanh((t - hold_start) / 0.1)) / 2
    effort = trapezoid(t, abs2.(torque.(Ref(basis), Ref(coeff), t)))
    return 100 * tracking[end] + trapezoid(t, (0.05 .+ 20 .* hold) .* tracking) + 0.015 * effort
end

function initial_torque(hnn, basis, t)
    # A smooth, kinematic reference provides a deterministic starting guess.
    rise_time = 0.8 * last(t)
    function guess(τ)
        s = min(τ / rise_time, 1.0)
        q = π * s^3 * (10 - 15s + 6s^2)
        a = π * (60s - 180s^2 + 120s^3) / rise_time^2
        _, dp = hnn_dynamics(hnn, q, 0.0)
        return a - dp
    end
    weights = reduce(vcat, (permutedims(basis_weights(basis, τ)) for τ in t))
    return weights \ guess.(t)
end

function plan_control(hnn; t=collect(0.0:0.02:4.0), adam_iters=35, lbfgs_iters=180)
    basis = TorqueBasis(; duration=last(t))
    init = initial_torque(hnn, basis, t)
    loss(p, _) = control_loss(hnn, basis, p, t)
    fit = optimize(loss, init, Optimization.AutoZygote(); adam_iters, lbfgs_iters, lr=0.03)
    learned = control_rollout((q, p) -> hnn_dynamics(hnn, q, p), basis, fit.params, t)
    physical = control_rollout(true_dynamics, basis, fit.params, t)
    torque_values = torque.(Ref(basis), Ref(fit.params), t)
    return (; t, basis, coeff=fit.params, history=fit.history, learned, physical, torque_values)
end

function control_metrics(plan)
    metrics(u) = (; final_angle_error=abs(u[1, end] - π),
                   final_momentum=abs(u[2, end]),
                   hold_max_angle_error=maximum(abs, u[1, plan.t .>= last(plan.t) - 0.5] .- π),
                   hold_max_momentum=maximum(abs, u[2, plan.t .>= last(plan.t) - 0.5]))
    return (; learned=metrics(plan.learned), physical=metrics(plan.physical),
             control_effort=trapezoid(plan.t, abs2.(plan.torque_values)),
             initial_loss=first(plan.history), final_loss=last(plan.history))
end

end
