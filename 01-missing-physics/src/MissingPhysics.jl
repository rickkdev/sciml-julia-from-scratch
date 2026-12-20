module MissingPhysics

using ComponentArrays
using DifferentialEquations
using LinearAlgebra
using Lux
using Optimization
using OptimizationOptimJL
using OptimizationOptimisers
using Random
using SciMLSensitivity
using Statistics
using Zygote

export PendulumConfig,
       TrajectoryData,
       Dataset,
       UDEResult,
       SINDyResult,
       ModelMetrics,
       true_missing_physics,
       true_dynamics,
       incomplete_dynamics,
       generate_dataset,
       build_ude_network,
       predict_ude_trajectory,
       train_ude,
       CANDIDATE_NAMES,
       evaluate_candidates,
       build_candidate_library,
       stlsq,
       discover_missing_physics,
       symbolic_missing_physics,
       format_symbolic_equation,
       predict_symbolic_trajectory,
       evaluate_models

"""
    PendulumConfig(; g_over_L=9.81, c1=0.25, c2=0.40)

Physical parameters for the damped pendulum benchmark:

    dθ/dt = ω
    dω/dt = -(g/L) * sin(θ) - c1 * ω - c2 * ω * |ω|

The gravity term `-(g/L) * sin(θ)` is treated as known physics; the viscous
friction `-c1 * ω` and quadratic aerodynamic drag `-c2 * ω * |ω|` are treated
as unknown missing physics to be learned by the UDE and recovered by SINDy.
"""
Base.@kwdef struct PendulumConfig
    g_over_L::Float64 = 9.81
    c1::Float64 = 0.25
    c2::Float64 = 0.40
end

struct TrajectoryData
    name::String
    u0::Vector{Float64}
    t::Vector{Float64}
    u_true::Matrix{Float64}   # 2 × N
    u_noisy::Matrix{Float64}  # 2 × N
end

struct Dataset
    config::PendulumConfig
    noise_std::Float64
    train::Vector{TrajectoryData}
    long_horizon::TrajectoryData
    high_energy::TrajectoryData
end

struct UDEResult
    model::Lux.Chain
    params::ComponentArray{Float64}
    state::NamedTuple
    loss_history::Vector{Float64}
    config::PendulumConfig
end

struct SINDyResult
    names::Vector{String}
    coefficients::Vector{Float64}
    active_mask::BitVector
    expression::String
    threshold::Float64
    r2::Float64
    rmse::Float64
end

struct ModelMetrics
    train_rmse::Float64
    long_horizon_rmse::Float64
    high_energy_rmse::Float64
    residual_id_rmse::Float64
    residual_ood_rmse::Float64
end

# ---------------------------------------------------------------------------
# 1. Ground-truth and incomplete mechanistic physics
# ---------------------------------------------------------------------------

"""
    true_missing_physics(θ, ω, cfg::PendulumConfig)

The unknown damping law combining linear viscous friction and quadratic
aerodynamic drag: `-c1 * ω - c2 * ω * |ω|`.
"""
@inline function true_missing_physics(θ::Real, ω::Real, cfg::PendulumConfig)
    return -cfg.c1 * ω - cfg.c2 * ω * abs(ω)
end

function true_dynamics(u, cfg::PendulumConfig, t)
    θ, ω = u[1], u[2]
    return [ω, -cfg.g_over_L * sin(θ) + true_missing_physics(θ, ω, cfg)]
end

function incomplete_dynamics(u, cfg::PendulumConfig, t)
    θ, ω = u[1], u[2]
    return [ω, -cfg.g_over_L * sin(θ)]
end

function simulate_trajectory(
    name::String,
    u0::Vector{Float64},
    t::Vector{Float64},
    cfg::PendulumConfig,
    noise_std::Float64,
    rng::AbstractRNG,
)
    prob = ODEProblem(true_dynamics, u0, (t[1], t[end]), cfg)
    sol = solve(prob, Vern7(); saveat=t, abstol=1e-10, reltol=1e-10)
    u_true = Array(sol)
    u_noisy = u_true .+ noise_std .* randn(rng, size(u_true))
    return TrajectoryData(name, copy(u0), copy(t), u_true, u_noisy)
end

"""
    generate_dataset(; config=PendulumConfig(), noise_std=0.02, seed=42)

Generate synthetic noisy training trajectories plus two held-out evaluation
trajectories: a long-horizon rollout (`t ∈ [0, 12]`) and an unseen high-energy
initial condition (`u0 = [2.2, 3.8]`, `t ∈ [0, 10]`).
"""
function generate_dataset(;
    config::PendulumConfig = PendulumConfig(),
    noise_std::Float64 = 0.02,
    seed::Int = 42,
)
    rng = MersenneTwister(seed)
    t_train = collect(0.0:0.05:5.0)
    train_specs = [
        ("train_large_angle", [1.8, 0.0]),
        ("train_initial_kick", [0.6, 2.5]),
        ("train_reverse_swing", [-1.4, -1.8]),
    ]
    train = [
        simulate_trajectory(name, u0, t_train, config, noise_std, rng)
        for (name, u0) in train_specs
    ]

    long_horizon = simulate_trajectory(
        "test_long_horizon",
        [1.8, 0.0],
        collect(0.0:0.05:12.0),
        config,
        0.0,
        rng,
    )
    high_energy = simulate_trajectory(
        "test_high_energy",
        [2.2, 3.8],
        collect(0.0:0.05:10.0),
        config,
        0.0,
        rng,
    )
    return Dataset(config, noise_std, train, long_horizon, high_energy)
end

# ---------------------------------------------------------------------------
# 2. Universal Differential Equation (DifferentialEquations + Lux + SciMLSensitivity)
# ---------------------------------------------------------------------------

"""
    build_ude_network(; hidden_dim=16, seed=123)

Build a compact `Lux.Chain` neural network mapping `(θ, ω) -> scalar missing acceleration`,
returning `(model, params::ComponentArray{Float64}, state)`.
"""
function build_ude_network(; hidden_dim::Int = 16, seed::Int = 123)
    rng = MersenneTwister(seed)
    model = Lux.Chain(
        Lux.Dense(2, hidden_dim, tanh),
        Lux.Dense(hidden_dim, hidden_dim, tanh),
        Lux.Dense(hidden_dim, 1),
    )
    ps, st = Lux.setup(rng, model)
    params = ComponentArray(Lux.f64(ps))
    # Start with small output weights so the initial UDE stays close to known physics.
    params.layer_3.weight .*= 0.1
    params.layer_3.bias .= 0.0
    return model, params, st
end

function ude_rhs(u, p, t, model, st, g_over_L::Float64)
    θ, ω = u[1], u[2]
    nn_out, _ = model(u, p, st)
    return [ω, -g_over_L * sin(θ) + nn_out[1]]
end

"""
    predict_ude_trajectory(u0, t, model, params, st, g_over_L; sensealg=...)

Integrate the hybrid UDE from `u0` over times `t`.
"""
function predict_ude_trajectory(
    u0::Vector{Float64},
    t::Vector{Float64},
    model::Lux.Chain,
    params,
    st::NamedTuple,
    g_over_L::Float64;
    sensealg = InterpolatingAdjoint(autojacvec = ReverseDiffVJP(true)),
    abstol::Float64 = 1e-6,
    reltol::Float64 = 1e-6,
)
    rhs(u, p, τ) = ude_rhs(u, p, τ, model, st, g_over_L)
    prob = ODEProblem(rhs, u0, (t[1], t[end]), params)
    sol = solve(prob, Tsit5(); saveat=t, sensealg=sensealg, abstol=abstol, reltol=reltol)
    return Array(sol)
end

function predict_ude_trajectory(u0::Vector{Float64}, t::Vector{Float64}, ude::UDEResult; kwargs...)
    return predict_ude_trajectory(
        u0,
        t,
        ude.model,
        ude.params,
        ude.state,
        ude.config.g_over_L;
        kwargs...,
    )
end

"""
    ude_missing_physics(θ, ω, ude::UDEResult)

Evaluate the learned neural residual at state `(θ, ω)`.
"""
function ude_missing_physics(θ::Real, ω::Real, ude::UDEResult)
    y, _ = ude.model([Float64(θ), Float64(ω)], ude.params, ude.state)
    return y[1]
end

"""
    train_ude(dataset; hidden_dim=16, adam_iters=250, lbfgs_iters=150, lr=0.01, weight_decay=1e-5, seed=123, verbose=true)

Train the Universal Differential Equation on noisy trajectories using two-stage
optimization: `Adam` warm-up followed by `LBFGS` refinement, differentiating
through `Tsit5()` with `SciMLSensitivity.InterpolatingAdjoint`.
"""
function train_ude(
    dataset::Dataset;
    hidden_dim::Int = 16,
    adam_iters::Int = 250,
    lbfgs_iters::Int = 150,
    lr::Float64 = 0.01,
    weight_decay::Float64 = 1e-5,
    seed::Int = 123,
    verbose::Bool = true,
)
    model, p_init, st = build_ude_network(; hidden_dim=hidden_dim, seed=seed)
    g_over_L = dataset.config.g_over_L
    sensealg = InterpolatingAdjoint(autojacvec = ReverseDiffVJP(true))

    function loss_fn(p, _)
        total = 0.0
        for traj in dataset.train
            pred = predict_ude_trajectory(
                traj.u0,
                traj.t,
                model,
                p,
                st,
                g_over_L;
                sensealg=sensealg,
                abstol=1e-6,
                reltol=1e-6,
            )
            diff = pred .- traj.u_noisy
            total += mean(abs2, diff)
        end
        reg = weight_decay * sum(abs2, p)
        return total / length(dataset.train) + reg
    end

    loss_history = Float64[]
    cb = function (state, l)
        push!(loss_history, Float64(l))
        if verbose && (length(loss_history) == 1 || length(loss_history) % 50 == 0)
            println("  iter $(lpad(length(loss_history), 4)) | loss = $(round(l; sigdigits=5))")
        end
        return false
    end

    optf = Optimization.OptimizationFunction(loss_fn, Optimization.AutoZygote())

    if verbose
        println("Stage 1: Adam warm-up ($(adam_iters) iterations, lr=$(lr))")
    end
    prob1 = Optimization.OptimizationProblem(optf, p_init)
    res1 = Optimization.solve(
        prob1,
        OptimizationOptimisers.Adam(lr);
        callback=cb,
        maxiters=adam_iters,
    )

    p_final = res1.u
    if lbfgs_iters > 0
        if verbose
            println("Stage 2: L-BFGS refinement (up to $(lbfgs_iters) iterations)")
        end
        prob2 = Optimization.OptimizationProblem(optf, res1.u)
        res2 = Optimization.solve(
            prob2,
            OptimizationOptimJL.LBFGS();
            callback=cb,
            maxiters=lbfgs_iters,
        )
        p_final = res2.u
    end

    return UDEResult(model, ComponentArray(p_final), st, loss_history, dataset.config)
end

# ---------------------------------------------------------------------------
# 3. Sparse Symbolic Discovery (SINDy via Sequentially Thresholded Least Squares)
# ---------------------------------------------------------------------------

const CANDIDATE_NAMES = [
    "1",
    "θ",
    "ω",
    "θ^2",
    "θ*ω",
    "ω^2",
    "ω*|ω|",
    "ω^3",
    "sin(θ)",
    "cos(θ)",
]

"""
    evaluate_candidates(θ, ω)

Evaluate the 10-term symbolic candidate library at state `(θ, ω)`.
"""
function evaluate_candidates(θ::Real, ω::Real)
    return Float64[
        1.0,
        θ,
        ω,
        θ^2,
        θ * ω,
        ω^2,
        ω * abs(ω),
        ω^3,
        sin(θ),
        cos(θ),
    ]
end

"""
    build_candidate_library(states::AbstractMatrix)

Given a `2 × N` matrix of states `[θ; ω]`, build the `N × M` SINDy feature
matrix `Θ` where each row is `evaluate_candidates(θ_i, ω_i)`.
"""
function build_candidate_library(states::AbstractMatrix{<:Real})
    @assert size(states, 1) == 2 "states must be a 2 × N matrix of [θ; ω]"
    n = size(states, 2)
    m = length(CANDIDATE_NAMES)
    Θ = Matrix{Float64}(undef, n, m)
    for i in 1:n
        row = evaluate_candidates(states[1, i], states[2, i])
        @assert length(row) == m "evaluate_candidates length ($(length(row))) must match CANDIDATE_NAMES ($m)"
        Θ[i, :] = row
    end
    return Θ
end

"""
    stlsq(Θ, y; threshold=0.05, max_iter=20)

Sequentially Thresholded Least Squares (STLSQ) for SINDy.

Columns are temporarily L2-normalized before thresholding so the sparsity
threshold `λ` acts fairly across features with different magnitudes, then
unnormalized coefficients are refit on the active support.
"""
function stlsq(
    Θ::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    threshold::Float64 = 0.05,
    max_iter::Int = 20,
)
    n, m = size(Θ)
    @assert length(y) == n "length(y) must match rows of Θ"

    col_norms = [max(norm(@view Θ[:, j]), 1e-12) for j in 1:m]
    Θ_norm = Θ ./ col_norms'
    y_norm_scale = max(norm(y), 1e-12)
    y_scaled = y ./ y_norm_scale

    active = trues(m)
    ξ_scaled = zeros(Float64, m)

    for _ in 1:max_iter
        if !any(active)
            break
        end
        ξ_scaled .= 0.0
        ξ_scaled[active] = Θ_norm[:, active] \ y_scaled
        new_active = abs.(ξ_scaled) .>= threshold
        if new_active == active
            break
        end
        active = new_active
    end

    ξ = zeros(Float64, m)
    if any(active)
        ξ[active] = Θ[:, active] \ y
    end
    return ξ, active
end

"""
    format_symbolic_equation(names, coeffs; digits=4)

Format a sparse coefficient vector as a readable equation string.
"""
function format_symbolic_equation(
    names::AbstractVector{<:AbstractString},
    coeffs::AbstractVector{<:Real};
    digits::Int = 4,
)
    terms = String[]
    for (name, c) in zip(names, coeffs)
        if abs(c) == 0.0
            continue
        end
        mag = round(abs(c); digits=digits)
        term_str = name == "1" ? "$(mag)" : "$(mag)*$(name)"
        if isempty(terms)
            push!(terms, c < 0 ? "-$(term_str)" : term_str)
        else
            push!(terms, c < 0 ? " - $(term_str)" : " + $(term_str)")
        end
    end
    return isempty(terms) ? "0" : join(terms)
end

"""
    discover_missing_physics(ude::UDEResult, dataset::Dataset; thresholds=...)

Distill the trained Lux neural residual into a sparse symbolic equation using
STLSQ evaluated on the UDE's denoised training trajectories. Selects the best
threshold via a BIC-style sparsity/fit criterion.
"""
function discover_missing_physics(
    ude::UDEResult,
    dataset::Dataset;
    thresholds::AbstractVector{Float64} = [0.01, 0.02, 0.04, 0.06, 0.08, 0.12, 0.18],
)
    # Sample denoised states along the UDE's own trajectories on the training window.
    state_blocks = Matrix{Float64}[]
    for traj in dataset.train
        t_dense = collect(range(traj.t[1], traj.t[end]; length=201))
        pred = predict_ude_trajectory(traj.u0, t_dense, ude; abstol=1e-8, reltol=1e-8)
        push!(state_blocks, pred)
    end
    states = hcat(state_blocks...)
    y_nn = [ude_missing_physics(states[1, i], states[2, i], ude) for i in 1:size(states, 2)]

    Θ = build_candidate_library(states)
    n = length(y_nn)
    y_var = sum(abs2, y_nn .- mean(y_nn))

    best_score = Inf
    best_result = nothing

    for λ in thresholds
        ξ, active = stlsq(Θ, y_nn; threshold=λ)
        k = count(active)
        if k == 0
            continue
        end
        pred = Θ * ξ
        rss = sum(abs2, pred .- y_nn)
        mse = rss / n
        rmse = sqrt(mse)
        rel_mse = rss / max(y_var, 1e-12)
        r2 = 1.0 - rel_mse
        # Scale- and sampling-density-invariant parsimony criterion:
        # each additional symbolic term must meaningfully reduce relative MSE.
        score = log(max(rel_mse, 1e-12)) + 0.35 * k
        if score < best_score
            best_score = score
            expr = format_symbolic_equation(CANDIDATE_NAMES, ξ)
            best_result = SINDyResult(copy(CANDIDATE_NAMES), ξ, active, expr, λ, r2, rmse)
        end
    end

    @assert best_result !== nothing "SINDy failed to select any active terms"
    return best_result
end

"""
    symbolic_missing_physics(θ, ω, sindy::SINDyResult)

Evaluate the SINDy-recovered symbolic equation at `(θ, ω)`.
"""
function symbolic_missing_physics(θ::Real, ω::Real, sindy::SINDyResult)
    return dot(evaluate_candidates(θ, ω), sindy.coefficients)
end

function predict_symbolic_trajectory(
    u0::Vector{Float64},
    t::Vector{Float64},
    sindy::SINDyResult,
    cfg::PendulumConfig,
)
    function rhs(u, _, _)
        θ, ω = u[1], u[2]
        return [ω, -cfg.g_over_L * sin(θ) + symbolic_missing_physics(θ, ω, sindy)]
    end
    prob = ODEProblem(rhs, u0, (t[1], t[end]))
    sol = solve(prob, Vern7(); saveat=t, abstol=1e-9, reltol=1e-9)
    return Array(sol)
end

function predict_incomplete_trajectory(
    u0::Vector{Float64},
    t::Vector{Float64},
    cfg::PendulumConfig,
)
    prob = ODEProblem(incomplete_dynamics, u0, (t[1], t[end]), cfg)
    sol = solve(prob, Vern7(); saveat=t, abstol=1e-9, reltol=1e-9)
    return Array(sol)
end

# ---------------------------------------------------------------------------
# 4. Evaluation and model comparison
# ---------------------------------------------------------------------------

trajectory_rmse(pred::AbstractMatrix, truth::AbstractMatrix) = sqrt(mean(abs2, pred .- truth))

"""
    evaluate_models(dataset, ude, sindy)

Compare Incomplete Physics, Trained UDE, and SINDy Symbolic ODE across:
- training trajectories (against clean ground truth)
- long-horizon extrapolation strictly on the held-out segment (`t > t_train_end`, i.e. `t ∈ (5, 12]`)
- unseen high-energy initial condition (`u0 = [2.2, 3.8]`)
- in-distribution (`|ω| ≤ 3.5`) and out-of-distribution (`3.5 < |ω| ≤ 6.5`) missing-term error
"""
function evaluate_models(dataset::Dataset, ude::UDEResult, sindy::SINDyResult)
    cfg = dataset.config
    t_train_end = maximum(tr.t[end] for tr in dataset.train)
    lh_extrap_mask = dataset.long_horizon.t .> t_train_end
    @assert any(lh_extrap_mask) "long_horizon trajectory must extend past training window"

    ω_id = collect(range(-3.5, 3.5; length=141))
    ω_ood = vcat(collect(range(-6.5, -3.6; length=60)), collect(range(3.6, 6.5; length=60)))
    truth_id = [true_missing_physics(0.5, ω, cfg) for ω in ω_id]
    truth_ood = [true_missing_physics(0.5, ω, cfg) for ω in ω_ood]

    # 1. Incomplete physics
    inc_train = mean(
        trajectory_rmse(predict_incomplete_trajectory(tr.u0, tr.t, cfg), tr.u_true)
        for tr in dataset.train
    )
    inc_lh_pred = predict_incomplete_trajectory(dataset.long_horizon.u0, dataset.long_horizon.t, cfg)
    inc_long = trajectory_rmse(
        inc_lh_pred[:, lh_extrap_mask],
        dataset.long_horizon.u_true[:, lh_extrap_mask],
    )
    inc_high = trajectory_rmse(
        predict_incomplete_trajectory(dataset.high_energy.u0, dataset.high_energy.t, cfg),
        dataset.high_energy.u_true,
    )
    inc_res_id = sqrt(mean(abs2, truth_id))
    inc_res_ood = sqrt(mean(abs2, truth_ood))

    # 2. Trained UDE
    ude_train = mean(
        trajectory_rmse(predict_ude_trajectory(tr.u0, tr.t, ude; abstol=1e-8, reltol=1e-8), tr.u_true)
        for tr in dataset.train
    )
    ude_lh_pred = predict_ude_trajectory(dataset.long_horizon.u0, dataset.long_horizon.t, ude; abstol=1e-8, reltol=1e-8)
    ude_long = trajectory_rmse(
        ude_lh_pred[:, lh_extrap_mask],
        dataset.long_horizon.u_true[:, lh_extrap_mask],
    )
    ude_high = trajectory_rmse(
        predict_ude_trajectory(dataset.high_energy.u0, dataset.high_energy.t, ude; abstol=1e-8, reltol=1e-8),
        dataset.high_energy.u_true,
    )
    ude_res_id = sqrt(mean(abs2, [ude_missing_physics(0.5, ω, ude) for ω in ω_id] .- truth_id))
    ude_res_ood = sqrt(mean(abs2, [ude_missing_physics(0.5, ω, ude) for ω in ω_ood] .- truth_ood))

    # 3. SINDy symbolic ODE
    sindy_train = mean(
        trajectory_rmse(predict_symbolic_trajectory(tr.u0, tr.t, sindy, cfg), tr.u_true)
        for tr in dataset.train
    )
    sindy_lh_pred = predict_symbolic_trajectory(dataset.long_horizon.u0, dataset.long_horizon.t, sindy, cfg)
    sindy_long = trajectory_rmse(
        sindy_lh_pred[:, lh_extrap_mask],
        dataset.long_horizon.u_true[:, lh_extrap_mask],
    )
    sindy_high = trajectory_rmse(
        predict_symbolic_trajectory(dataset.high_energy.u0, dataset.high_energy.t, sindy, cfg),
        dataset.high_energy.u_true,
    )
    sindy_res_id = sqrt(mean(abs2, [symbolic_missing_physics(0.5, ω, sindy) for ω in ω_id] .- truth_id))
    sindy_res_ood = sqrt(mean(abs2, [symbolic_missing_physics(0.5, ω, sindy) for ω in ω_ood] .- truth_ood))

    return (
        incomplete = ModelMetrics(inc_train, inc_long, inc_high, inc_res_id, inc_res_ood),
        ude = ModelMetrics(ude_train, ude_long, ude_high, ude_res_id, ude_res_ood),
        sindy = ModelMetrics(sindy_train, sindy_long, sindy_high, sindy_res_id, sindy_res_ood),
    )
end

end # module MissingPhysics
