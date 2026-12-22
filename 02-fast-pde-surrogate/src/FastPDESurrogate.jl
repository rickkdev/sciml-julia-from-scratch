module FastPDESurrogate

using ComponentArrays
using DifferentialEquations
using DomainSets
using LinearAlgebra
using Lux
using ModelingToolkit
using NeuralPDE
using Optimization
using OptimizationOptimJL
using OptimizationOptimisers
using Random
using Statistics
using Zygote

export BurgersConfig,
       PINNResult,
       DataSurrogateResult,
       ViscosityMetrics,
       SpeedupBenchmark,
       initial_condition,
       solve_burgers_cole_hopf,
       solve_burgers_mol,
       build_mlp,
       train_pinn,
       generate_sparse_snapshots,
       train_data_surrogate,
       predict_points,
       predict_field,
       predict_sweep,
       compute_pde_residual,
       evaluate_surrogate,
       benchmark_speedup

"""
    BurgersConfig(; ν_min=0.03, ν_max=0.15, t_max=1.0, x_min=-1.0, x_max=1.0)

Domain and viscosity range for the parametric 1D viscous Burgers' PDE:

    ∂u/∂t + u ∂u/∂x = ν ∂²u/∂x²
    u(0, x; ν)      = -sin(πx)
    u(t, -1; ν)     = u(t, 1; ν) = 0

Varying `ν ∈ [ν_min, ν_max]` spans sharp shock-like steepening at low viscosity
(`ν = 0.03`) to smooth diffusive decay at high viscosity (`ν = 0.15`).
"""
Base.@kwdef struct BurgersConfig
    ν_min::Float64 = 0.03
    ν_max::Float64 = 0.15
    t_max::Float64 = 1.0
    x_min::Float64 = -1.0
    x_max::Float64 = 1.0
end

struct PINNResult
    chain::Lux.Chain
    predict_fn::Function
    params::Vector{Float64}
    lux_params_f32::ComponentArray{Float32}
    lux_state::NamedTuple
    loss_history::Vector{Float64}
    adam_steps::Int
    config::BurgersConfig
end

struct DataSurrogateResult
    model::Lux.Chain
    params::ComponentArray{Float64}
    state::NamedTuple
    loss_history::Vector{Float64}
    adam_steps::Int
    train_viscosities::Vector{Float64}
    num_points::Int
    config::BurgersConfig
end

struct ViscosityMetrics
    ν::Float64
    rel_l2::Float64
    rmse::Float64
    max_err::Float64
    ic_rmse::Float64
    bc_rmse::Float64
    pde_residual_rms::Float64
end

struct SpeedupBenchmark
    mol_slice_ms::Float64
    mol_single_ms::Float64
    pinn_slice_ms::Float64
    slice_speedup::Float64
    pinn_field_ms::Float64
    field_speedup::Float64
    sweep_size::Int
    mol_sweep_ms::Float64
    pinn_sweep_ms::Float64
    sweep_speedup::Float64
    grid_points::Int
end

# ---------------------------------------------------------------------------
# 1. Exact Cole-Hopf solution & Reference Method-of-Lines PDE solver
# ---------------------------------------------------------------------------

"""
    initial_condition(x)

Initial velocity profile `u(0, x) = -sin(πx)` on `x ∈ [-1, 1]`.
"""
@inline initial_condition(x::Real) = -sin(pi * x)

"""
    solve_burgers_cole_hopf(ν, x, t; n_modes=80, n_quad=512)

Exact analytical solution to the 1D viscous Burgers' equation on `[-1, 1]` with
`u(0, x) = -sin(πx)` and `u(t, ±1) = 0`, computed via the Cole-Hopf
transformation:

    u(t, x) = -2ν ∂ₓφ(t, x) / φ(t, x)

where `φ(t, x)` solves the linear heat equation `φ_t = ν φ_xx` with Neumann
boundary conditions `φ_x(t, ±1) = 0` and `φ(0, x) = exp(-cos(πx) / (2πν))`.
Returns a `length(x) × length(t)` matrix.
"""
function solve_burgers_cole_hopf(
    ν::Float64,
    x::AbstractVector{<:Real},
    t::AbstractVector{<:Real};
    n_modes::Int = 100,
    n_quad::Int = 512,
)
    # Periodic trapezoidal quadrature on [0, 1] (integrand is even and 2-periodic)
    s = collect(range(0.0, 1.0; length = n_quad + 1))
    w = fill(1.0 / n_quad, n_quad + 1)
    w[1] *= 0.5
    w[end] *= 0.5

    # Shift exponent by its maximum so exp() stays bounded in (0, 1] for all ν > 0
    exponent = -cos.(pi .* s) ./ (2.0 * pi * ν)
    ψ = exp.(exponent .- maximum(exponent))

    a0 = sum(w .* ψ)
    ak = Vector{Float64}(undef, n_modes)
    for k in 1:n_modes
        ak[k] = 2.0 * sum(w .* ψ .* cos.(k * pi .* s))
    end

    nx = length(x)
    nt = length(t)
    U = Matrix{Float64}(undef, nx, nt)
    cos_kx = [cos(k * pi * xi) for xi in x, k in 1:n_modes]
    sin_kx = [sin(k * pi * xi) for xi in x, k in 1:n_modes]
    k_pi = [k * pi for k in 1:n_modes]

    for (j, tj) in enumerate(t)
        decay = [ak[k] * exp(-ν * (k * pi)^2 * tj) for k in 1:n_modes]
        for i in 1:nx
            φ = a0
            φx = 0.0
            @inbounds for k in 1:n_modes
                d = decay[k]
                φ += d * cos_kx[i, k]
                φx -= k_pi[k] * d * sin_kx[i, k]
            end
            U[i, j] = -2.0 * ν * φx / φ
        end
    end
    return U
end

"""
    solve_burgers_mol(ν; nx=201, t_eval=collect(range(0.0, 1.0; length=51)), abstol=1e-8, reltol=1e-8)

Reference numerical PDE simulator for 1D viscous Burgers' equation using the
Method of Lines: second-order conservative central differences in space on a
uniform grid of `nx` nodes integrated in time with `DifferentialEquations.jl`'s
stiff `Rodas5P()` solver.

Returns `(x, t_eval, U)` where `U` has shape `(nx, length(t_eval))`.
"""
function solve_burgers_mol(
    ν::Float64;
    nx::Int = 201,
    t_eval::AbstractVector{Float64} = collect(range(0.0, 1.0; length = 51)),
    abstol::Float64 = 1e-8,
    reltol::Float64 = 1e-8,
)
    @assert nx >= 11 "nx must be at least 11"
    x = collect(range(-1.0, 1.0; length = nx))
    dx = x[2] - x[1]
    inv_4dx = 0.25 / dx
    ν_inv_dx2 = ν / (dx * dx)

    u0 = initial_condition.(x[2:end-1])
    n_int = length(u0)

    function rhs!(du, u, _, _)
        @inbounds for i in 1:n_int
            u_l = i == 1 ? 0.0 : u[i - 1]
            u_c = u[i]
            u_r = i == n_int ? 0.0 : u[i + 1]
            # Conservative flux form: -∂(u²/2)/∂x + ν ∂²u/∂x²
            du[i] = -(u_r * u_r - u_l * u_l) * inv_4dx + ν_inv_dx2 * (u_r - 2.0 * u_c + u_l)
        end
        return nothing
    end

    prob = ODEProblem(rhs!, u0, (0.0, t_eval[end]))
    sol = solve(prob, Rodas5P(); saveat = t_eval, abstol = abstol, reltol = reltol)

    U = zeros(Float64, nx, length(t_eval))
    for (j, uj) in enumerate(sol.u)
        U[2:end-1, j] .= uj
    end
    return x, collect(Float64, t_eval), U
end

# ---------------------------------------------------------------------------
# 2. Parametric Physics-Informed Neural Network (NeuralPDE + ModelingToolkit + Lux)
# ---------------------------------------------------------------------------

"""
    build_mlp(; hidden_dim=32, depth=3)

Build a smooth `Lux.Chain` mapping `(t, x, ν) -> u` with `tanh` activations
(infinitely differentiable, suitable for second-order PDE derivatives).
"""
function build_mlp(; hidden_dim::Int = 32, depth::Int = 3)
    @assert depth >= 1 "depth must be at least 1"
    layers = Any[Lux.Dense(3, hidden_dim, tanh)]
    for _ in 2:depth
        push!(layers, Lux.Dense(hidden_dim, hidden_dim, tanh))
    end
    push!(layers, Lux.Dense(hidden_dim, 1))
    return Lux.Chain(layers...)
end

"""
    train_pinn(cfg; hidden_dim=32, depth=3, dt=0.05, dx=0.05, dν=0.03,
               adam_iters=400, lbfgs_iters=1000, lr=0.01, seed=42, verbose=true)

Train a parametric Physics-Informed Neural Network `u_θ(t, x, ν)` for the 1D
viscous Burgers' equation across `ν ∈ [cfg.ν_min, cfg.ν_max]` using
`ModelingToolkit.PDESystem`, `NeuralPDE.PhysicsInformedNN`, and two-stage
`Adam -> L-BFGS` optimization via `Optimization.jl`.

Zero simulation data is used during training: the network learns solely from
the governing PDE residual, initial condition, and Dirichlet boundary conditions.
"""
function train_pinn(
    cfg::BurgersConfig = BurgersConfig();
    hidden_dim::Int = 32,
    depth::Int = 3,
    dt::Float64 = 0.05,
    dx::Float64 = 0.05,
    dν::Float64 = 0.03,
    adam_iters::Int = 400,
    lbfgs_iters::Int = 1000,
    lr::Float64 = 0.01,
    seed::Int = 42,
    verbose::Bool = true,
)
    @parameters t x ν
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x, ν)) + u(t, x, ν) * Dx(u(t, x, ν)) ~ ν * Dxx(u(t, x, ν))
    bcs = [
        u(0.0, x, ν) ~ -sin(pi * x),
        u(t, cfg.x_min, ν) ~ 0.0,
        u(t, cfg.x_max, ν) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, cfg.t_max),
        x ∈ Interval(cfg.x_min, cfg.x_max),
        ν ∈ Interval(cfg.ν_min, cfg.ν_max),
    ]

    @named pde_system = PDESystem(eq, bcs, domains, [t, x, ν], [u(t, x, ν)])
    chain = build_mlp(; hidden_dim = hidden_dim, depth = depth)
    discretization = PhysicsInformedNN(
        chain,
        GridTraining([dt, dx, dν]);
        rng = MersenneTwister(seed),
    )
    prob = discretize(pde_system, discretization)

    loss_history = Float64[]
    cb = function (_, l)
        push!(loss_history, Float64(l))
        if verbose && (length(loss_history) == 1 || length(loss_history) % 200 == 0)
            println("  step $(lpad(length(loss_history), 4)) | loss = $(round(l; sigdigits=5))")
        end
        return false
    end

    if verbose
        println("Stage 1: Adam warm-up ($(adam_iters) iterations, lr=$(lr))")
    end
    res1 = Optimization.solve(
        prob,
        OptimizationOptimisers.Adam(lr);
        callback = cb,
        maxiters = adam_iters,
    )
    adam_steps = length(loss_history)

    res_final = res1
    if lbfgs_iters > 0
        if verbose
            println("Stage 2: L-BFGS refinement (up to $(lbfgs_iters) iterations)")
        end
        prob2 = remake(prob; u0 = res1.original_sol.u)
        res_final = Optimization.solve(
            prob2,
            OptimizationOptimJL.LBFGS();
            callback = cb,
            maxiters = lbfgs_iters,
        )
    end

    pred_fn = first(values(res_final.interp))
    params_vec = collect(Float64, res_final.original_sol.u)
    ps_template, st = Lux.setup(MersenneTwister(seed), chain)
    axes_p = getaxes(ComponentArray(Lux.f64(ps_template)))
    ps_f64 = ComponentArray(params_vec, axes_p)
    ps_f32 = ComponentArray(Float32.(params_vec), axes_p)
    probe = [0.5, -0.25, 0.5 * (cfg.ν_min + cfg.ν_max)]
    y_ref = Float64(pred_fn(probe))
    y_lux = Float64(chain(probe, ps_f64, st)[1][1])
    @assert abs(y_ref - y_lux) < 1e-10 "Lux parameter unpacking mismatch: |$(y_ref) - $(y_lux)|"

    return PINNResult(
        chain,
        pred_fn,
        params_vec,
        ps_f32,
        st,
        loss_history,
        adam_steps,
        cfg,
    )
end

# ---------------------------------------------------------------------------
# 3. Data-Only Neural Surrogate Baseline (Lux + Optimization, no PDE residual)
# ---------------------------------------------------------------------------

"""
    generate_sparse_snapshots(cfg; train_νs=[0.03, 0.09, 0.15], n_t=5, n_x=21, mol_nx=201)

Generate a sparse supervised dataset `(X, y)` from the reference MOL solver at
a handful of viscosities, time slices, and spatial sensors — mimicking a
purely data-driven surrogate when PDE solves are expensive.
"""
function generate_sparse_snapshots(
    cfg::BurgersConfig = BurgersConfig();
    train_νs::Vector{Float64} = [0.03, 0.09, 0.15],
    n_t::Int = 5,
    n_x::Int = 21,
    mol_nx::Int = 201,
)
    t_snap = collect(range(0.0, cfg.t_max; length = n_t))
    x_idx = round.(Int, range(1, mol_nx; length = n_x))

    n_total = length(train_νs) * n_t * n_x
    X = Matrix{Float64}(undef, 3, n_total)
    y = Matrix{Float64}(undef, 1, n_total)

    col = 1
    for ν_val in train_νs
        x_mol, _, U_mol = solve_burgers_mol(ν_val; nx = mol_nx, t_eval = t_snap)
        for (j, tj) in enumerate(t_snap)
            for xi_idx in x_idx
                X[1, col] = tj
                X[2, col] = x_mol[xi_idx]
                X[3, col] = ν_val
                y[1, col] = U_mol[xi_idx, j]
                col += 1
            end
        end
    end
    return X, y, train_νs
end

"""
    train_data_surrogate(cfg; train_νs=[0.03, 0.09, 0.15], n_t=5, n_x=21,
                         hidden_dim=32, depth=3, adam_iters=400, lbfgs_iters=400,
                         lr=0.01, weight_decay=1e-6, seed=42, verbose=true)

Train a purely data-driven `Lux.jl` MLP with the same architecture and
`Adam -> L-BFGS` optimizer as the PINN, using only sparse supervised snapshots
and no governing PDE residual loss.
"""
function train_data_surrogate(
    cfg::BurgersConfig = BurgersConfig();
    train_νs::Vector{Float64} = [0.03, 0.09, 0.15],
    n_t::Int = 5,
    n_x::Int = 21,
    hidden_dim::Int = 32,
    depth::Int = 3,
    adam_iters::Int = 400,
    lbfgs_iters::Int = 400,
    lr::Float64 = 0.01,
    weight_decay::Float64 = 1e-6,
    seed::Int = 42,
    verbose::Bool = true,
)
    X, y, νs = generate_sparse_snapshots(cfg; train_νs = train_νs, n_t = n_t, n_x = n_x)
    model = build_mlp(; hidden_dim = hidden_dim, depth = depth)
    rng = MersenneTwister(seed)
    ps, st = Lux.setup(rng, model)
    p_init = ComponentArray(Lux.f64(ps))

    function loss_fn(p, _)
        pred, _ = model(X, p, st)
        return mean(abs2, pred .- y) + weight_decay * mean(abs2, p)
    end

    loss_history = Float64[]
    cb = function (_, l)
        push!(loss_history, Float64(l))
        if verbose && (length(loss_history) == 1 || length(loss_history) % 200 == 0)
            println("  step $(lpad(length(loss_history), 4)) | loss = $(round(l; sigdigits=5))")
        end
        return false
    end

    optf = Optimization.OptimizationFunction(loss_fn, Optimization.AutoZygote())
    res1 = Optimization.solve(
        Optimization.OptimizationProblem(optf, p_init),
        OptimizationOptimisers.Adam(lr);
        callback = cb,
        maxiters = adam_iters,
    )
    adam_steps = length(loss_history)

    p_final = res1.u
    if lbfgs_iters > 0
        res2 = Optimization.solve(
            Optimization.OptimizationProblem(optf, res1.u),
            OptimizationOptimJL.LBFGS();
            callback = cb,
            maxiters = lbfgs_iters,
        )
        p_final = res2.u
    end

    return DataSurrogateResult(
        model,
        ComponentArray(p_final),
        st,
        loss_history,
        adam_steps,
        νs,
        size(X, 2),
        cfg,
    )
end

# ---------------------------------------------------------------------------
# 4. Unified prediction, PDE residual compliance, evaluation & speedup benchmark
# ---------------------------------------------------------------------------

"""
    predict_points(surrogate, pts::AbstractMatrix{Float64})

Evaluate either a `PINNResult` or `DataSurrogateResult` on a `3 × N` matrix of
query points `[t; x; ν]`, returning a length-`N` vector of predictions.
"""
function predict_points(pinn::PINNResult, pts::AbstractMatrix{Float64})
    out = pinn.predict_fn(pts)
    return vec(Float64.(out))
end

function predict_points(data_model::DataSurrogateResult, pts::AbstractMatrix{Float64})
    out, _ = data_model.model(pts, data_model.params, data_model.state)
    return vec(Float64.(out))
end

function build_query_matrix(x::AbstractVector{Float64}, t::AbstractVector{Float64}, ν::Float64)
    nx = length(x)
    nt = length(t)
    pts = Matrix{Float64}(undef, 3, nx * nt)
    col = 1
    @inbounds for tj in t
        for xi in x
            pts[1, col] = tj
            pts[2, col] = xi
            pts[3, col] = ν
            col += 1
        end
    end
    return pts
end

function build_query_matrix_f32(
    x::AbstractVector{<:Real},
    t::AbstractVector{<:Real},
    ν::Real,
)
    nx = length(x)
    nt = length(t)
    pts = Matrix{Float32}(undef, 3, nx * nt)
    ν32 = Float32(ν)
    col = 1
    @inbounds for tj in t
        t32 = Float32(tj)
        for xi in x
            pts[1, col] = t32
            pts[2, col] = Float32(xi)
            pts[3, col] = ν32
            col += 1
        end
    end
    return pts
end

"""
    predict_field(surrogate, x, t, ν)

Predict the full space-time velocity field `U[i, j] ≈ u(t[j], x[i]; ν)` in a
single batched forward pass. For `PINNResult`, uses the direct `Lux.jl` Float32
inference path for millisecond CPU evaluation. Returns an `length(x) × length(t)`
matrix.
"""
function predict_field(
    pinn::PINNResult,
    x::AbstractVector{Float64},
    t::AbstractVector{Float64},
    ν::Float64,
)
    pts = build_query_matrix_f32(x, t, ν)
    out, _ = pinn.chain(pts, pinn.lux_params_f32, pinn.lux_state)
    return reshape(Float64.(vec(out)), length(x), length(t))
end

function predict_field(
    data_model::DataSurrogateResult,
    x::AbstractVector{Float64},
    t::AbstractVector{Float64},
    ν::Float64,
)
    pts = build_query_matrix(x, t, ν)
    vals = predict_points(data_model, pts)
    return reshape(vals, length(x), length(t))
end

"""
    predict_sweep(pinn, x, t, νs)

Predict the full space-time velocity field across a batch of viscosities `νs`
in a single vectorized `Lux.jl` Float32 forward pass. Returns an
`length(x) × length(t) × length(νs)` array.
"""
function predict_sweep(
    pinn::PINNResult,
    x::AbstractVector{Float64},
    t::AbstractVector{Float64},
    νs::AbstractVector{Float64},
)
    nx = length(x)
    nt = length(t)
    nν = length(νs)
    pts = Matrix{Float32}(undef, 3, nx * nt * nν)
    col = 1
    @inbounds for ν_val in νs
        ν32 = Float32(ν_val)
        for tj in t
            t32 = Float32(tj)
            for xi in x
                pts[1, col] = t32
                pts[2, col] = Float32(xi)
                pts[3, col] = ν32
                col += 1
            end
        end
    end
    out, _ = pinn.chain(pts, pinn.lux_params_f32, pinn.lux_state)
    return reshape(Float64.(vec(out)), nx, nt, nν)
end

"""
    compute_pde_residual(surrogate, x_int, t_int, ν; h_t=1e-4, h_x=1e-3)

Evaluate the governing Burgers' PDE residual

    r(t, x; ν) = ∂u/∂t + u ∂u/∂x - ν ∂²u/∂x²

across interior points `(x_int, t_int)` using second-order central differences
of the smooth surrogate network. Returns a `length(x_int) × length(t_int)` matrix.
"""
function compute_pde_residual(
    surrogate::Union{PINNResult, DataSurrogateResult},
    x_int::AbstractVector{Float64},
    t_int::AbstractVector{Float64},
    ν::Float64;
    h_t::Float64 = 1e-4,
    h_x::Float64 = 1e-3,
)
    pts0 = build_query_matrix(x_int, t_int, ν)
    pts_tp = copy(pts0); pts_tp[1, :] .+= h_t
    pts_tm = copy(pts0); pts_tm[1, :] .-= h_t
    pts_xp = copy(pts0); pts_xp[2, :] .+= h_x
    pts_xm = copy(pts0); pts_xm[2, :] .-= h_x

    u0 = predict_points(surrogate, pts0)
    u_tp = predict_points(surrogate, pts_tp)
    u_tm = predict_points(surrogate, pts_tm)
    u_xp = predict_points(surrogate, pts_xp)
    u_xm = predict_points(surrogate, pts_xm)

    ut = (u_tp .- u_tm) ./ (2.0 * h_t)
    ux = (u_xp .- u_xm) ./ (2.0 * h_x)
    uxx = (u_xp .- 2.0 .* u0 .+ u_xm) ./ (h_x * h_x)

    res = ut .+ u0 .* ux .- ν .* uxx
    return reshape(res, length(x_int), length(t_int))
end

"""
    evaluate_surrogate(surrogate, νs; nx=101, nt=51, mol_nx=201)

Evaluate a trained surrogate against the fine-grid reference MOL solver across
a list of viscosities `νs`. Reports relative L2 error, RMSE, max absolute error,
initial/boundary condition RMSE, and interior PDE residual RMS.
"""
function evaluate_surrogate(
    surrogate::Union{PINNResult, DataSurrogateResult},
    νs::AbstractVector{Float64};
    nx::Int = 101,
    nt::Int = 51,
    mol_nx::Int = 201,
)
    @assert (mol_nx - 1) % (nx - 1) == 0 "mol_nx - 1 must be a multiple of nx - 1 for exact grid alignment"
    stride = div(mol_nx - 1, nx - 1)
    t_eval = collect(range(0.0, surrogate.config.t_max; length = nt))
    x_res = collect(range(-0.9, 0.9; length = 37))
    t_res = collect(range(0.05, surrogate.config.t_max - 0.05; length = 19))

    results = ViscosityMetrics[]
    for ν_val in νs
        x_mol, _, U_mol = solve_burgers_mol(ν_val; nx = mol_nx, t_eval = t_eval)
        x_eval = x_mol[1:stride:end]
        U_ref = U_mol[1:stride:end, :]
        U_pred = predict_field(surrogate, x_eval, t_eval, ν_val)

        diff = U_pred .- U_ref
        rel_l2 = norm(diff) / norm(U_ref)
        rmse = sqrt(mean(abs2, diff))
        max_err = maximum(abs, diff)
        ic_rmse = sqrt(mean(abs2, U_pred[:, 1] .- initial_condition.(x_eval)))
        bc_rmse = sqrt(0.5 * (mean(abs2, U_pred[1, :]) + mean(abs2, U_pred[end, :])))
        R = compute_pde_residual(surrogate, x_res, t_res, ν_val)
        res_rms = sqrt(mean(abs2, R))

        push!(results, ViscosityMetrics(ν_val, rel_l2, rmse, max_err, ic_rmse, bc_rmse, res_rms))
    end
    return results
end

"""
    benchmark_speedup(pinn, cfg; nx=101, nt=51, mol_nx=201, n_trials=15, sweep_size=50)

Measure single-solve median runtime (both random-access single time-slice and
full space-time field) and batched parameter-sweep wall-clock time for the
reference `DifferentialEquations.jl` MOL PDE solver vs. the trained
`NeuralPDE.jl` PINN surrogate on CPU.
"""
function benchmark_speedup(
    pinn::PINNResult,
    cfg::BurgersConfig = pinn.config;
    nx::Int = 101,
    nt::Int = 51,
    mol_nx::Int = 201,
    n_trials::Int = 15,
    sweep_size::Int = 50,
)
    x_eval = collect(range(cfg.x_min, cfg.x_max; length = nx))
    t_eval = collect(range(0.0, cfg.t_max; length = nt))
    t_slice = [0.6 * cfg.t_max]
    ν_mid = 0.5 * (cfg.ν_min + cfg.ν_max)
    sweep_νs = collect(range(cfg.ν_min, cfg.ν_max; length = sweep_size))

    # Warm-up all paths so JIT compilation is excluded
    solve_burgers_mol(ν_mid; nx = mol_nx, t_eval = t_slice)
    solve_burgers_mol(ν_mid; nx = mol_nx, t_eval = t_eval)
    predict_field(pinn, x_eval, t_slice, ν_mid)
    predict_field(pinn, x_eval, t_eval, ν_mid)
    predict_sweep(pinn, x_eval, t_eval, sweep_νs)

    mol_slice_times = Vector{Float64}(undef, n_trials)
    for k in 1:n_trials
        t0 = time_ns()
        solve_burgers_mol(ν_mid; nx = mol_nx, t_eval = t_slice)
        mol_slice_times[k] = (time_ns() - t0) / 1e6
    end

    mol_times = Vector{Float64}(undef, n_trials)
    for k in 1:n_trials
        t0 = time_ns()
        solve_burgers_mol(ν_mid; nx = mol_nx, t_eval = t_eval)
        mol_times[k] = (time_ns() - t0) / 1e6
    end

    slice_times = Vector{Float64}(undef, n_trials)
    for k in 1:n_trials
        t0 = time_ns()
        predict_field(pinn, x_eval, t_slice, ν_mid)
        slice_times[k] = (time_ns() - t0) / 1e6
    end

    field_times = Vector{Float64}(undef, n_trials)
    for k in 1:n_trials
        t0 = time_ns()
        predict_field(pinn, x_eval, t_eval, ν_mid)
        field_times[k] = (time_ns() - t0) / 1e6
    end

    mol_slice_ms = median(mol_slice_times)
    mol_single_ms = median(mol_times)
    pinn_slice_ms = median(slice_times)
    pinn_field_ms = median(field_times)

    # Real parameter sweep across `sweep_size` viscosities
    t0 = time_ns()
    for ν_val in sweep_νs
        solve_burgers_mol(ν_val; nx = mol_nx, t_eval = t_eval)
    end
    mol_sweep_ms = (time_ns() - t0) / 1e6

    t0 = time_ns()
    predict_sweep(pinn, x_eval, t_eval, sweep_νs)
    pinn_sweep_ms = (time_ns() - t0) / 1e6

    return SpeedupBenchmark(
        mol_slice_ms,
        mol_single_ms,
        pinn_slice_ms,
        mol_slice_ms / pinn_slice_ms,
        pinn_field_ms,
        mol_single_ms / pinn_field_ms,
        sweep_size,
        mol_sweep_ms,
        pinn_sweep_ms,
        mol_sweep_ms / pinn_sweep_ms,
        nx * nt,
    )
end

end # module FastPDESurrogate
