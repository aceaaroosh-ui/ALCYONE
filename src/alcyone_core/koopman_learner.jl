"""
Koopman Operator Learning for Plasma Dynamics

SINDy-based Koopman approximation from magnetic probe data.
"""

module koopman_learner

using LinearAlgebra
using SparseArrays
using Optim
using CSV
using DataFrames
using JLD2
using Statistics

export KoopmanModel, train_koopman, predict_koopman, koopman_horizon, KoopmanTrainingResult

"""
KoopmanModel - Learned Koopman operator
"""
struct KoopmanModel
    K::Matrix{Float64}              # Koopman operator (n_modes × n_modes)
    modes::Matrix{Float64}          # Koopman modes (n_probes × n_modes)
    eigenvalues::Vector{ComplexF64} # Koopman eigenvalues
    observables::Vector{Symbol}     # Observable functions used
    n_modes::Int
    n_probes::Int
    training_shots::Vector{Int}
    validation_score::Float64
end

"""
KoopmanTrainingResult - Training output
"""
struct KoopmanTrainingResult
    model::KoopmanModel
    training_history::Vector{Float64}
    validation_scores::Vector{Float64}
    sparsity::Float64
end

"""
Train Koopman operator using SINDy from TCV shot data
"""
function train_koopman(shot_data::Vector{Dict},
                      library::Vector{Symbol}=[:polynomial, :trigonometric],
                      sparsity_threshold::Float64=0.01;
                      n_modes::Int=50,
                      max_iter::Int=100,
                      tol::Float64=1e-6)
    
    @info "Preparing training data from $(length(shot_data)) shots..."
    
    # Extract time series from shots
    X_train, X_prime = prepare_training_data(shot_data)
    n_probes = size(X_train, 1)
    
    @info "Building SINDy library with $n_probes probes..."
    
    # Build library matrix Θ(X)
    Θ = build_library(X_train, library)
    n_library = size(Θ, 1)
    
    @info "Library size: $n_library observables"
    
    # SINDy: sparse regression for each mode
    Ξ = zeros(n_library, n_modes)
    modes = zeros(n_probes, n_modes)
    
    for k in 1:n_modes
        @info "  Training mode $k / $n_modes"
        
        # Target: time derivative of k-th observable
        y = X_prime[k, :]
        
        # Sparse regression (STLSQ)
        ξ = stlsq(Θ, y, sparsity_threshold, max_iter, tol)
        Ξ[:, k] = ξ
        
        # Koopman mode
        modes[:, k] = X_train * ξ
    end
    
    # Build Koopman operator from modes
    K = pinv(modes) * X_prime
    
    # Eigendecomposition
    eigenvals = eigvals(K)
    
    # Validation
    val_score = validate_koopman(K, modes, shot_data)
    
    model = KoopmanModel(
        K, modes, eigenvals,
        library, n_modes, size(X_train, 1),
        [s["shot_id"] for s in shot_data],
        val_score
    )
    
    return KoopmanTrainingResult(
        model,
        Float64[],  # history
        [val_score],
        count(!iszero, Ξ) / length(Ξ)
    )
end

"""
Prepare training data from shot database
"""
function prepare_training_data(shot_data::Vector{Dict})
    # Extract magnetic probe time series
    all_X = Matrix{Float64}[]
    all_Xp = Matrix{Float64}[]
    
    for shot in shot_data
        probes = shot["probes"]  # n_probes × n_timesteps
        dt = shot["dt"]
        
        # Center and normalize
        X = probes .- mean(probes, dims=2)
        X ./= std(X, dims=2) .+ 1e-10
        
        # Time derivative
        Xp = (X[:, 2:end] - X[:, 1:end-1]) / dt
        X = X[:, 1:end-1]
        
        push!(all_X, X)
        push!(all_Xp, Xp)
    end
    
    # Concatenate
    X_cat = hcat(all_X...)
    Xp_cat = hcat(all_Xp...)
    
    return X_cat, Xp_cat
end

"""
Build SINDy library matrix
"""
function build_library(X::Matrix{Float64}, library_types::Vector{Symbol})
    n_probes, n_samples = size(X)
    cols = []
    
    # Polynomial terms
    if :polynomial in library_types
        for d in 1:3  # up to cubic
            for i in 1:n_probes
                push!(cols, X[i, :].^d)
            end
            # Cross terms (quadratic)
            if d >= 2
                for i in 1:n_probes
                    for j in i:n_probes
                        push!(cols, X[i, :] .* X[j, :])
                    end
                end
            end
        end
    end
    
    # Trigonometric terms
    if :trigonometric in library_types
        for i in 1:n_probes
            push!(cols, sin.(X[i, :]))
            push!(cols, cos.(X[i, :]))
        end
    end
    
    # Rational terms
    if :rational in library_types
        for i in 1:n_probes
            push!(cols, 1 ./ (X[i, :] .+ 1.0))
        end
    end
    
    return hcat(cols...)
end

"""
Sequential Threshold Least Squares (STLSQ)
"""
function stlsq(Θ::Matrix{Float64}, y::Vector{Float64}, 
               threshold::Float64, max_iter::Int, tol::Float64)
    
    ξ = Θ \ y  # Initial least squares
    
    for iter in 1:max_iter
        ξ_old = copy(ξ)
        
        # Threshold small coefficients
        ξ[abs.(ξ) .< threshold] .= 0.0
        
        # Regress on active features
        active = findall(!iszero, ξ)
        if !isempty(active)
            ξ[active] = Θ[:, active] \ y
        end
        
        if norm(ξ - ξ_old) < tol
            break
        end
    end
    
    return ξ
end

"""
Validate Koopman model on held-out shots
"""
function validate_koopman(K::Matrix{Float64}, modes::Matrix{Float64}, shot_data::Vector{Dict})
    n_val = min(5, length(shot_data))
    val_shots = shot_data[end-n_val+1:end]
    
    errors = Float64[]
    
    for shot in val_shots
        probes = shot["probes"]
        dt = shot["dt"]
        
        X = probes[:, 1:end-1]
        X_true = probes[:, 2:end]
        
        # Project to Koopman space
        a = modes \ X
        
        # Predict
        a_pred = K * a
        X_pred = modes * a_pred
        
        err = norm(X_pred - X_true) / norm(X_true)
        push!(errors, err)
    end
    
    return 1.0 - mean(errors)  # accuracy score
end

"""
Predict using trained Koopman model
"""
function predict_koopman(model::KoopmanModel, x0::Vector{Float64}, n_steps::Int)
    n_probes = length(x0)
    preds = zeros(n_probes, n_steps+1)
    preds[:, 1] = x0
    
    # Project initial condition
    a = model.modes \ x0
    
    for k in 1:n_steps
        a = model.K * a
        preds[:, k+1] = model.modes * a
    end
    
    return preds
end

"""
Compute prediction horizon for instability
"""
function koopman_horizon(model::KoopmanModel, instability_mode::Int=1)
    # Find eigenvalue for target instability
    eigenvalues = model.eigenvalues
    
    # Sort by growth rate (real part)
    idx = sortperm(real.(eigenvalues), rev=true)
    
    if instability_mode > length(idx)
        return 0.0
    end
    
    λ = eigenvalues[idx[instability_mode]]
    growth_rate = real(λ)
    
    if growth_rate <= 0
        return Inf  # stable
    end
    
    # Time to grow by factor of e from noise floor
    noise_floor = 1e-4
    threshold = 0.1  # 10% of saturation
    horizon = log(threshold / noise_floor) / growth_rate
    
    return horizon
end

"""
Load TCV shot database
"""
function load_tcv_shots(data_path::String; max_shots=5000)
    shots = []
    
    for file in readdir(data_path, join=true)
        if endswith(file, ".jld2") && length(shots) < max_shots
            data = JLD2.load(file)
            if haskey(data, "probes") && haskey(data, "dt") && haskey(data, "shot_id")
                push!(shots, data)
            end
        end
    end
    
    @info "Loaded $(length(shots)) TCV shots"
    return shots
end

end  # module koopman_learner