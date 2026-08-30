"""
ALCYONE Core: FPGA-Accelerated Plasma Disruption Avoidance

Real-time Koopman operator learning + tube-based robust MPC for tearing mode suppression.
"""

module alcyone_core

using LinearAlgebra
using SparseArrays
using DifferentialEquations
using Optim
using BlackBoxOptim
using CSV
using DataFrames
using JLD2
using JSON3
using YAML

include("koopman_learner.jl")
include("mpc_controller.jl")
#include "conformal_predictor.jl"
include("ph_lyapunov.jl")
include("tcvod_interface.jl")
include("sparc_interface.jl")
include("iter_codac.jl")

export
    # Koopman
    KoopmanModel,
    train_koopman,
    predict_koopman,
    koopman_horizon,
    # MPC
    RobustMPC,
    solve_mpc,
    tube_mpc,
    # Conformal
    ConformalPredictor,
    calibrate_conformal,
    predict_with_intervals,
    # PH Lyapunov
    PHLyapunov,
    stability_certificate,
    # Interfaces
    TCVODInterface,
    load_tcv_shots,
    SPARCInterface,
    ITERCODACInterface

end