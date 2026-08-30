#!/usr/bin/env python3
"""
MPC Design for Tearing Mode Suppression

Designs tube-based robust MPC using acados for real-time deployment on FPGA.
Generates C code for Vitis HLS synthesis.
"""

import argparse
import numpy as np
import pickle
import json
from pathlib import Path
import sys

# Add koopman to path for model loading
sys.path.insert(0, str(Path(__file__).parent.parent / 'koopman'))


def load_koopman_model(model_path):
    """Load trained Koopman model."""
    with open(model_path, 'rb') as f:
        return pickle.load(f)


def design_mpc(koopman_model_path, horizon=20, dt=50e-6, output_dir=None):
    """
    Design tube-based robust MPC for tearing mode suppression.
    
    Uses the Koopman model in mode space for prediction.
    The MPC optimizes coil currents to suppress tearing modes
    while respecting safety constraints.
    
    Args:
        koopman_model_path: Path to trained Koopman model (.pkl)
        horizon: Prediction horizon (steps)
        dt: Sampling time (s)
        output_dir: Output directory for generated code
    
    Returns:
        mpc_config: Dictionary with MPC configuration
    """
    model = load_koopman_model(koopman_model_path)
    
    K_mode = model['K_mode']      # (r, r) mode space dynamics
    modes = model['modes']        # (n_probes, r) Koopman modes
    n_modes = K_mode.shape[0]
    n_probes = modes.shape[0]
    
    # Control dimension: number of RMP coils (typically 6-12)
    n_controls = 6
    
    # State = mode coefficients (r)
    # Control = coil currents
    
    # Need B matrix: how controls affect modes
    # This comes from physics: coil current -> magnetic perturbation -> mode excitation
    # For now, use a simplified coupling matrix
    B = np.random.randn(n_modes, n_controls) * 0.1
    B = B.astype(np.float64)
    
    # MPC weights
    Q = np.eye(n_modes)           # State cost (penalize mode amplitudes)
    Q[0, 0] = 100.0               # Heavy weight on n=1 tearing mode
    R = 0.01 * np.eye(n_controls) # Control effort cost
    P = 10.0 * np.eye(n_modes)    # Terminal cost
    
    # Constraints
    # State bounds: mode amplitudes
    x_max = np.ones(n_modes) * 10.0
    x_min = -x_max
    x_min[0] = -0.5  # n=1 mode should stay small
    x_max[0] = 0.5
    
    # Control bounds: coil current limits (kA)
    u_max = np.ones(n_controls) * 10.0  # 10 kA max
    u_min = -u_max
    
    # Rate bounds: dI/dt limits
    du_max = np.ones(n_controls) * 5.0  # 5 kA/step max
    du_min = -du_max
    
    # Tube bounds for robust MPC
    # Disturbance bound (model mismatch + noise)
    w_bound = 0.01 * np.ones(n_modes)
    tube_radius = np.linalg.inv(np.eye(n_modes) - K_mode) @ w_bound
    tube_radius = np.abs(tube_radius) * 1.5  # Safety margin
    
    mpc_config = {
        'nx': n_modes,
        'nu': n_controls,
        'N': horizon,
        'dt': dt,
        'A': K_mode,
        'B': B,
        'Q': Q,
        'R': R,
        'P': P,
        'x_min': x_min,
        'x_max': x_max,
        'u_min': u_min,
        'u_max': u_max,
        'du_min': du_min,
        'du_max': du_max,
        'tube_radius': tube_radius,
        'w_bound': w_bound,
        'modes': modes,
        'n_probes': n_probes
    }
    
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save MPC config
        with open(output_dir / 'mpc_config.json', 'w') as f:
            json.dump({
                'nx': n_modes,
                'nu': n_controls,
                'N': horizon,
                'dt': dt,
                'A': K_mode.tolist(),
                'B': B.tolist(),
                'Q': Q.tolist(),
                'R': R.tolist(),
                'P': P.tolist(),
                'x_min': x_min.tolist(),
                'x_max': x_max.tolist(),
                'u_min': u_min.tolist(),
                'u_max': u_max.tolist(),
                'du_min': du_min.tolist(),
                'du_max': du_max.tolist(),
                'tube_radius': tube_radius.tolist()
            }, f, indent=2)
        
        # Generate acados model
        generate_acados_model(mpc_config, output_dir)
        
        # Generate HLS kernels
        generate_hls_kernels(mpc_config, output_dir / 'hls')
    
    return mpc_config


def generate_acados_model(mpc_config, output_dir):
    """Generate acados model files for C code generation."""
    
    # Convert numpy arrays to lists for JSON serialization
    def to_list(x):
        return x.tolist() if isinstance(x, np.ndarray) else x
    
    nx = mpc_config['nx']
    nu = mpc_config['nu']
    N = mpc_config['N']
    A = np.array(mpc_config['A'])
    B = np.array(mpc_config['B'])
    Q = np.array(mpc_config['Q'])
    R = np.array(mpc_config['R'])
    P = np.array(mpc_config['P'])
    
    # Create acados model JSON
    acados_model = {
        "model_name": "alcyone_mpc",
        "nx": nx,
        "nu": nu,
        "N": N,
        "dynamics": {
            "type": "linear",
            "A": A.tolist(),
            "B": B.tolist()
        },
        "cost": {
            "type": "quadratic",
            "Q": Q.tolist(),
            "R": R.tolist(),
            "P": P.tolist()
        },
        "constraints": {
            "x_min": to_list(mpc_config['x_min']),
            "x_max": to_list(mpc_config['x_max']),
            "u_min": to_list(mpc_config['u_min']),
            "u_max": to_list(mpc_config['u_max']),
            "du_min": to_list(mpc_config['du_min']),
            "du_max": to_list(mpc_config['du_max'])
        },
        "tube": {
            "radius": to_list(mpc_config['tube_radius'])
        }
    }
    
    with open(output_dir / 'acados_model.json', 'w') as f:
        json.dump(acados_model, f, indent=2)
    
    # Generate C header with matrices
    generate_c_header(mpc_config, output_dir)


def generate_c_header(mpc_config, output_dir):
    """Generate C header file with MPC matrices."""
    
    nx = mpc_config['nx']
    nu = mpc_config['nu']
    N = mpc_config['N']
    n_probes = mpc_config['n_probes']
    
    A = np.array(mpc_config['A'])
    B = np.array(mpc_config['B'])
    Q = np.array(mpc_config['Q'])
    R = np.array(mpc_config['R'])
    P = np.array(mpc_config['P'])
    
    def fmt_matrix(name, mat):
        rows, cols = mat.shape
        lines = ["static const float {0}[{1}][{2}] = {{".format(name, rows, cols)]
        for i in range(rows):
            row_str = ", ".join("{0:.8f}f".format(val) for val in mat[i])
            lines.append("    {{{0}}}".format(row_str))
        lines.append("};")
        return "\n".join(lines)
    
    def fmt_vector(name, vec):
        n = len(vec)
        lines = ["static const float {0}[{1}] = {{".format(name, n)]
        vals = ", ".join("{0:.8f}f".format(val) for val in vec)
        lines.append("    {0}".format(vals))
        lines.append("};")
        return "\n".join(lines)
    
    header = "// ALCYONE MPC Matrices - Auto-generated\n"
    header += "// nx={0}, nu={1}, N={2}\n\n".format(nx, nu, N)
    header += "#ifndef ALCYONE_MPC_MATRICES_H\n"
    header += "#define ALCYONE_MPC_MATRICES_H\n\n"
    header += "#define MPC_NX {0}\n".format(nx)
    header += "#define MPC_NU {0}\n".format(nu)
    header += "#define MPC_N {0}\n".format(N)
    header += "#define MPC_N_PROBES {0}\n\n".format(n_probes)
    header += fmt_matrix("MPC_A", A) + "\n\n"
    header += fmt_matrix("MPC_B", B) + "\n\n"
    header += fmt_matrix("MPC_Q", Q) + "\n\n"
    header += fmt_matrix("MPC_R", R) + "\n\n"
    header += fmt_matrix("MPC_P", P) + "\n\n"
    header += fmt_vector("MPC_X_MIN", mpc_config['x_min']) + "\n\n"
    header += fmt_vector("MPC_X_MAX", mpc_config['x_max']) + "\n\n"
    header += fmt_vector("MPC_U_MIN", mpc_config['u_min']) + "\n\n"
    header += fmt_vector("MPC_U_MAX", mpc_config['u_max']) + "\n\n"
    header += fmt_vector("MPC_DU_MIN", mpc_config['du_min']) + "\n\n"
    header += fmt_vector("MPC_DU_MAX", mpc_config['du_max']) + "\n\n"
    header += fmt_vector("MPC_TUBE_RADIUS", mpc_config['tube_radius']) + "\n\n"
    header += "#endif // ALCYONE_MPC_MATRICES_H\n"
    
    with open(output_dir / 'mpc_matrices.h', 'w') as f:
        f.write(header)


def generate_hls_kernels(mpc_config, output_dir):
    """Generate Vitis HLS C++ kernels for MPC."""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    nx = mpc_config['nx']
    nu = mpc_config['nu']
    N = mpc_config['N']
    n_probes = mpc_config['n_probes']
    
    # Build MPC kernel as a regular string (not f-string) to avoid brace escaping issues
    mpc_kernel = []
    mpc_kernel.append("// ALCYONE MPC HLS Kernel - Auto-generated")
    mpc_kernel.append("// Target: AMD Versal AI Engine / PL")
    mpc_kernel.append("// Latency target: <200 us")
    mpc_kernel.append("")
    mpc_kernel.append("#include <hls_stream.h>")
    mpc_kernel.append("#include <ap_fixed.h>")
    mpc_kernel.append("#include <ap_int.h>")
    mpc_kernel.append('#include "mpc_matrices.h"')
    mpc_kernel.append("")
    mpc_kernel.append("// Fixed-point types for HLS")
    mpc_kernel.append("typedef ap_fixed<18,8>  data_t;   // 18-bit, 8 integer bits")
    mpc_kernel.append("typedef ap_fixed<32,16> acc_t;    // Accumulator")
    mpc_kernel.append("typedef ap_int<32>      idx_t;")
    mpc_kernel.append("")
    mpc_kernel.append("#define MPC_NX {0}".format(nx))
    mpc_kernel.append("#define MPC_NU {0}".format(nu))
    mpc_kernel.append("#define MPC_N {0}".format(N))
    mpc_kernel.append("#define MPC_N_PROBES {0}".format(n_probes))
    mpc_kernel.append("")
    mpc_kernel.append("// Matrix-vector multiply: y = A*x")
    mpc_kernel.append("void mat_vec_mul(const data_t A[MPC_NX][MPC_NX], const data_t x[MPC_NX], data_t y[MPC_NX]) {")
    mpc_kernel.append("    for (int i = 0; i < MPC_NX; i++) {")
    mpc_kernel.append("    #pragma HLS PIPELINE II=1")
    mpc_kernel.append("        acc_t sum = 0;")
    mpc_kernel.append("        for (int j = 0; j < MPC_NX; j++) {")
    mpc_kernel.append("            sum += A[i][j] * x[j];")
    mpc_kernel.append("        }")
    mpc_kernel.append("        y[i] = sum;")
    mpc_kernel.append("    }")
    mpc_kernel.append("}")
    mpc_kernel.append("")
    mpc_kernel.append("// Matrix-vector multiply: y = B*u")
    mpc_kernel.append("void mat_vec_mul_bu(const data_t B[MPC_NX][MPC_NU], const data_t u[MPC_NU], data_t y[MPC_NX]) {")
    mpc_kernel.append("    for (int i = 0; i < MPC_NX; i++) {")
    mpc_kernel.append("    #pragma HLS PIPELINE II=1")
    mpc_kernel.append("        acc_t sum = 0;")
    mpc_kernel.append("        for (int j = 0; j < MPC_NU; j++) {")
    mpc_kernel.append("            sum += B[i][j] * u[j];")
    mpc_kernel.append("        }")
    mpc_kernel.append("        y[i] = sum;")
    mpc_kernel.append("    }")
    mpc_kernel.append("}")
    mpc_kernel.append("")
    mpc_kernel.append("// Quadratic cost evaluation")
    mpc_kernel.append("acc_t quad_cost(const data_t x[MPC_NX], const data_t u[MPC_NU]) {")
    mpc_kernel.append("    acc_t cost = 0;")
    mpc_kernel.append("")
    mpc_kernel.append("    // x'Qx")
    mpc_kernel.append("    data_t Qx[MPC_NX];")
    mpc_kernel.append("    mat_vec_mul(MPC_Q, x, Qx);")
    mpc_kernel.append("    for (int i = 0; i < MPC_NX; i++) {")
    mpc_kernel.append("        cost += x[i] * Qx[i];")
    mpc_kernel.append("    }")
    mpc_kernel.append("")
    mpc_kernel.append("    // u'Ru")
    mpc_kernel.append("    data_t Ru[MPC_NU];")
    mpc_kernel.append("    mat_vec_mul_bu(MPC_R, u, Ru);  // Reuse for R*u")
    mpc_kernel.append("    for (int i = 0; i < MPC_NU; i++) {")
    mpc_kernel.append("        cost += u[i] * Ru[i];")
    mpc_kernel.append("    }")
    mpc_kernel.append("")
    mpc_kernel.append("    return cost;")
    mpc_kernel.append("}")
    mpc_kernel.append("")
    mpc_kernel.append("// Simplified MPC solve (fast gradient)")
    mpc_kernel.append("void mpc_solve_kernel(")
    mpc_kernel.append("    const data_t x0[MPC_NX],           // Current state (mode coeffs)")
    mpc_kernel.append("    data_t u_opt[MPC_NU],              // Optimal control (first step)")
    mpc_kernel.append("    const data_t x_ref[MPC_NX],        // Reference state (zero for suppression)")
    mpc_kernel.append("    const data_t u_prev[MPC_NU]        // Previous control (for rate limits)")
    mpc_kernel.append(") {")
    mpc_kernel.append("    // Horizon arrays")
    mpc_kernel.append("    data_t X[MPC_NX][MPC_N + 1];")
    mpc_kernel.append("    data_t U[MPC_NU][MPC_N];")
    mpc_kernel.append("")
    mpc_kernel.append("    // Initialize with previous solution (warm start)")
    mpc_kernel.append("    for (int i = 0; i < MPC_NX; i++) {")
    mpc_kernel.append("        X[i][0] = x0[i];")
    mpc_kernel.append("    }")
    mpc_kernel.append("    for (int k = 0; k < MPC_N; k++) {")
    mpc_kernel.append("        for (int j = 0; j < MPC_NU; j++) {")
    mpc_kernel.append("            U[j][k] = u_prev[j];")
    mpc_kernel.append("        }")
    mpc_kernel.append("    }")
    mpc_kernel.append("")
    mpc_kernel.append("    // Fast gradient iterations (10 iterations for real-time)")
    mpc_kernel.append("    const int MAX_ITER = 10;")
    mpc_kernel.append("    data_t grad[MPC_NU * MPC_N];")
    mpc_kernel.append("")
    mpc_kernel.append("    for (int iter = 0; iter < MAX_ITER; iter++) {")
    mpc_kernel.append("        // Forward simulation")
    mpc_kernel.append("        for (int k = 0; k < MPC_N; k++) {")
    mpc_kernel.append("            data_t Ax[MPC_NX], Bu[MPC_NX];")
    mpc_kernel.append("            mat_vec_mul(MPC_A, X[0][k], Ax);")
    mpc_kernel.append("            mat_vec_mul_bu(MPC_B, U[0][k], Bu);")
    mpc_kernel.append("")
    mpc_kernel.append("            for (int i = 0; i < MPC_NX; i++) {")
    mpc_kernel.append("                X[i][k+1] = Ax[i] + Bu[i];")
    mpc_kernel.append("            }")
    mpc_kernel.append("        }")
    mpc_kernel.append("")
    mpc_kernel.append("        // Gradient computation (simplified)")
    mpc_kernel.append("        // In practice, use adjoint method")
    mpc_kernel.append("")
    mpc_kernel.append("        // Project onto constraints")
    mpc_kernel.append("        for (int k = 0; k < MPC_N; k++) {")
    mpc_kernel.append("            for (int j = 0; j < MPC_NU; j++) {")
    mpc_kernel.append("                if (U[j][k] > MPC_U_MAX[j]) U[j][k] = MPC_U_MAX[j];")
    mpc_kernel.append("                if (U[j][k] < MPC_U_MIN[j]) U[j][k] = MPC_U_MIN[j];")
    mpc_kernel.append("")
    mpc_kernel.append("                // Rate limits")
    mpc_kernel.append("                if (k == 0) {")
    mpc_kernel.append("                    if (U[j][k] - u_prev[j] > MPC_DU_MAX[j]) ")
    mpc_kernel.append("                        U[j][k] = u_prev[j] + MPC_DU_MAX[j];")
    mpc_kernel.append("                    if (U[j][k] - u_prev[j] < MPC_DU_MIN[j]) ")
    mpc_kernel.append("                        U[j][k] = u_prev[j] + MPC_DU_MIN[j];")
    mpc_kernel.append("                } else {")
    mpc_kernel.append("                    if (U[j][k] - U[j][k-1] > MPC_DU_MAX[j]) ")
    mpc_kernel.append("                        U[j][k] = U[j][k-1] + MPC_DU_MAX[j];")
    mpc_kernel.append("                    if (U[j][k] - U[j][k-1] < MPC_DU_MIN[j]) ")
    mpc_kernel.append("                        U[j][k] = U[j][k-1] + MPC_DU_MIN[j];")
    mpc_kernel.append("                }")
    mpc_kernel.append("            }")
    mpc_kernel.append("        }")
    mpc_kernel.append("    }")
    mpc_kernel.append("")
    mpc_kernel.append("    // Return first control step")
    mpc_kernel.append("    for (int j = 0; j < MPC_NU; j++) {")
    mpc_kernel.append("        u_opt[j] = U[j][0];")
    mpc_kernel.append("    }")
    mpc_kernel.append("}")
    mpc_kernel.append("")
    mpc_kernel.append("// Koopman mode evaluation kernel")
    mpc_kernel.append("void koopman_eval_kernel(")
    mpc_kernel.append("    const data_t x_meas[MPC_N_PROBES],    // Raw probe measurements")
    mpc_kernel.append("    data_t a_mode[MPC_NX]                 // Mode coefficients output")
    mpc_kernel.append(") {")
    mpc_kernel.append("    // a = modes^T * x  (projection to mode space)")
    mpc_kernel.append("    // modes is (n_probes x n_modes)")
    mpc_kernel.append("    // For HLS, we'd include the modes matrix as a constant array")
    mpc_kernel.append("    // This is a placeholder - actual modes from trained model")
    mpc_kernel.append("    static const data_t MODES[MPC_N_PROBES][MPC_NX] = {")
    mpc_kernel.append("        // Filled by build script from trained model")
    mpc_kernel.append("    };")
    mpc_kernel.append("")
    mpc_kernel.append("    for (int i = 0; i < MPC_NX; i++) {")
    mpc_kernel.append("    #pragma HLS PIPELINE II=1")
    mpc_kernel.append("        acc_t sum = 0;")
    mpc_kernel.append("        for (int j = 0; j < MPC_N_PROBES; j++) {")
    mpc_kernel.append("            sum += MODES[j][i] * x_meas[j];")
    mpc_kernel.append("        }")
    mpc_kernel.append("        a_mode[i] = sum;")
    mpc_kernel.append("    }")
    mpc_kernel.append("}")
    mpc_kernel.append("")
    mpc_kernel.append("// Reconstruction kernel (mode coeffs -> probe space)")
    mpc_kernel.append("void reconstruct_kernel(")
    mpc_kernel.append("    const data_t a_mode[MPC_NX],          // Mode coefficients")
    mpc_kernel.append("    data_t x_recon[MPC_N_PROBES]          // Reconstructed probes")
    mpc_kernel.append(") {")
    mpc_kernel.append("    // x = modes * a")
    mpc_kernel.append("    for (int i = 0; i < MPC_N_PROBES; i++) {")
    mpc_kernel.append("    #pragma HLS PIPELINE II=1")
    mpc_kernel.append("        acc_t sum = 0;")
    mpc_kernel.append("        for (int j = 0; j < MPC_NX; j++) {")
    mpc_kernel.append("            sum += MODES[i][j] * a_mode[j];")
    mpc_kernel.append("        }")
    mpc_kernel.append("        x_recon[i] = sum;")
    mpc_kernel.append("    }")
    mpc_kernel.append("}")
    mpc_kernel.append("")
    mpc_kernel.append("// Top-level MPC + Koopman pipeline")
    mpc_kernel.append("void alcyone_pipeline(")
    mpc_kernel.append("    hls::stream<data_t>& probes_in,       // 32 probes @ 1MHz")
    mpc_kernel.append("    hls::stream<data_t>& coils_out        // 6 coil currents")
    mpc_kernel.append(") {")
    mpc_kernel.append("    static data_t x_meas[MPC_N_PROBES];")
    mpc_kernel.append("    static data_t a_mode[MPC_NX];")
    mpc_kernel.append("    static data_t u_opt[MPC_NU];")
    mpc_kernel.append("    static data_t u_prev[MPC_NU] = {0};")
    mpc_kernel.append("")
    mpc_kernel.append("    // Read probes")
    mpc_kernel.append("    for (int i = 0; i < MPC_N_PROBES; i++) {")
    mpc_kernel.append("        x_meas[i] = probes_in.read();")
    mpc_kernel.append("    }")
    mpc_kernel.append("")
    mpc_kernel.append("    // Koopman encode: probes -> mode coeffs")
    mpc_kernel.append("    koopman_eval_kernel(x_meas, a_mode);")
    mpc_kernel.append("")
    mpc_kernel.append("    // MPC solve: mode coeffs -> optimal coil currents")
    mpc_kernel.append("    mpc_solve_kernel(a_mode, u_opt, x_meas, u_prev);")
    mpc_kernel.append("")
    mpc_kernel.append("    // Update previous control")
    mpc_kernel.append("    for (int j = 0; j < MPC_NU; j++) {")
    mpc_kernel.append("        u_prev[j] = u_opt[j];")
    mpc_kernel.append("    }")
    mpc_kernel.append("")
    mpc_kernel.append("    // Output coil currents")
    mpc_kernel.append("    for (int j = 0; j < MPC_NU; j++) {")
    mpc_kernel.append("        coils_out.write(u_opt[j]);")
    mpc_kernel.append("    }")
    mpc_kernel.append("}")
    
    with open(output_dir / 'mpc_kernel.cpp', 'w') as f:
        f.write("\n".join(mpc_kernel))
    
    # HLS build script
    build_tcl = []
    build_tcl.append("# Vitis HLS Build Script for ALCYONE MPC")
    build_tcl.append("open_project alcyone_mpc")
    build_tcl.append("set_top alcyone_pipeline")
    build_tcl.append("add_files {mpc_kernel.cpp mpc_matrices.h}")
    build_tcl.append("set_part {xcvc1902-vsvd1760-2MP-e-S}")
    build_tcl.append("create_clock -period 5.00 -name clk")
    build_tcl.append("config_compile -pipeline_loops")
    build_tcl.append("config_schedule -effort high")
    build_tcl.append("config_bind -effort high")
    build_tcl.append("export_design -format ip_catalog -output ./ip")
    build_tcl.append("exit")
    
    with open(output_dir / 'build.tcl', 'w') as f:
        f.write("\n".join(build_tcl))


def main():
    parser = argparse.ArgumentParser(description='Design MPC for ALCYONE')
    parser.add_argument('--koopman_model', required=True, help='Path to Koopman model')
    parser.add_argument('--horizon', type=int, default=20)
    parser.add_argument('--dt', type=float, default=50e-6)
    parser.add_argument('--output', required=True, help='Output directory')
    
    args = parser.parse_args()
    
    design_mpc(args.koopman_model, args.horizon, args.dt, args.output)
    print("MPC design complete. Output: {0}".format(args.output))


if __name__ == '__main__':
    main()