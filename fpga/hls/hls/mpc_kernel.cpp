// ALCYONE MPC HLS Kernel - Auto-generated
// Target: AMD Versal AI Engine / PL
// Latency target: <200 us

#include <hls_stream.h>
#include <ap_fixed.h>
#include <ap_int.h>
#include "mpc_matrices.h"

// Fixed-point types for HLS
typedef ap_fixed<18,8>  data_t;   // 18-bit, 8 integer bits
typedef ap_fixed<32,16> acc_t;    // Accumulator
typedef ap_int<32>      idx_t;

#define MPC_NX 10
#define MPC_NU 6
#define MPC_N 20
#define MPC_N_PROBES 32

// Matrix-vector multiply: y = A*x
void mat_vec_mul(const data_t A[MPC_NX][MPC_NX], const data_t x[MPC_NX], data_t y[MPC_NX]) {
    for (int i = 0; i < MPC_NX; i++) {
    #pragma HLS PIPELINE II=1
        acc_t sum = 0;
        for (int j = 0; j < MPC_NX; j++) {
            sum += A[i][j] * x[j];
        }
        y[i] = sum;
    }
}

// Matrix-vector multiply: y = B*u
void mat_vec_mul_bu(const data_t B[MPC_NX][MPC_NU], const data_t u[MPC_NU], data_t y[MPC_NX]) {
    for (int i = 0; i < MPC_NX; i++) {
    #pragma HLS PIPELINE II=1
        acc_t sum = 0;
        for (int j = 0; j < MPC_NU; j++) {
            sum += B[i][j] * u[j];
        }
        y[i] = sum;
    }
}

// Quadratic cost evaluation
acc_t quad_cost(const data_t x[MPC_NX], const data_t u[MPC_NU]) {
    acc_t cost = 0;

    // x'Qx
    data_t Qx[MPC_NX];
    mat_vec_mul(MPC_Q, x, Qx);
    for (int i = 0; i < MPC_NX; i++) {
        cost += x[i] * Qx[i];
    }

    // u'Ru
    data_t Ru[MPC_NU];
    mat_vec_mul_bu(MPC_R, u, Ru);  // Reuse for R*u
    for (int i = 0; i < MPC_NU; i++) {
        cost += u[i] * Ru[i];
    }

    return cost;
}

// Simplified MPC solve (fast gradient)
void mpc_solve_kernel(
    const data_t x0[MPC_NX],           // Current state (mode coeffs)
    data_t u_opt[MPC_NU],              // Optimal control (first step)
    const data_t x_ref[MPC_NX],        // Reference state (zero for suppression)
    const data_t u_prev[MPC_NU]        // Previous control (for rate limits)
) {
    // Horizon arrays
    data_t X[MPC_NX][MPC_N + 1];
    data_t U[MPC_NU][MPC_N];

    // Initialize with previous solution (warm start)
    for (int i = 0; i < MPC_NX; i++) {
        X[i][0] = x0[i];
    }
    for (int k = 0; k < MPC_N; k++) {
        for (int j = 0; j < MPC_NU; j++) {
            U[j][k] = u_prev[j];
        }
    }

    // Fast gradient iterations (10 iterations for real-time)
    const int MAX_ITER = 10;
    data_t grad[MPC_NU * MPC_N];

    for (int iter = 0; iter < MAX_ITER; iter++) {
        // Forward simulation
        for (int k = 0; k < MPC_N; k++) {
            data_t Ax[MPC_NX], Bu[MPC_NX];
            mat_vec_mul(MPC_A, X[0][k], Ax);
            mat_vec_mul_bu(MPC_B, U[0][k], Bu);

            for (int i = 0; i < MPC_NX; i++) {
                X[i][k+1] = Ax[i] + Bu[i];
            }
        }

        // Gradient computation (simplified)
        // In practice, use adjoint method

        // Project onto constraints
        for (int k = 0; k < MPC_N; k++) {
            for (int j = 0; j < MPC_NU; j++) {
                if (U[j][k] > MPC_U_MAX[j]) U[j][k] = MPC_U_MAX[j];
                if (U[j][k] < MPC_U_MIN[j]) U[j][k] = MPC_U_MIN[j];

                // Rate limits
                if (k == 0) {
                    if (U[j][k] - u_prev[j] > MPC_DU_MAX[j]) 
                        U[j][k] = u_prev[j] + MPC_DU_MAX[j];
                    if (U[j][k] - u_prev[j] < MPC_DU_MIN[j]) 
                        U[j][k] = u_prev[j] + MPC_DU_MIN[j];
                } else {
                    if (U[j][k] - U[j][k-1] > MPC_DU_MAX[j]) 
                        U[j][k] = U[j][k-1] + MPC_DU_MAX[j];
                    if (U[j][k] - U[j][k-1] < MPC_DU_MIN[j]) 
                        U[j][k] = U[j][k-1] + MPC_DU_MIN[j];
                }
            }
        }
    }

    // Return first control step
    for (int j = 0; j < MPC_NU; j++) {
        u_opt[j] = U[j][0];
    }
}

// Koopman mode evaluation kernel
void koopman_eval_kernel(
    const data_t x_meas[MPC_N_PROBES],    // Raw probe measurements
    data_t a_mode[MPC_NX]                 // Mode coefficients output
) {
    // a = modes^T * x  (projection to mode space)
    // modes is (n_probes x n_modes)
    // For HLS, we'd include the modes matrix as a constant array
    // This is a placeholder - actual modes from trained model
    static const data_t MODES[MPC_N_PROBES][MPC_NX] = {
        // Filled by build script from trained model
    };

    for (int i = 0; i < MPC_NX; i++) {
    #pragma HLS PIPELINE II=1
        acc_t sum = 0;
        for (int j = 0; j < MPC_N_PROBES; j++) {
            sum += MODES[j][i] * x_meas[j];
        }
        a_mode[i] = sum;
    }
}

// Reconstruction kernel (mode coeffs -> probe space)
void reconstruct_kernel(
    const data_t a_mode[MPC_NX],          // Mode coefficients
    data_t x_recon[MPC_N_PROBES]          // Reconstructed probes
) {
    // x = modes * a
    for (int i = 0; i < MPC_N_PROBES; i++) {
    #pragma HLS PIPELINE II=1
        acc_t sum = 0;
        for (int j = 0; j < MPC_NX; j++) {
            sum += MODES[i][j] * a_mode[j];
        }
        x_recon[i] = sum;
    }
}

// Top-level MPC + Koopman pipeline
void alcyone_pipeline(
    hls::stream<data_t>& probes_in,       // 32 probes @ 1MHz
    hls::stream<data_t>& coils_out        // 6 coil currents
) {
    static data_t x_meas[MPC_N_PROBES];
    static data_t a_mode[MPC_NX];
    static data_t u_opt[MPC_NU];
    static data_t u_prev[MPC_NU] = {0};

    // Read probes
    for (int i = 0; i < MPC_N_PROBES; i++) {
        x_meas[i] = probes_in.read();
    }

    // Koopman encode: probes -> mode coeffs
    koopman_eval_kernel(x_meas, a_mode);

    // MPC solve: mode coeffs -> optimal coil currents
    mpc_solve_kernel(a_mode, u_opt, x_meas, u_prev);

    // Update previous control
    for (int j = 0; j < MPC_NU; j++) {
        u_prev[j] = u_opt[j];
    }

    // Output coil currents
    for (int j = 0; j < MPC_NU; j++) {
        coils_out.write(u_opt[j]);
    }
}