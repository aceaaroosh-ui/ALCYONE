// MPC Solve Kernel (Fast Gradient Method)
// Input: 10 mode coefficients
// Output: 6 coil currents
#include <aie_api/aie.hpp>
using namespace aie;

// MPC matrices - from trained model
alignas(32) const float MPC_A[10][10] = { /* filled at build */ };
alignas(32) const float MPC_B[10][6] = { /* filled at build */ };
alignas(32) const float MPC_Q[10][10] = { /* filled at build */ };
alignas(32) const float MPC_R[6][6] = { /* filled at build */ };
alignas(32) const float MPC_U_MIN[6] = { /* filled at build */ };
alignas(32) const float MPC_U_MAX[6] = { /* filled at build */ };

void mpc_solve_kernel(input_stream<float>* __restrict mode_coeffs_in,
                      output_stream<float>* __restrict coil_currents_out) {
    // Read 10 mode coefficients
    float a_mode[10];
    for (int i = 0; i < 10; i++) {
        a_mode[i] = readincr(mode_coeffs_in);
    }

    // Simplified MPC: u = -K * a (LQR gain)
    // In practice, this would be the fast gradient iterations
    // For now, use pre-computed LQR gain
    const float K_LQR[6][10] = { /* pre-computed */ };

    for (int j = 0; j < 6; j++) {
        float sum = 0.0f;
        for (int i = 0; i < 10; i++) {
            sum += K_LQR[j][i] * a_mode[i];
        }
        // Clamp to limits
        if (sum > MPC_U_MAX[j]) sum = MPC_U_MAX[j];
        if (sum < MPC_U_MIN[j]) sum = MPC_U_MIN[j];
        writeincr(coil_currents_out, sum);
    }
}