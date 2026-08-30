// Koopman Evaluation Kernel
// Input: 32 probe measurements
// Output: 10 mode coefficients
#include <aie_api/aie.hpp>
using namespace aie;

// Modes matrix (10 modes x 32 probes) - from trained model
// This would be filled by the build script
alignas(32) const float MODES[10][32] = {
    // Placeholder - filled at build time
};

void koopman_eval_kernel(input_stream<float>* __restrict probes_in,
                         output_stream<float>* __restrict mode_coeffs_out) {
    // Read 32 probe values
    float probes[32];
    for (int i = 0; i < 32; i++) {
        probes[i] = readincr(probes_in);
    }

    // Project to mode space: a = MODES * probes
    for (int i = 0; i < 10; i++) {
        float sum = 0.0f;
        for (int j = 0; j < 32; j++) {
            sum += MODES[i][j] * probes[j];
        }
        writeincr(mode_coeffs_out, sum);
    }
}