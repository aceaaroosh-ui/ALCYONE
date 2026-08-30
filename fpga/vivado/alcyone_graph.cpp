// ALCYONE AI Engine Graph - Auto-generated
// Target: AMD Versal AI Engine (8x50 array)
// Contains: Koopman evaluation + MPC solve kernels

#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

// ========== Kernel Declarations ==========
void koopman_eval_kernel(input_stream<float>* __restrict probes_in,
                         output_stream<float>* __restrict mode_coeffs_out);

void mpc_solve_kernel(input_stream<float>* __restrict mode_coeffs_in,
                      output_stream<float>* __restrict coil_currents_out);

// ========== Alcyone Graph Class ==========
class AlcyoneGraph : public graph {
public:
    // Kernels
    kernel koopman_kernel;
    kernel mpc_kernel;

    // I/O
    port<input> probes_in;
    port<output> coil_currents_out;

    AlcyoneGraph() {
        // Create kernels
        koopman_kernel = kernel::create(koopman_eval_kernel);
        mpc_kernel = kernel::create(mpc_solve_kernel);

        // Source/Sink for kernels
        // Koopman: 32 probes -> 10 mode coeffs
        // MPC: 10 mode coeffs -> 6 coil currents

        // Connections
        connect<stream>(probes_in, koopman_kernel.in[0]);
        connect<stream>(koopman_kernel.out[0], mpc_kernel.in[0]);
        connect<stream>(mpc_kernel.out[0], coil_currents_out);

        // Kernel mapping to AI Engine tiles
        // Koopman on tiles (0,0)-(1,0): matrix-vector multiply
        // MPC on tiles (2,0)-(4,0): fast gradient iterations
        location<kernel>(koopman_kernel) = tile(0,0);
        location<kernel>(mpc_kernel) = tile(2,0);

        // Runtime ratios
        runtime<ratio>(koopman_kernel) = 0.5;
        runtime<ratio>(mpc_kernel) = 0.8;

        // Buffer sizing
        // Koopman: ping-pong buffer for 32 floats input, 10 floats output
        // MPC: ping-pong buffer for 10 floats input, 6 floats output
        dimensions(koopman_kernel.in[0]) = {32};
        dimensions(koopman_kernel.out[0]) = {10};
        dimensions(mpc_kernel.in[0]) = {10};
        dimensions(mpc_kernel.out[0]) = {6};
    }
};

// ========== Main Graph Instance ==========
AlcyoneGraph alcyone;

// ========== PLIO for External Interfaces ==========
// Probes input: 32 channels @ 1 MHz (from PL GTY)
// Coils output: 6 channels @ 50 kHz (to PL GPIO)

// These would be connected in the platform TCL
// plio_32_in  = plio::create("probes_in",  plio_64_bits, "data/probes.txt");
// plio_6_out  = plio::create("coils_out", plio_64_bits, "data/coils.txt");
// connect<>(plio_32_in.out[0], alcyone.probes_in);
// connect<>(alcyone.coil_currents_out, plio_6_out.in[0]);