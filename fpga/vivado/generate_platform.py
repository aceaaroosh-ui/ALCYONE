#!/usr/bin/env python3
"""
Vivado Platform Design for ALCYONE

Generates TCL script for Vivado block design targeting AMD Versal VCK190.
"""

import argparse
from pathlib import Path


def generate_platform_tcl(output_dir):
    """Generate Vivado platform TCL script."""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    tcl = [
        "# ALCYONE Vivado Platform - AMD Versal VCK190",
        "# Target: xcvc1902-vsvd1760-2MP-e-S",
        "",
        "create_bd_design \"alcyone_platform\"",
        "",
        "# ========== CIPS (Core IP) ==========",
        "create_bd_cell -type ip -vlnv xilinx.com:ip:versal_cips:2.0 cips_0",
        "",
        "# Configure CIPS",
        "set_property -dict [list \\",
        "  CONFIG.CIPS_NOC_IP {TRUE} \\",
        "  CONFIG.CIPS_DDRMC_IP {TRUE} \\",
        "  CONFIG.CIPS_GEM_IP {TRUE} \\",
        "  CONFIG.CIPS_USB_IP {FALSE} \\",
        "  CONFIG.CIPS_PCIE_IP {FALSE} \\",
        "  CONFIG.CIPS_SATA_IP {FALSE} \\",
        "  CONFIG.CIPS_DISPLAY_IP {FALSE} \\",
        "  CONFIG.CIPS_SD_IO {TRUE} \\",
        "  CONFIG.CIPS_I2C_IO {TRUE} \\",
        "  CONFIG.CIPS_SPI_IO {TRUE} \\",
        "  CONFIG.CIPS_CAN_IO {TRUE} \\",
        "  CONFIG.CIPS_UART_IO {TRUE} \\",
        "  CONFIG.CIPS_GPIO_IO {TRUE} \\",
        "  CONFIG.CIPS_QSPI_IO {FALSE} \\",
        "  CONFIG.CIPS_OSPI_IO {FALSE} \\",
        "  CONFIG.PL_CLK0_FREQ {100.0} \\",
        "  CONFIG.PL_CLK1_FREQ {500.0} \\",
        "  CONFIG.PL_CLK2_FREQ {200.0} \\",
        "  CONFIG.PL_CLK3_FREQ {400.0} \\",
        "] [get_bd_cells cips_0]",
        "",
        "# ========== NoC (Network on Chip) ==========",
        "create_bd_cell -type ip -vlnv xilinx.com:ip:versal_noc:1.0 noc_0",
        "",
        "# ========== AI Engine ==========",
        "create_bd_cell -type ip -vlnv xilinx.com:ip:versal_aie:1.0 aie_0",
        "set_property -dict [list \\",
        "  CONFIG.AIE_COLUMNS {8} \\",
        "  CONFIG.AIE_ROWS {50} \\",
        "  CONFIG.AIE_PLL_FREQ {1000.0} \\",
        "] [get_bd_cells aie_0]",
        "",
        "# ========== DDR4 Memory Controller ==========",
        "create_bd_cell -type ip -vlnv xilinx.com:ip:versal_ddr4:1.0 ddr4_0",
        "set_property -dict [list \\",
        "  CONFIG.DDR4_SPEED {3200} \\",
        "  CONFIG.DDR4_CAPACITY {8GB} \\",
        "  CONFIG.DDR4_DATA_WIDTH {64} \\",
        "] [get_bd_cells ddr4_0]",
        "",
        "# ========== GTY Transceivers (ADC/DAC) ==========",
        "create_bd_cell -type ip -vlnv xilinx.com:ip:versal_gty:1.0 gty_quad_0",
        "set_property -dict [list \\",
        "  CONFIG.GTY_QUAD_COUNT {1} \\",
        "  CONFIG.GTY_LINE_RATE {12.5} \\",
        "  CONFIG.GTY_REFCLK_FREQ {156.25} \\",
        "] [get_bd_cells gty_quad_0]",
        "",
        "# ========== PL GPIO (Coil Drivers / Mirnov Probes) ==========",
        "create_bd_cell -type ip -vlnv xilinx.com:ip:versal_gpio:1.0 gpio_mirnov",
        "set_property -dict [list \\",
        "  CONFIG.GPIO_WIDTH {32} \\",
        "  CONFIG.GPIO_DIRECTION {INPUT} \\",
        "] [get_bd_cells gpio_mirnov]",
        "",
        "create_bd_cell -type ip -vlnv xilinx.com:ip:versal_gpio:1.0 gpio_coil",
        "set_property -dict [list \\",
        "  CONFIG.GPIO_WIDTH {6} \\",
        "  CONFIG.GPIO_DIRECTION {OUTPUT} \\",
        "] [get_bd_cells gpio_coil]",
        "",
        "# ========== AXI Interconnect ==========",
        "create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_interconnect_0",
        "set_property -dict [list \\",
        "  CONFIG.NUM_SI {4} \\",
        "  CONFIG.NUM_MI {2} \\",
        "] [get_bd_cells axi_interconnect_0]",
        "",
        "# ========== Connections ==========",
        "# CIPS -> NoC",
        "connect_bd_intf_net [get_bd_intf_pins cips_0/NOC] [get_bd_intf_pins noc_0/S00_AXI]",
        "",
        "# CIPS -> DDR4",
        "connect_bd_intf_net [get_bd_intf_pins cips_0/DDRMC] [get_bd_intf_pins ddr4_0/S_AXI]",
        "",
        "# CIPS -> AI Engine",
        "connect_bd_intf_net [get_bd_intf_pins cips_0/AIE] [get_bd_intf_pins aie_0/S_AXI]",
        "",
        "# CIPS -> GPIO Mirnov",
        "connect_bd_intf_net [get_bd_intf_pins cips_0/GPIO_MIRNOV] [get_bd_intf_pins gpio_mirnov/S_AXI]",
        "",
        "# CIPS -> GPIO Coil",
        "connect_bd_intf_net [get_bd_intf_pins cips_0/GPIO_COIL] [get_bd_intf_pins gpio_coil/S_AXI]",
        "",
        "# CIPS -> AXI Interconnect",
        "connect_bd_intf_net [get_bd_intf_pins cips_0/PL_PS_IRQ] [get_bd_intf_pins axi_interconnect_0/S00_AXI]",
        "",
        "# NoC -> AI Engine",
        "connect_bd_intf_net [get_bd_intf_pins noc_0/M00_AXI] [get_bd_intf_pins aie_0/M_AXI]",
        "",
        "# NoC -> DDR4",
        "connect_bd_intf_net [get_bd_intf_pins noc_0/M01_AXI] [get_bd_intf_pins ddr4_0/M_AXI]",
        "",
        "# ========== Clocking ==========",
        "set_property CONFIG.FREQ_HZ 100000000 [get_bd_ports pl_clk0]",
        "set_property CONFIG.FREQ_HZ 500000000 [get_bd_ports pl_clk1]",
        "set_property CONFIG.FREQ_HZ 200000000 [get_bd_ports pl_clk2]",
        "set_property CONFIG.FREQ_HZ 400000000 [get_bd_ports pl_clk3]",
        "",
        "# ========== Address Assignment ==========",
        "assign_bd_address",
        "",
        "# ========== Validation ==========",
        "validate_bd_design",
        "",
        "# ========== Generate Output Products ==========",
        "generate_target all [get_files alcyone_platform.bd]",
        "",
        "# ========== Export XSA ==========",
        "write_hw_platform -fixed -include_bit -force -overwrite ./alcyone_platform.xsa",
        "",
        "exit"
    ]
    
    with open(output_dir / 'platform.tcl', 'w') as f:
        f.write("\n".join(tcl))
    
    print("Generated: {0}/platform.tcl".format(output_dir))


def generate_aie_graph(output_dir):
    """Generate AI Engine graph C++ code."""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    aie_graph = [
        "// ALCYONE AI Engine Graph - Auto-generated",
        "// Target: AMD Versal AI Engine (8x50 array)",
        "// Contains: Koopman evaluation + MPC solve kernels",
        "",
        "#include <adf.h>",
        "#include <aie_api/aie.hpp>",
        "using namespace adf;",
        "",
        "// ========== Kernel Declarations ==========",
        "void koopman_eval_kernel(input_stream<float>* __restrict probes_in,",
        "                         output_stream<float>* __restrict mode_coeffs_out);",
        "",
        "void mpc_solve_kernel(input_stream<float>* __restrict mode_coeffs_in,",
        "                      output_stream<float>* __restrict coil_currents_out);",
        "",
        "// ========== Alcyone Graph Class ==========",
        "class AlcyoneGraph : public graph {",
        "public:",
        "    // Kernels",
        "    kernel koopman_kernel;",
        "    kernel mpc_kernel;",
        "",
        "    // I/O",
        "    port<input> probes_in;",
        "    port<output> coil_currents_out;",
        "",
        "    AlcyoneGraph() {",
        "        // Create kernels",
        "        koopman_kernel = kernel::create(koopman_eval_kernel);",
        "        mpc_kernel = kernel::create(mpc_solve_kernel);",
        "",
        "        // Source/Sink for kernels",
        "        // Koopman: 32 probes -> 10 mode coeffs",
        "        // MPC: 10 mode coeffs -> 6 coil currents",
        "",
        "        // Connections",
        "        connect<stream>(probes_in, koopman_kernel.in[0]);",
        "        connect<stream>(koopman_kernel.out[0], mpc_kernel.in[0]);",
        "        connect<stream>(mpc_kernel.out[0], coil_currents_out);",
        "",
        "        // Kernel mapping to AI Engine tiles",
        "        // Koopman on tiles (0,0)-(1,0): matrix-vector multiply",
        "        // MPC on tiles (2,0)-(4,0): fast gradient iterations",
        "        location<kernel>(koopman_kernel) = tile(0,0);",
        "        location<kernel>(mpc_kernel) = tile(2,0);",
        "",
        "        // Runtime ratios",
        "        runtime<ratio>(koopman_kernel) = 0.5;",
        "        runtime<ratio>(mpc_kernel) = 0.8;",
        "",
        "        // Buffer sizing",
        "        // Koopman: ping-pong buffer for 32 floats input, 10 floats output",
        "        // MPC: ping-pong buffer for 10 floats input, 6 floats output",
        "        dimensions(koopman_kernel.in[0]) = {32};",
        "        dimensions(koopman_kernel.out[0]) = {10};",
        "        dimensions(mpc_kernel.in[0]) = {10};",
        "        dimensions(mpc_kernel.out[0]) = {6};",
        "    }",
        "};",
        "",
        "// ========== Main Graph Instance ==========",
        "AlcyoneGraph alcyone;",
        "",
        "// ========== PLIO for External Interfaces ==========",
        "// Probes input: 32 channels @ 1 MHz (from PL GTY)",
        "// Coils output: 6 channels @ 50 kHz (to PL GPIO)",
        "",
        "// These would be connected in the platform TCL",
        "// plio_32_in  = plio::create(\"probes_in\",  plio_64_bits, \"data/probes.txt\");",
        "// plio_6_out  = plio::create(\"coils_out\", plio_64_bits, \"data/coils.txt\");",
        "// connect<>(plio_32_in.out[0], alcyone.probes_in);",
        "// connect<>(alcyone.coil_currents_out, plio_6_out.in[0]);"
    ]
    
    with open(output_dir / 'alcyone_graph.cpp', 'w') as f:
        f.write("\n".join(aie_graph))
    
    print("Generated: {0}/alcyone_graph.cpp".format(output_dir))


def generate_kernel_sources(output_dir):
    """Generate AI Engine kernel source files."""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Koopman evaluation kernel
    koopman_kernel = [
        "// Koopman Evaluation Kernel",
        "// Input: 32 probe measurements",
        "// Output: 10 mode coefficients",
        "#include <aie_api/aie.hpp>",
        "using namespace aie;",
        "",
        "// Modes matrix (10 modes x 32 probes) - from trained model",
        "// This would be filled by the build script",
        "alignas(32) const float MODES[10][32] = {",
        "    // Placeholder - filled at build time",
        "};",
        "",
        "void koopman_eval_kernel(input_stream<float>* __restrict probes_in,",
        "                         output_stream<float>* __restrict mode_coeffs_out) {",
        "    // Read 32 probe values",
        "    float probes[32];",
        "    for (int i = 0; i < 32; i++) {",
        "        probes[i] = readincr(probes_in);",
        "    }",
        "",
        "    // Project to mode space: a = MODES * probes",
        "    for (int i = 0; i < 10; i++) {",
        "        float sum = 0.0f;",
        "        for (int j = 0; j < 32; j++) {",
        "            sum += MODES[i][j] * probes[j];",
        "        }",
        "        writeincr(mode_coeffs_out, sum);",
        "    }",
        "}"
    ]
    
    with open(output_dir / 'koopman_eval.cpp', 'w') as f:
        f.write("\n".join(koopman_kernel))
    
    # MPC solve kernel
    mpc_kernel = [
        "// MPC Solve Kernel (Fast Gradient Method)",
        "// Input: 10 mode coefficients",
        "// Output: 6 coil currents",
        "#include <aie_api/aie.hpp>",
        "using namespace aie;",
        "",
        "// MPC matrices - from trained model",
        "alignas(32) const float MPC_A[10][10] = { /* filled at build */ };",
        "alignas(32) const float MPC_B[10][6] = { /* filled at build */ };",
        "alignas(32) const float MPC_Q[10][10] = { /* filled at build */ };",
        "alignas(32) const float MPC_R[6][6] = { /* filled at build */ };",
        "alignas(32) const float MPC_U_MIN[6] = { /* filled at build */ };",
        "alignas(32) const float MPC_U_MAX[6] = { /* filled at build */ };",
        "",
        "void mpc_solve_kernel(input_stream<float>* __restrict mode_coeffs_in,",
        "                      output_stream<float>* __restrict coil_currents_out) {",
        "    // Read 10 mode coefficients",
        "    float a_mode[10];",
        "    for (int i = 0; i < 10; i++) {",
        "        a_mode[i] = readincr(mode_coeffs_in);",
        "    }",
        "",
        "    // Simplified MPC: u = -K * a (LQR gain)",
        "    // In practice, this would be the fast gradient iterations",
        "    // For now, use pre-computed LQR gain",
        "    const float K_LQR[6][10] = { /* pre-computed */ };",
        "",
        "    for (int j = 0; j < 6; j++) {",
        "        float sum = 0.0f;",
        "        for (int i = 0; i < 10; i++) {",
        "            sum += K_LQR[j][i] * a_mode[i];",
        "        }",
        "        // Clamp to limits",
        "        if (sum > MPC_U_MAX[j]) sum = MPC_U_MAX[j];",
        "        if (sum < MPC_U_MIN[j]) sum = MPC_U_MIN[j];",
        "        writeincr(coil_currents_out, sum);",
        "    }",
        "}"
    ]
    
    with open(output_dir / 'mpc_solve.cpp', 'w') as f:
        f.write("\n".join(mpc_kernel))
    
    print("Generated AI Engine kernel sources in {0}".format(output_dir))


def main():
    parser = argparse.ArgumentParser(description='Generate Vivado/AIE platform for ALCYONE')
    parser.add_argument('--output', required=True, help='Output directory')
    
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    generate_platform_tcl(output_dir)
    generate_aie_graph(output_dir)
    generate_kernel_sources(output_dir / 'kernels')


if __name__ == '__main__':
    main()