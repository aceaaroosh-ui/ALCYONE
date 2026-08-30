# Vitis HLS Build Script for ALCYONE MPC
open_project alcyone_mpc
set_top alcyone_pipeline
add_files {mpc_kernel.cpp mpc_matrices.h}
set_part {xcvc1902-vsvd1760-2MP-e-S}
create_clock -period 5.00 -name clk
config_compile -pipeline_loops
config_schedule -effort high
config_bind -effort high
export_design -format ip_catalog -output ./ip
exit