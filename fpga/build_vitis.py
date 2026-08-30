#!/usr/bin/env python3
"""
Vitis Build Script for ALCYONE

Integrates HLS kernels, AI Engine graph, and Vivado platform into a complete
FPGA bitstream for the Versal VCK190.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd, cwd=None):
    """Run command and return result."""
    print("Running: {0}".format(" ".join(cmd)))
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        print("STDOUT:\n{0}".format(result.stdout))
        print("STDERR:\n{0}".format(result.stderr))
        raise RuntimeError("Command failed: {0}".format(cmd))
    return result


def build_hls_kernels(hls_dir):
    """Build HLS kernels using Vitis HLS."""
    print("=== Building HLS Kernels ===")
    
    # Check if vitis_hls is available
    try:
        subprocess.run(["vitis_hls", "--version"], capture_output=True)
    except FileNotFoundError:
        print("WARNING: vitis_hls not found. Skipping HLS synthesis.")
        print("Install AMD Vitis 2023.2+ to enable HLS synthesis.")
        return False
    
    # Run HLS build
    tcl_script = hls_dir / "build.tcl"
    if tcl_script.exists():
        run_cmd(["vitis_hls", "-f", str(tcl_script)], cwd=hls_dir)
        print("HLS build complete")
        return True
    else:
        print("No build.tcl found in {0}".format(hls_dir))
        return False


def build_vivado_platform(vivado_dir):
    """Build Vivado platform (block design + XSA)."""
    print("=== Building Vivado Platform ===")
    
    try:
        subprocess.run(["vivado", "-version"], capture_output=True)
    except FileNotFoundError:
        print("WARNING: vivado not found. Skipping platform build.")
        print("Install AMD Vivado 2023.2+ to enable platform build.")
        return False
    
    tcl_script = vivado_dir / "platform.tcl"
    if tcl_script.exists():
        run_cmd(["vivado", "-mode", "batch", "-source", str(tcl_script)], cwd=vivado_dir)
        print("Vivado platform build complete")
        return True
    else:
        print("No platform.tcl found in {0}".format(vivado_dir))
        return False


def build_vitis_application(project_dir, platform_xsa, output_dir):
    """Build Vitis application (AI Engine + PL integration)."""
    print("=== Building Vitis Application ===")
    
    try:
        subprocess.run(["vitis", "-version"], capture_output=True)
    except FileNotFoundError:
        print("WARNING: vitis not found. Skipping application build.")
        print("Install AMD Vitis 2023.2+ to enable application build.")
        return False
    
    # Create Vitis build script
    build_script = output_dir / "build_vitis.tcl"
    with open(build_script, 'w') as f:
        f.write("""
# Vitis Build Script for ALCYONE
platform = "{0}"
app_name = "alcyone_app"
domain = "aiengine"

create_application -name $app_name -platform $platform -domain $domain

# Add AI Engine graph
add_files -app $app_name "{1}/alcyone_graph.cpp"
add_files -app $app_name "{1}/kernels/koopman_eval.cpp"
add_files -app $app_name "{1}/kernels/mpc_solve.cpp"

# Set compiler options
set_property compiler_options "-O2 -std=c++17" [get_files "{1}/alcyone_graph.cpp"]

# Build
build -app $app_name

# Package
package -app $app_name -output_dir "{2}/package"

exit
""".format(platform_xsa, project_dir, output_dir))
    
    run_cmd(["vitis", "-mode", "batch", "-source", str(build_script)], cwd=output_dir)
    print("Vitis application build complete")
    return True


def build_full_bitstream(project_root, output_dir):
    """Build complete FPGA bitstream using Vitis unified flow."""
    print("=== Building Full Bitstream ===")
    
    try:
        subprocess.run(["vitis", "-version"], capture_output=True)
    except FileNotFoundError:
        print("WARNING: vitis not found. Skipping full bitstream build.")
        return False
    
    # Vitis unified build script
    build_script = output_dir / "build_full.tcl"
    with open(build_script, 'w') as f:
        f.write("""
# Vitis Full Build for ALCYONE
# This creates the complete bitstream: PL + AI Engine + PS

set project_root "{0}"
set output_dir "{1}"

# 1. Build HLS kernels as IP
puts "Building HLS IP..."
exec vitis_hls -f {0}/fpga/hls/hls/build.tcl

# 2. Build Vivado platform
puts "Building Vivado platform..."
exec vivado -mode batch -source {0}/fpga/vivado/platform.tcl

# 3. Build Vitis application (AI Engine)
puts "Building AI Engine application..."
set platform_xsa {0}/fpga/vivado/alcyone_platform.xsa
create_application -name alcyone_app -platform $platform_xsa -domain aiengine
add_files -app alcyone_app {0}/fpga/vivado/alcyone_graph.cpp
add_files -app alcyone_app {0}/fpga/vivado/kernels/koopman_eval.cpp
add_files -app alcyone_app {0}/fpga/vivado/kernels/mpc_solve.cpp
build -app alcyone_app

# 4. Build PL kernels (from HLS IP)
create_application -name alcyone_pl -platform $platform_xsa -domain pl_kernel
add_files -app alcyone_pl {0}/fpga/hls/hls/mpc_kernel.cpp
build -app alcyone_pl

# 5. System link (connect AI Engine + PL)
system_link -app alcyone_app -platform $platform_xsa

# 6. Package boot files
package -app alcyone_app -output_dir $output_dir/package -boot_mode ospi

puts "Build complete. Outputs in $output_dir/package"

exit
""".format(project_root, output_dir))
    
    run_cmd(["vitis", "-mode", "batch", "-source", str(build_script)], cwd=output_dir)
    print("Full bitstream build complete")
    return True


def main():
    parser = argparse.ArgumentParser(description='Build ALCYONE FPGA bitstream')
    parser.add_argument('--project_root', default='.', help='Project root directory')
    parser.add_argument('--output', default='build_output', help='Output directory')
    parser.add_argument('--step', choices=['hls', 'vivado', 'vitis', 'full', 'all'], 
                        default='all', help='Build step to run')
    
    args = parser.parse_args()
    
    project_root = Path(args.project_root).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    hls_dir = project_root / "fpga" / "hls" / "hls"
    vivado_dir = project_root / "fpga" / "vivado"
    
    success = True
    
    if args.step in ['hls', 'all']:
        success &= build_hls_kernels(hls_dir)
    
    if args.step in ['vivado', 'all']:
        success &= build_vivado_platform(vivado_dir)
    
    if args.step in ['vitis', 'all']:
        platform_xsa = vivado_dir / "alcyone_platform.xsa"
        if platform_xsa.exists():
            success &= build_vitis_application(vivado_dir, platform_xsa, output_dir)
        else:
            print("Platform XSA not found. Run vivado step first.")
            success = False
    
    if args.step == 'full':
        success &= build_full_bitstream(project_root, output_dir)
    
    if success:
        print("\n=== BUILD SUCCESSFUL ===")
        print("Outputs in: {0}".format(output_dir))
    else:
        print("\n=== BUILD FAILED ===")
        sys.exit(1)


if __name__ == '__main__':
    main()