#!/usr/bin/env python3
"""
Resource & Latency Budget for ALCYONE on AMD Versal VCK190

Generates detailed resource estimation and latency budget for:
- AI Engine kernels (Koopman eval + MPC solve)
- PL kernels (HLS matrix operations)
- Data movement (NoC, DDR, GTY)
- End-to-end latency budget
"""

import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class KernelResource:
    """Resource estimate for a single kernel."""
    name: str
    domain: str  # 'AIE' or 'PL'
    tiles: int
    luts: int
    brams_36k: int
    dsps: int
    freq_mhz: float
    latency_cycles: int
    latency_us: float
    throughput_mops: float
    power_w: float


@dataclass
class DataMovement:
    """Data movement budget."""
    path: str
    bandwidth_gbps: float
    latency_ns: float
    fifo_depth: int
    fifo_width: int


def estimate_aie_kernels() -> List[KernelResource]:
    """Estimate AI Engine kernel resources."""
    
    kernels = [
        KernelResource(
            name="koopman_eval",
            domain="AIE",
            tiles=4,  # 2x2 tile group for 32x10 matrix-vector
            luts=0,   # AIE uses native ISA
            brams_36k=2,  # 2 BRAMs for modes matrix (32x10 float)
            dsps=0,
            freq_mhz=1000.0,  # 1 GHz AIE clock
            latency_cycles=32,  # 32 cycles for pipelined mat-vec
            latency_us=0.032,   # 32 cycles @ 1GHz
            throughput_mops=320.0,  # 32 ops/cycle * 1000 MHz / 1e6
            power_w=0.5
        ),
        KernelResource(
            name="mpc_solve",
            domain="AIE",
            tiles=16,  # 4x4 tile group for fast gradient (10 iterations)
            luts=0,
            brams_36k=8,  # Matrices A,B,Q,R + state/control buffers
            dsps=0,
            freq_mhz=1000.0,
            latency_cycles=15000,  # 10 iter * (mat-vec + constraints) ~ 1500 cycles/iter
            latency_us=15.0,
            throughput_mops=200.0,
            power_w=2.0
        )
    ]
    
    return kernels


def estimate_pl_kernels() -> List[KernelResource]:
    """Estimate PL (HLS) kernel resources."""
    
    kernels = [
        KernelResource(
            name="mat_vec_mul (A*x)",
            domain="PL",
            tiles=0,
            luts=12000,
            brams_36k=4,  # Matrix A (10x10) + vector buffers
            dsps=64,  # 10x10 pipelined multiply
            freq_mhz=500.0,
            latency_cycles=10,
            latency_us=0.02,
            throughput_mops=5000.0,
            power_w=1.5
        ),
        KernelResource(
            name="mat_vec_mul (B*u)",
            domain="PL",
            tiles=0,
            luts=8000,
            brams_36k=3,
            dsps=48,
            freq_mhz=500.0,
            latency_cycles=6,
            latency_us=0.012,
            throughput_mops=4000.0,
            power_w=1.0
        ),
        KernelResource(
            name="mpc_solve_pl",
            domain="PL",
            tiles=0,
            luts=25000,
            brams_36k=12,
            dsps=128,
            freq_mhz=400.0,
            latency_cycles=2000,  # 10 iterations
            latency_us=5.0,
            throughput_mops=1000.0,
            power_w=3.0
        ),
        KernelResource(
            name="koopman_encode_pl",
            domain="PL",
            tiles=0,
            luts=15000,
            brams_36k=6,
            dsps=80,
            freq_mhz=500.0,
            latency_cycles=32,
            latency_us=0.064,
            throughput_mops=2500.0,
            power_w=2.0
        ),
        KernelResource(
            name="data_mover (NoC)",
            domain="PL",
            tiles=0,
            luts=5000,
            brams_36k=8,  # FIFOs for stream buffering
            dsps=0,
            freq_mhz=500.0,
            latency_cycles=0,  # Pass-through
            latency_us=0.0,
            throughput_mops=0.0,
            power_w=0.5
        )
    ]
    
    return kernels


def estimate_data_movement() -> List[DataMovement]:
    """Estimate data movement paths and latencies."""
    
    movements = [
        DataMovement(
            path="ADC (GTY) -> NoC -> AIE (koopman)",
            bandwidth_gbps=32.0,  # 32 probes * 16-bit * 1MHz = 0.5 Gbps, but GTY is 12.5Gbps
            latency_ns=150,  # ADC + GTY + NoC + AIE FIFO
            fifo_depth=64,
            fifo_width=512
        ),
        DataMovement(
            path="AIE (koopman) -> NoC -> AIE (mpc)",
            bandwidth_gbps=64.0,  # 10 modes * 32-bit * 20kHz = 6.4 Mbps
            latency_ns=50,  # Inter-tile AIE stream
            fifo_depth=32,
            fifo_width=128
        ),
        DataMovement(
            path="AIE (mpc) -> NoC -> PL (DAC)",
            bandwidth_gbps=12.0,  # 6 coils * 16-bit * 20kHz = 1.9 Mbps
            latency_ns=100,  # AIE -> NoC -> PL -> GTY
            fifo_depth=32,
            fifo_width=128
        ),
        DataMovement(
            path="DDR4 -> AIE (model weights)",
            bandwidth_gbps=25.6,  # DDR4-3200 64-bit
            latency_ns=200,  # DDR + NoC
            fifo_depth=128,
            fifo_width=512
        )
    ]
    
    return movements


def estimate_device_resources() -> Dict:
    """Total device resource budget for Versal VCK190 (xcvc1902-vsvd1760-2MP-e-S)."""
    
    # VCK190 resources (from DS985)
    total = {
        'aie_tiles': 400,  # 8x50 array
        'lut': 1144128,
        'bram_36k': 1968,
        'dsp': 8208,
        'pll': 24,
        'gt_quads': 32,
        'noc_bandwidth_gbps': 2000,
        'ddr_bandwidth_gbps': 25.6,
        'power_w': 40  # typical
    }
    
    # Sum kernel resources
    aie_kernels = estimate_aie_kernels()
    pl_kernels = estimate_pl_kernels()
    
    used = {
        'aie_tiles': sum(k.tiles for k in aie_kernels),
        'lut': sum(k.luts for k in pl_kernels),
        'bram_36k': sum(k.brams_36k for k in aie_kernels) + sum(k.brams_36k for k in pl_kernels),
        'dsp': sum(k.dsps for k in pl_kernels),
        'power_w': sum(k.power_w for k in aie_kernels) + sum(k.power_w for k in pl_kernels)
    }
    
    utilization = {k: used[k] / total[k] * 100 for k in used if total[k] > 0}
    
    return {
        'total': total,
        'used': used,
        'utilization_pct': utilization,
        'margin_pct': {k: 100 - utilization[k] for k in utilization}
    }


def estimate_latency_budget() -> Dict:
    """End-to-end latency budget breakdown."""
    
    # Pipeline stages (sequential)
    stages = [
        ("ADC sample", 0.0, 1000.0),  # 1 MHz sampling
        ("GTY deserializer", 50.0, 50.0),
        ("NoC to AIE", 50.0, 100.0),
        ("Koopman eval (AIE)", 32.0, 132.0),
        ("AIE stream to MPC", 50.0, 182.0),
        ("MPC solve (AIE)", 15000.0, 15182.0),
        ("AIE to NoC", 50.0, 15232.0),
        ("NoC to PL", 50.0, 15282.0),
        ("PL DAC interface", 50.0, 15332.0),
        ("GTY serializer + DAC", 50.0, 15382.0),
    ]
    
    total_latency_ns = stages[-1][2]
    total_us = total_latency_ns / 1000.0
    control_rate = 1000.0 / total_us if total_us > 0 else 0
    
    return {
        'stages': [{'name': s[0], 'latency_ns': s[1], 'cumulative_ns': s[2]} for s in stages],
        'total_latency_ns': total_latency_ns,
        'total_latency_us': total_us,
        'control_rate_khz': control_rate,
        'meets_500us': total_us < 500
    }


def generate_spreadsheet_data() -> Dict:
    """Generate all spreadsheet data."""
    
    aie = estimate_aie_kernels()
    pl = estimate_pl_kernels()
    dm = estimate_data_movement()
    dev = estimate_device_resources()
    lat = estimate_latency_budget()
    
    return {
        'aie_kernels': [asdict(k) for k in aie],
        'pl_kernels': [asdict(k) for k in pl],
        'data_movement': [asdict(d) for d in dm],
        'device_resources': dev,
        'latency_budget': lat
    }


def create_visualizations(data: Dict, output_dir: Path):
    """Create budget visualization charts."""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Device utilization
    util = data['device_resources']['utilization_pct']
    resources = list(util.keys())
    values = [util[k] for k in resources]
    axes[0, 0].barh(resources, values, color=['green' if v < 50 else 'orange' if v < 80 else 'red' for v in values])
    axes[0, 0].set_xlabel('Utilization (%)')
    axes[0, 0].set_title('Versal VCK190 Resource Utilization')
    axes[0, 0].axvline(50, color='orange', linestyle='--', alpha=0.5)
    axes[0, 0].axvline(80, color='red', linestyle='--', alpha=0.5)
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Latency budget breakdown
    lat_stages = data['latency_budget']['stages']
    names = [s['name'] for s in lat_stages]
    lats = [s['latency_ns'] for s in lat_stages]
    axes[0, 1].barh(names, lats, color='steelblue')
    axes[0, 1].set_xlabel('Latency (ns)')
    axes[0, 1].set_title(f"Latency Budget (Total: {data['latency_budget']['total_latency_us']:.1f} µs)")
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Kernel latency comparison
    aie_k = data['aie_kernels']
    pl_k = data['pl_kernels']
    all_k = aie_k + pl_k
    k_names = [k['name'] for k in all_k]
    k_lats = [k['latency_us'] for k in all_k]
    k_domains = [k['domain'] for k in all_k]
    colors = ['orange' if d == 'AIE' else 'blue' for d in k_domains]
    axes[0, 2].barh(k_names, k_lats, color=colors)
    axes[0, 2].set_xlabel('Latency (µs)')
    axes[0, 2].set_title('Kernel Latencies')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Data movement bandwidth
    dm = data['data_movement']
    dm_names = [d['path'] for d in dm]
    dm_bw = [d['bandwidth_gbps'] for d in dm]
    ax1 = axes[1, 0]
    ax1.barh(dm_names, dm_bw, color='green', alpha=0.7)
    ax1.set_xlabel('Bandwidth (Gbps)')
    ax1.set_title('Data Movement Bandwidth')
    ax1.grid(True, alpha=0.3)
    
    # 5. Resource utilization detail (LUT/BRAM/DSP)
    pl_k = data['pl_kernels']
    domains = [k['name'] for k in pl_k]
    luts = [k['luts'] for k in pl_k]
    brams = [k['brams_36k'] for k in pl_k]
    dsps = [k['dsps'] for k in pl_k]
    
    x = np.arange(len(domains))
    width = 0.25
    axes[1, 1].bar(x - width, luts, width, label='LUTs (x1000)', alpha=0.7)
    axes[1, 1].bar(x, [b*10 for b in brams], width, label='BRAMs (x10)', alpha=0.7)
    axes[1, 1].bar(x + width, [d/10 for d in dsps], width, label='DSPs (/10)', alpha=0.7)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(domains, rotation=45, ha='right')
    axes[1, 1].set_ylabel('Resources (normalized)')
    axes[1, 1].set_title('PL Kernel Resource Usage')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. Power budget
    all_k = data['aie_kernels'] + data['pl_kernels']
    k_names = [k['name'] for k in all_k]
    k_power = [k['power_w'] for k in all_k]
    k_domains = [k['domain'] for k in all_k]
    colors = ['orange' if d == 'AIE' else 'blue' for d in k_domains]
    axes[1, 2].barh(k_names, k_power, color=colors)
    axes[1, 2].axvline(40, color='red', linestyle='--', label='VCK190 limit (40W)')
    axes[1, 2].set_xlabel('Power (W)')
    axes[1, 2].set_title('Kernel Power Budget')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'resource_latency_budget.png', dpi=150)
    plt.close()


def generate_csv_export(data: Dict, output_dir: Path):
    """Export budget to CSV for spreadsheet import."""
    
    import csv
    
    # Resource summary
    with open(output_dir / 'resource_summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Resource', 'Total', 'Used', 'Utilization %', 'Margin %'])
        util = data['device_resources']['utilization_pct']
        used = data['device_resources']['used']
        total = data['device_resources']['total']
        for k in util:
            writer.writerow([k, total.get(k, 'N/A'), used.get(k, 'N/A'), f"{util[k]:.1f}", f"{100-util[k]:.1f}"])
    
    # Kernel details
    with open(output_dir / 'kernel_details.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Kernel', 'Domain', 'Tiles', 'LUTs', 'BRAMs_36k', 'DSPs', 'Freq_MHz', 'Latency_us', 'Throughput_MOPS', 'Power_W'])
        for k in data['aie_kernels'] + data['pl_kernels']:
            writer.writerow([k['name'], k['domain'], k['tiles'], k['luts'], k['brams_36k'], k['dsps'], 
                           k['freq_mhz'], k['latency_us'], k['throughput_mops'], k['power_w']])
    
    # Latency budget
    with open(output_dir / 'latency_budget.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Stage', 'Latency_ns', 'Cumulative_ns'])
        for s in data['latency_budget']['stages']:
            writer.writerow([s['name'], s['latency_ns'], s['cumulative_ns']])
    
    # Data movement
    with open(output_dir / 'data_movement.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Path', 'Bandwidth_Gbps', 'Latency_ns', 'FIFO_Depth', 'FIFO_Width'])
        for d in data['data_movement']:
            writer.writerow([d['path'], d['bandwidth_gbps'], d['latency_ns'], d['fifo_depth'], d['fifo_width']])


def main():
    output_dir = Path('fpga/hls/budget')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("ALCYONE Resource & Latency Budget - Versal VCK190")
    print("=" * 60)
    
    data = generate_spreadsheet_data()
    
    # Print summary
    print("\n--- Device Utilization ---")
    for k, v in data['device_resources']['utilization_pct'].items():
        status = "OK" if v < 50 else "WARNING" if v < 80 else "CRITICAL"
        print(f"  {k:20s}: {v:5.1f}% [{status}]")
    
    lat = data['latency_budget']
    total_us = lat['total_latency_ns'] / 1000.0  # Fix: convert ns to µs
    
    print("\n--- Latency Budget ---")
    print(f"  Total latency: {total_us:.1f} µs")
    print(f"  Control rate:  {1000.0 / total_us:.1f} kHz")
    print(f"  Meets 500µs:   {total_us < 500}")
    
    print("\n--- Latency Breakdown ---")
    for s in lat['stages']:
        print(f"  {s['name']:30s}: {s['latency_ns']:6.0f} ns  (cum: {s['cumulative_ns']:7.0f} ns = {s['cumulative_ns']/1000:.1f} µs)")
    
    print("\n--- Power Budget ---")
    total_power = sum(k['power_w'] for k in data['aie_kernels'] + data['pl_kernels'])
    print(f"  Estimated kernel power: {total_power:.1f} W")
    print("  VCK190 budget: 40 W")
    print(f"  Margin: {40 - total_power:.1f} W")
    
    # Save JSON
    with open(output_dir / 'budget.json', 'w') as f:
        json.dump(data, f, indent=2, default=str)
    
    # Export CSV
    generate_csv_export(data, output_dir)
    
    # Create visualizations
    create_visualizations(data, output_dir)
    
    print(f"\nOutputs saved to {output_dir}/")
    print("  budget.json, *.csv, resource_latency_budget.png")


if __name__ == '__main__':
    main()