#!/usr/bin/env python3
"""
Synthetic TCV Data Generator for Testing

Generates synthetic magnetic probe data with known tearing mode dynamics
for testing the Koopman training pipeline without real TCV data.
"""

import numpy as np
import h5py  # type: ignore[import-untyped]
from pathlib import Path
import argparse


def generate_synthetic_shot(shot_id, n_probes=64, n_timesteps=5000, dt=1e-6, 
                           noise_level=0.01, seed=None):
    """Generate synthetic TCV shot with tearing mode physics.
    
    Model: n=1 tearing mode growth + saturated oscillation + noise
    """
    if seed is not None:
        np.random.seed(seed)
    
    t = np.arange(n_timesteps) * dt
    
    # Tearing mode parameters
    growth_rate = 500.0  # 1/s (5ms e-folding time)
    frequency = 5000.0   # Hz (5 kHz rotation)
    saturation_amplitude = 1.0
    
    # Mode amplitude evolution - pure exponential growth for testing
    amp = saturation_amplitude * np.exp(growth_rate * t)  # pure exponential growth
    
    # Spatial structure of n=1 mode (sinusoidal in toroidal angle)
    probe_angles = np.linspace(0, 2*np.pi, n_probes, endpoint=False)
    spatial_mode = np.sin(probe_angles)[:, None]  # n=1 mode
    
    # Full signal - pure growing exponential (no oscillation for simple test)
    signal = amp * spatial_mode
    
    # Add higher spatial modes with same growth
    for n_mode in [2, 3]:
        amp_h = saturation_amplitude * 0.3 / n_mode
        signal += amp_h * np.sin(n_mode * probe_angles)[:, None] * np.exp(growth_rate * t)
    
    # Add noise
    signal += noise_level * np.random.randn(n_probes, n_timesteps)
    
    # Add slow drift (simulated)
    drift = 0.1 * np.sin(2*np.pi*100*t)  # 100 Hz drift
    signal += drift
    
    return {
        'shot_id': shot_id,
        'probes': signal.astype(np.float32),
        'dt': float(dt),
        'probe_locations': np.column_stack([
            np.cos(probe_angles),
            np.sin(probe_angles),
            np.zeros(n_probes)
        ]).astype(np.float32),
        'n_probes': n_probes,
        'n_timesteps': n_timesteps,
        'ground_truth': {
            'growth_rate': growth_rate,
            'frequency': frequency,
            'saturation_amplitude': saturation_amplitude
        }
    }


def generate_dataset(output_dir, n_shots=100, n_probes=64, n_timesteps=5000):
    """Generate full synthetic dataset."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate probe locations CSV
    probe_angles = np.linspace(0, 2*np.pi, n_probes, endpoint=False)
    probe_locs = np.column_stack([
        np.cos(probe_angles),
        np.sin(probe_angles),
        np.zeros(n_probes)
    ])
    np.savetxt(output_dir / 'probe_locations.csv', probe_locs, delimiter=',')
    
    # Generate shot list
    shot_ids = [f'shot_{i:05d}' for i in range(n_shots)]
    with open(output_dir / 'shot_list.txt', 'w') as f:
        for sid in shot_ids:
            f.write(f'{sid}\n')
    
    # Generate individual shot files
    for i, shot_id in enumerate(shot_ids):
        shot = generate_synthetic_shot(shot_id, n_probes, n_timesteps, seed=42+i)
        
        shot_path = output_dir / f'{shot_id}.h5'
        with h5py.File(shot_path, 'w') as f:
            f.create_dataset('probes', data=shot['probes'])
            f.attrs['dt'] = shot['dt']
            f.attrs['shot_id'] = shot['shot_id']
            f.create_dataset('probe_locations', data=shot['probe_locations'])
    
    print(f"Generated {n_shots} synthetic shots in {output_dir}")
    print(f"  n_probes: {n_probes}")
    print(f"  n_timesteps: {n_timesteps}")
    print("  dt: 1 us")
    print("  Ground truth growth rate: 500 1/s (horizon ~9.2 ms)")


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic TCV data')
    parser.add_argument('--output_dir', required=True, help='Output directory')
    parser.add_argument('--n_shots', type=int, default=100)
    parser.add_argument('--n_probes', type=int, default=64)
    parser.add_argument('--n_timesteps', type=int, default=5000)
    
    args = parser.parse_args()
    
    generate_dataset(args.output_dir, args.n_shots, args.n_probes, args.n_timesteps)


if __name__ == '__main__':
    main()