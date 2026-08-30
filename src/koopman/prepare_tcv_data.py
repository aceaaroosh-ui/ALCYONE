#!/usr/bin/env python3
"""
TCV Shot Data Preparation for Koopman Learning

Preprocesses TCV magnetic probe data for SINDy-based Koopman operator training.
"""

import argparse
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from pathlib import Path
import h5py  # type: ignore[import-untyped]


def load_tcv_shot(shot_path: Path) -> dict:
    """Load a single TCV shot from HDF5 or JLD2 format."""
    if shot_path.suffix == '.h5' or shot_path.suffix == '.hdf5':
        with h5py.File(shot_path, 'r') as f:
            probes = f['probes'][:]  # n_probes x n_timesteps
            dt = f.attrs.get('dt', 1e-6)
            shot_id = f.attrs.get('shot_id', shot_path.stem)
            probe_locs = f.get('probe_locations', None)
            if probe_locs is not None:
                probe_locs = probe_locs[:]
            else:
                probe_locs = np.zeros((probes.shape[0], 3))
    elif shot_path.suffix == '.jld2':
        import jld2  # type: ignore[import-not-found]
        data = jld2.load(shot_path)
        probes = data['probes']
        dt = data['dt']
        shot_id = data['shot_id']
        probe_locs = data.get('probe_locations', np.zeros((probes.shape[0], 3)))
    else:
        raise ValueError(f"Unsupported format: {shot_path.suffix}")
    
    return {
        'shot_id': shot_id,
        'probes': probes.astype(np.float32),
        'dt': float(dt),
        'probe_locations': probe_locs.astype(np.float32),
        'n_probes': probes.shape[0],
        'n_timesteps': probes.shape[1]
    }


def preprocess_shot(shot: dict, 
                    detrend: bool = False,
                    normalize: bool = False,
                    outlier_remove: bool = True,
                    outlier_sigma: float = 5.0) -> dict:
    """Preprocess a single shot's probe data.
    
    For Koopman/DMD on growing modes:
    - DO NOT detrend (removes growth signal)
    - DO NOT normalize (removes amplitude dynamics)
    - Only remove outliers
    """
    probes = shot['probes'].copy()
    
    if detrend:
        # Remove linear trend from each probe
        t = np.arange(probes.shape[1]) * shot['dt']
        for i in range(probes.shape[0]):
            coeffs = np.polyfit(t, probes[i, :], 1)
            trend = np.polyval(coeffs, t)
            probes[i, :] -= trend
    
    if outlier_remove:
        # Remove outliers using sigma clipping
        for i in range(probes.shape[0]):
            mean_val = np.mean(probes[i, :])
            std_val = np.std(probes[i, :])
            outliers = np.abs(probes[i, :] - mean_val) > outlier_sigma * std_val
            if np.any(outliers):
                # Linear interpolation for outliers
                good_idx = np.where(~outliers)[0]
                bad_idx = np.where(outliers)[0]
                if len(good_idx) > 1:
                    probes[i, bad_idx] = np.interp(bad_idx, good_idx, probes[i, good_idx])
    
    if normalize:
        # Z-score normalization per probe
        mean_vals = np.mean(probes, axis=1, keepdims=True)
        std_vals = np.std(probes, axis=1, keepdims=True) + 1e-10
        probes = (probes - mean_vals) / std_vals
        shot['probe_mean'] = mean_vals.astype(np.float32)
        shot['probe_std'] = std_vals.astype(np.float32)
    
    shot['probes'] = probes
    return shot


def split_shot(shot: dict, 
               train_ratio: float = 0.8,
               val_ratio: float = 0.1,
               test_ratio: float = 0.1) -> tuple:
    """Split shot into train/val/test temporally."""
    n = shot['probes'].shape[1]
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_shot = shot.copy()
    train_shot['probes'] = shot['probes'][:, :train_end]
    
    val_shot = shot.copy()
    val_shot['probes'] = shot['probes'][:, train_end:val_end]
    
    test_shot = shot.copy()
    test_shot['probes'] = shot['probes'][:, val_end:]
    
    return train_shot, val_shot, test_shot


def prepare_dataset(shot_list_path: str,
                    probe_locations_path: str,
                    output_path: str,
                    preprocess_opts: list | None = None,
                    max_shots: int = 5000,
                    train_ratio: float = 0.8,
                    val_ratio: float = 0.1,
                    test_ratio: float = 0.1):
    """Prepare full dataset from shot list."""
    
    # Load shot IDs
    with open(shot_list_path, 'r') as f:
        shot_ids = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    shot_ids = shot_ids[:max_shots]
    
    # Load probe geometry
    probe_locs = pd.read_csv(probe_locations_path).values.astype(np.float32)
    
    data_dir = Path(shot_list_path).parent
    
    train_shots = []
    val_shots = []
    test_shots = []
    
    print(f"Processing {len(shot_ids)} shots...")
    
    for shot_id in shot_ids:
        # Find shot file
        shot_files = list(data_dir.glob(f"*{shot_id}*"))
        if not shot_files:
            print(f"  Warning: Shot {shot_id} not found")
            continue
        shot_path = shot_files[0]
        
        try:
            shot = load_tcv_shot(shot_path)
            shot['probe_locations'] = probe_locs
            
            if preprocess_opts:
                shot = preprocess_shot(shot, **{opt: True for opt in preprocess_opts})
            
            train_s, val_s, test_s = split_shot(shot, train_ratio, val_ratio, test_ratio)
            
            train_shots.append(train_s)
            val_shots.append(val_s)
            test_shots.append(test_s)
            
            if len(train_shots) % 100 == 0:
                print(f"  Processed {len(train_shots)} shots...")
                
        except Exception as e:
            print(f"  Error processing {shot_id}: {e}")
            continue
    
    # Save as NPZ
    np.savez_compressed(
        output_path,
        train_shots=train_shots,
        val_shots=val_shots,
        test_shots=test_shots,
        probe_locations=probe_locs,
        n_shots=len(train_shots),
        n_probes=train_shots[0]['n_probes'] if train_shots else 0,
        dt=train_shots[0]['dt'] if train_shots else 0,
        preprocess_opts=np.array(preprocess_opts or [], dtype=object)
    )
    
    print(f"Saved dataset to {output_path}")
    print(f"  Train: {len(train_shots)} shots")
    print(f"  Val: {len(val_shots)} shots")
    print(f"  Test: {len(test_shots)} shots")


def main():
    parser = argparse.ArgumentParser(description='Prepare TCV shot data for Koopman training')
    parser.add_argument('--shot_list', required=True, help='Path to shot list file')
    parser.add_argument('--probe_locations', required=True, help='Path to probe locations CSV')
    parser.add_argument('--output', required=True, help='Output NPZ path')
    parser.add_argument('--preprocess', default='detrend,normalize,outlier_remove', 
                        help='Comma-separated preprocessing options')
    parser.add_argument('--max_shots', type=int, default=5000)
    parser.add_argument('--train_ratio', type=float, default=0.8)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--test_ratio', type=float, default=0.1)
    
    args = parser.parse_args()
    
    preprocess_opts = [opt.strip() for opt in args.preprocess.split(',')]
    
    prepare_dataset(
        args.shot_list,
        args.probe_locations,
        args.output,
        preprocess_opts=preprocess_opts,
        max_shots=args.max_shots,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio
    )


if __name__ == '__main__':
    main()