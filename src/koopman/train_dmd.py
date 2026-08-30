#!/usr/bin/env python3
"""
Exact DMD (Dynamic Mode Decomposition) for Koopman Operator Learning

Replaces the broken SINDy pipeline. DMD computes the best-fit linear operator
advancing the state forward in time: X' ≈ A X

For Koopman: we lift state to observables via SVD modes, then learn K_mode
such that a_{k+1} = K_mode a_k where a = U^T x are the mode coefficients.
"""

import argparse
import numpy as np
import pickle
from pathlib import Path
import json


def exact_dmd(X, Xp, r=None):
    """
    Exact DMD algorithm (Tu et al. 2014).
    
    Args:
        X: (n, m) state snapshots at time k
        Xp: (n, m) state snapshots at time k+1
        r: truncation rank (None = full rank)
    
    Returns:
        A_tilde: (r, r) projected dynamics matrix
        modes: (n, r) DMD modes (Koopman modes)
        eigenvalues: (r,) eigenvalues of A_tilde
        eigenvectors: (r, r) eigenvectors of A_tilde
    """
    # SVD of X
    U, s, Vh = np.linalg.svd(X, full_matrices=False)
    
    if r is not None:
        U = U[:, :r]
        s = s[:r]
        Vh = Vh[:r, :]
    
    # Projected dynamics
    # A_tilde = U^T Xp V Σ^{-1}
    A_tilde = U.T @ Xp @ Vh.T @ np.diag(1.0 / s)
    
    # Eigendecomposition of projected dynamics
    eigenvalues, W = np.linalg.eig(A_tilde)
    
    # DMD modes (exact): Φ = Xp V Σ^{-1} W
    modes = Xp @ Vh.T @ np.diag(1.0 / s) @ W
    
    return A_tilde, modes, eigenvalues, W


def train_dmd_koopman(data_path, n_modes, output_path=None, dt=None):
    """Train Koopman model using exact DMD on concatenated shot data."""
    
    print(f"Loading data from {data_path}...")
    data = np.load(data_path, allow_pickle=True)
    train_shots = data['train_shots']
    
    print(f"Training on {len(train_shots)} shots...")
    
    # Concatenate all training data
    all_X = []
    all_Xp = []
    
    for shot in train_shots:
        probes = shot['probes']
        shot_dt = shot['dt']
        
        if dt is None:
            dt = shot_dt
        
        # State at k and k+1
        X = probes[:, :-1]
        Xp = probes[:, 1:]
        
        all_X.append(X)
        all_Xp.append(Xp)
    
    X_train = np.hstack(all_X)
    Xp_train = np.hstack(all_Xp)
    
    n_probes, n_samples = X_train.shape
    print(f"Data shape: {n_probes} probes x {n_samples} samples")
    print(f"Time step: {dt*1e6:.1f} us")
    
    # Exact DMD
    print(f"Computing exact DMD with r={n_modes}...")
    A_tilde, modes, eigenvalues, W = exact_dmd(X_train, Xp_train, r=n_modes)
    
    # Koopman operator in mode space
    K_mode = A_tilde  # (r, r) matrix advancing mode coefficients
    
    # Full-state Koopman operator (for reference)
    K_full = modes @ K_mode @ np.linalg.pinv(modes)
    
    # Mode energies
    mode_energies = np.sum(np.abs(modes)**2, axis=0)
    total_energy = np.sum(mode_energies)
    energy_capture = np.sum(np.sort(mode_energies)[::-1][:min(20, n_modes)]) / total_energy
    print(f"Mode energy capture (top {min(20, n_modes)}): {energy_capture:.4f}")
    
    # Growth rates (continuous time)
    # λ_continuous = log(λ_discrete) / dt
    growth_rates = np.real(np.log(eigenvalues)) / dt
    frequencies = np.imag(np.log(eigenvalues)) / (2 * np.pi * dt)
    
    print(f"Top 5 growth rates: {np.sort(growth_rates)[::-1][:5]}")
    print(f"Top 5 frequencies (Hz): {np.sort(frequencies)[::-1][:5]}")
    
    # Prediction horizon for n=1 tearing mode (fastest growing)
    idx = np.argmax(growth_rates)
    max_growth = growth_rates[idx]
    
    if max_growth > 0:
        noise_floor = 1e-4
        threshold = 0.1
        horizon_s = np.log(threshold / noise_floor) / max_growth
        horizon_ms = horizon_s * 1000
        print(f"n=1 mode prediction horizon: {horizon_ms:.2f} ms")
    else:
        horizon_ms = float('inf')
        print("No unstable modes found")
    
    # Validation on val set
    val_shots = data['val_shots']
    val_score = validate_dmd(K_mode, modes, val_shots, dt)
    print(f"Validation score: {val_score:.4f}")
    
    model = {
        'K': K_full,
        'K_mode': K_mode,
        'modes': modes,
        'eigenvalues': eigenvalues,
        'eigenvectors': W,
        'growth_rates': growth_rates,
        'frequencies': frequencies,
        'n_modes': n_modes,
        'n_probes': n_probes,
        'dt': dt,
        'validation_score': float(val_score),
        'energy_capture': float(energy_capture),
        'prediction_horizon_ms': float(horizon_ms) if horizon_ms != float('inf') else None,
        'method': 'exact_dmd'
    }
    
    if output_path:
        with open(output_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"Model saved to {output_path}")
        
        # Metadata
        meta_path = Path(output_path).with_suffix('.json')
        with open(meta_path, 'w') as f:
            json.dump({
                'n_modes': n_modes,
                'n_probes': n_probes,
                'dt': dt,
                'validation_score': float(val_score),
                'energy_capture': float(energy_capture),
                'growth_rates': growth_rates.tolist(),
                'frequencies': frequencies.tolist(),
                'eigenvalues': [complex(e) for e in eigenvalues],
                'method': 'exact_dmd'
            }, f, indent=2, default=str)
    
    return model


def validate_dmd(K_mode, modes, val_shots, dt):
    """Validate DMD Koopman model on held-out shots."""
    errors = []
    
    for shot in val_shots[:5]:
        probes = shot['probes']
        
        if probes.shape[1] < 10:
            continue
            
        X = probes[:, :-1]
        X_true = probes[:, 1:]
        
        # Project to mode space
        try:
            a = np.linalg.lstsq(modes, X, rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        
        # Predict in mode space
        a_pred = K_mode @ a
        X_pred = modes @ a_pred
        
        err = np.linalg.norm(X_pred - X_true) / (np.linalg.norm(X_true) + 1e-10)
        errors.append(err)
    
    if errors:
        mean_err = np.mean(errors)
        return 1.0 - mean_err
    return 0.0


def main():
    parser = argparse.ArgumentParser(description='Train Koopman model using exact DMD')
    parser.add_argument('--data', required=True, help='Path to preprocessed NPZ data')
    parser.add_argument('--n_modes', type=int, default=10)
    parser.add_argument('--dt', type=float, help='Time step (default: from data)')
    parser.add_argument('--output', required=True, help='Output model path (.pkl)')
    
    args = parser.parse_args()
    
    train_dmd_koopman(args.data, args.n_modes, args.output, args.dt)


if __name__ == '__main__':
    main()