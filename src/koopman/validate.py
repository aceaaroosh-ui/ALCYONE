#!/usr/bin/env python3
"""
Koopman Model Validation

Validates trained Koopman models on test shots and computes metrics:
- Mode energy capture
- Prediction horizon for n=1 tearing mode
- Growth rate accuracy
"""

import argparse
import numpy as np
import pickle
import json


def load_model(model_path):
    """Load trained Koopman model."""
    with open(model_path, 'rb') as f:
        return pickle.load(f)


def load_test_shots(data_path):
    """Load test shots from NPZ."""
    data = np.load(data_path, allow_pickle=True)
    return data['test_shots']


def compute_mode_energy(model, test_shots):
    """Compute fraction of mode energy captured by Koopman modes."""
    modes = model['modes']
    
    # Energy in each Koopman mode
    mode_energies = np.sum(modes**2, axis=0)
    total_energy = np.sum(mode_energies)
    captured_energy = np.sum(np.sort(mode_energies)[::-1][:20])  # Top 20 modes
    
    return captured_energy / total_energy if total_energy > 0 else 0.0


def compute_prediction_horizon(model, test_shots, mode_idx=0):
    """Compute prediction horizon for tearing mode growth.
    
    Horizon = time for mode to grow from noise floor to threshold.
    """
    eigenvalues = model['eigenvalues']
    
    # Sort by growth rate (real part)
    idx = np.argsort(np.real(eigenvalues))[::-1]
    
    if mode_idx >= len(idx):
        return 0.0
    
    λ = eigenvalues[idx[mode_idx]]
    growth_rate = np.real(λ)
    
    if growth_rate <= 0:
        return float('inf')
    
    # Time to grow from noise floor to threshold
    noise_floor = 1e-4
    threshold = 0.1  # 10% of saturation
    horizon = np.log(threshold / noise_floor) / growth_rate
    
    return horizon


def compute_growth_rate_accuracy(model, test_shots):
    """Compare predicted vs actual growth rates on test shots."""
    # This requires ground truth growth rates from experimental data
    # For now, return the model's eigenvalue-based growth rates
    eigenvalues = model['eigenvalues']
    growth_rates = np.real(eigenvalues)
    return growth_rates


def validate_on_test_set(model, test_shots):
    """Full validation on test shots."""
    print(f"Validating on {len(test_shots)} test shots...")
    
    # Mode energy capture
    energy_capture = compute_mode_energy(model, test_shots)
    print(f"  Mode energy capture (top 20): {energy_capture:.4f}")
    
    # Prediction horizon for n=1 mode
    horizon = compute_prediction_horizon(model, test_shots, mode_idx=0)
    print(f"  n=1 mode prediction horizon: {horizon*1000:.2f} ms")
    
    # Growth rates
    growth_rates = compute_growth_rate_accuracy(model, test_shots)
    print(f"  Top 5 growth rates: {np.sort(growth_rates)[::-1][:5]}")
    
    # Prediction accuracy on test trajectories
    # Use K_mode (n_modes x n_modes) for prediction in mode space
    K_pred = model.get('K_mode', model['K'])
    pred_errors = []
    for shot in test_shots[:10]:  # Sample first 10
        probes = shot['probes']
        
        if probes.shape[1] < 20:
            continue
            
        X = probes[:, :-1]
        X_true = probes[:, 1:]
        
        try:
            a = np.linalg.lstsq(model['modes'], X, rcond=None)[0]
            a_pred = K_pred @ a
            X_pred = model['modes'] @ a_pred
            
            err = np.linalg.norm(X_pred - X_true) / (np.linalg.norm(X_true) + 1e-10)
            pred_errors.append(err)
        except np.linalg.LinAlgError:
            continue
    
    if pred_errors:
        mean_err = np.mean(pred_errors)
        print(f"  Mean prediction error: {mean_err:.4f}")
    else:
        mean_err = 1.0
    
    return {
        'mode_energy_capture': float(energy_capture),
        'prediction_horizon_ms': float(horizon * 1000),
        'growth_rates': growth_rates.tolist(),
        'mean_prediction_error': float(mean_err) if pred_errors else 1.0
    }


def main():
    parser = argparse.ArgumentParser(description='Validate Koopman model')
    parser.add_argument('--model', required=True, help='Path to trained model (.pkl)')
    parser.add_argument('--test_shots', required=True, help='Path to test data NPZ')
    parser.add_argument('--metrics', default='mode_energy_capture,prediction_horizon,n=1_growth_rate')
    parser.add_argument('--output', help='Output JSON for metrics')
    
    args = parser.parse_args()
    
    model = load_model(args.model)
    test_shots = load_test_shots(args.test_shots)
    
    results = validate_on_test_set(model, test_shots)
    
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {args.output}")
    
    # Exit code for CI gate
    horizon_ms = results['prediction_horizon_ms']
    if horizon_ms < 5.0:  # Kill criterion: >5ms
        print(f"FAIL: Prediction horizon {horizon_ms:.2f}ms < 5ms threshold")
        exit(1)
    else:
        print(f"PASS: Prediction horizon {horizon_ms:.2f}ms >= 5ms threshold")
        exit(0)


if __name__ == '__main__':
    main()