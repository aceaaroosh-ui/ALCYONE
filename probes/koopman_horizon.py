#!/usr/bin/env python3
"""
Kill Criterion Probe: Koopman Prediction Horizon

Exit codes:
  0 = PASS (horizon >= threshold)
  1 = FAIL (horizon < threshold)

This is the CI/CD gate for Phase 1 Koopman training.
"""

import argparse
import numpy as np
import pickle
import sys


def check_horizon(model_path, threshold_ms=5.0):
    """Check if Koopman model meets prediction horizon requirement."""
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    # Use pre-computed growth rates (continuous time, 1/s)
    if 'growth_rates' in model:
        growth_rates = np.array(model['growth_rates'])
    else:
        # Fallback: convert discrete eigenvalues to continuous growth rates
        eigenvalues = model['eigenvalues']
        dt = model.get('dt', 1e-6)
        growth_rates = np.real(np.log(eigenvalues)) / dt
    
    # Sort by growth rate
    idx = np.argsort(growth_rates)[::-1]
    max_growth = growth_rates[idx[0]]
    
    if max_growth <= 0:
        print(f"WARNING: No unstable modes found (max growth_rate={max_growth:.4f})")
        return False, 0.0
    
    # Time to grow from noise floor to threshold
    noise_floor = 1e-4
    threshold = 0.1
    horizon_s = np.log(threshold / noise_floor) / max_growth
    horizon_ms = horizon_s * 1000
    
    passed = horizon_ms >= threshold_ms
    
    print(f"Koopman Prediction Horizon Check")
    print(f"  Fastest growth rate: {max_growth:.4f} 1/s")
    print(f"  Prediction horizon: {horizon_ms:.2f} ms")
    print(f"  Threshold: {threshold_ms:.1f} ms")
    print(f"  Result: {'PASS' if passed else 'FAIL'}")
    
    return passed, horizon_ms


def main():
    parser = argparse.ArgumentParser(description='Koopman horizon kill criterion probe')
    parser.add_argument('--model', required=True, help='Path to trained model (.pkl)')
    parser.add_argument('--threshold', type=float, default=5.0, help='Threshold in ms')
    parser.add_argument('--test_shots', help='Optional test shots for empirical validation')
    
    args = parser.parse_args()
    
    passed, horizon = check_horizon(args.model, args.threshold)
    
    if args.test_shots:
        # Empirical validation on test shots
        import numpy as np
        data = np.load(args.test_shots, allow_pickle=True)
        test_shots = data['test_shots']
        
        empirical_horizons = []
        for shot in test_shots[:20]:
            probes = shot['probes']
            dt = shot['dt']
            
            if probes.shape[1] < 50:
                continue
            
            # Detect n=1 mode growth from Mirnov data
            # Simplified: look for exponential growth in dominant mode
            X = probes[:, :-1]
            try:
                a = np.linalg.lstsq(model['modes'], X, rcond=None)[0]
                # Track amplitude of fastest-growing mode
                mode_idx = np.argmax(np.real(model['eigenvalues']))
                amp = np.abs(a[mode_idx, :])
                # Fit exponential
                if len(amp) > 10:
                    t = np.arange(len(amp)) * dt
                    log_amp = np.log(amp + 1e-10)
                    coeffs = np.polyfit(t[-50:], log_amp[-50:], 1)
                    emp_growth = coeffs[0]
                    if emp_growth > 0:
                        emp_horizon = np.log(0.1 / 1e-4) / emp_growth * 1000
                        empirical_horizons.append(emp_horizon)
            except:
                continue
        
        if empirical_horizons:
            mean_emp = np.mean(empirical_horizons)
            print(f"  Empirical horizon (mean of {len(empirical_horizons)} shots): {mean_emp:.2f} ms")
    
    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main()