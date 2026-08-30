#!/usr/bin/env python3
"""
Unit tests for DMD Koopman training.
"""

import numpy as np
import pytest
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'koopman'))

from train_dmd import exact_dmd, validate_dmd


def test_exact_dmd_simple():
    """Test exact DMD on a known linear system."""
    # Create a simple 2D linear system: x_{k+1} = A x_k
    A_true = np.array([[1.1, 0.1], [0.0, 0.9]])
    n_samples = 100
    x0 = np.array([1.0, 1.0])
    
    # Generate trajectory
    X = np.zeros((2, n_samples))
    Xp = np.zeros((2, n_samples))
    x = x0.copy()
    for i in range(n_samples):
        X[:, i] = x
        x_next = A_true @ x
        Xp[:, i] = x_next
        x = x_next
    
    # Run DMD
    A_tilde, modes, eigenvalues, W = exact_dmd(X, Xp, r=2)
    
    # Check eigenvalues match
    eig_true = np.linalg.eigvals(A_true)
    eig_dmd = eigenvalues
    
    # Sort for comparison
    eig_true_sorted = np.sort(eig_true)
    eig_dmd_sorted = np.sort(eig_dmd)
    
    np.testing.assert_allclose(eig_dmd_sorted, eig_true_sorted, rtol=1e-10)


def test_exact_dmd_growing_mode():
    """Test DMD on a system with a growing mode."""
    # 1D growing system: x_{k+1} = 1.05 * x_k
    A_true = np.array([[1.05]])
    n_samples = 50
    x0 = np.array([1.0])
    
    X = np.zeros((1, n_samples))
    Xp = np.zeros((1, n_samples))
    x = x0.copy()
    for i in range(n_samples):
        X[:, i] = x
        x_next = A_true @ x
        Xp[:, i] = x_next
        x = x_next
    
    A_tilde, modes, eigenvalues, W = exact_dmd(X, Xp, r=1)
    
    # Growth rate should be log(1.05) per step
    growth_rate_discrete = np.log(eigenvalues[0])
    expected = np.log(1.05)
    np.testing.assert_allclose(growth_rate_discrete, expected, rtol=1e-10)


def test_validate_dmd():
    """Test validation function."""
    # Create a perfect model
    modes = np.array([[1.0], [0.5]])
    K_mode = np.array([[1.05]])
    
    # Create test shot that exactly follows the model
    n_steps = 20
    a0 = np.array([[1.0]])
    a = np.zeros((1, n_steps))
    a[:, 0] = a0
    for i in range(1, n_steps):
        a[:, i] = K_mode @ a[:, i-1]
    
    X = modes @ a
    Xp = modes @ (K_mode @ a)
    
    shot = {
        'probes': np.hstack([X, Xp[:, -1:]]),  # Add one extra step
        'dt': 1e-6
    }
    
    score = validate_dmd(K_mode, modes, [shot], dt=1e-6)
    assert score > 0.99  # Should be nearly perfect


def test_synthetic_data_generation():
    """Test that synthetic data has correct properties."""
    from generate_synthetic import generate_synthetic_shot
    
    shot = generate_synthetic_shot('test_shot', n_probes=32, n_timesteps=2000, seed=42)
    
    assert shot['n_probes'] == 32
    assert shot['n_timesteps'] == 2000
    assert shot['dt'] == 1e-6
    assert shot['probes'].shape == (32, 2000)
    assert 'ground_truth' in shot
    assert shot['ground_truth']['growth_rate'] == 500.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])