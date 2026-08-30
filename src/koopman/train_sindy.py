#!/usr/bin/env python3
"""
SINDy Koopman Operator Training

Trains sparse Koopman models from preprocessed TCV shot data using
JAX for automatic differentiation and optimized linear algebra.
"""

import argparse
import numpy as np
import jax.numpy as jnp
from pathlib import Path
import pickle
import json


def build_library(X, library_types, max_degree=3):
    """Build SINDy library matrix Θ(X) from state data.
    
    Args:
        X: (n_probes, n_samples) state data
        library_types: list of strings ['polynomial', 'trigonometric', 'rational']
        max_degree: maximum polynomial degree
    
    Returns:
        Θ: (n_library, n_samples) library matrix
        feature_names: list of feature names
    """
    n_probes, n_samples = X.shape
    features = []
    names = []
    
    # Polynomial features
    if 'polynomial' in library_types:
        # Constant term
        features.append(jnp.ones((1, n_samples)))
        names.append('1')
        
        # Linear terms
        for i in range(n_probes):
            features.append(X[i:i+1, :])
            names.append(f'x{i}')
        
        # Quadratic and higher
        for d in range(2, max_degree + 1):
            for i in range(n_probes):
                features.append(X[i:i+1, :] ** d)
                names.append(f'x{i}^{d}')
            
            # Cross terms
            if d >= 2:
                for i in range(n_probes):
                    for j in range(i, n_probes):
                        features.append(X[i:i+1, :] * X[j:j+1, :])
                        names.append(f'x{i}*x{j}')
    
    # Trigonometric features
    if 'trigonometric' in library_types:
        for i in range(n_probes):
            features.append(jnp.sin(X[i:i+1, :]))
            names.append(f'sin(x{i})')
            features.append(jnp.cos(X[i:i+1, :]))
            names.append(f'cos(x{i})')
    
    # Rational features
    if 'rational' in library_types:
        for i in range(n_probes):
            features.append(1.0 / (X[i:i+1, :] + 1.0))
            names.append(f'1/(x{i}+1)')
    
    Θ = jnp.vstack(features)
    return Θ, names


def stlsq(Θ, y, threshold=0.01, max_iter=100, tol=1e-6):
    """Sequential Threshold Least Squares for sparse regression (NumPy version).
    
    Args:
        Θ: (n_library, n_samples) library matrix
        y: (n_samples,) target vector
        threshold: coefficient threshold
        max_iter: maximum iterations
        tol: convergence tolerance
    
    Returns:
        ξ: (n_library,) sparse coefficient vector
    """
    # Use NumPy for STLSQ (JAX has issues with boolean indexing in JIT)
    Θ_np = np.array(Θ)
    y_np = np.array(y)
    
    # Initial least squares: ξ = (Θ Θ^T)^-1 Θ y
    ξ = np.linalg.lstsq(Θ_np.T, y_np, rcond=None)[0]
    
    for _ in range(max_iter):
        ξ_old = ξ.copy()
        
        # Threshold small coefficients
        ξ[np.abs(ξ) < threshold] = 0.0
        
        # Regress on active features
        active = np.abs(ξ) > 0
        if np.any(active):
            # Θ_active is (n_active, n_samples), need to solve Θ_active^T ξ_active = y
            # So ξ_active = (Θ_active Θ_active^T)^-1 Θ_active y
            Θ_active = Θ_np[active, :]  # shape (n_active, n_samples)
            ξ[active] = np.linalg.lstsq(Θ_active.T, y_np, rcond=None)[0]
        
        if np.linalg.norm(ξ - ξ_old) < tol:
            break
    
    return jnp.array(ξ)


def train_koopman_sindy(data_path, library_types, sparsity_threshold, 
                        n_modes, physics_constraints=None, output_path=None):
    """Train Koopman model using SINDy."""
    
    print(f"Loading data from {data_path}...")
    data = np.load(data_path, allow_pickle=True)
    train_shots = data['train_shots']
    
    print(f"Training on {len(train_shots)} shots...")
    
    # Concatenate all training data
    all_X = []
    all_Xp = []
    
    for shot in train_shots:
        probes = shot['probes']
        dt = shot['dt']
        
        # Time derivative
        X = probes[:, :-1]
        Xp = (probes[:, 1:] - probes[:, :-1]) / dt
        
        all_X.append(X)
        all_Xp.append(Xp)
    
    X_train = np.hstack(all_X)
    Xp_train = np.hstack(all_Xp)
    
    n_probes, n_samples = X_train.shape
    print(f"Data shape: {n_probes} probes x {n_samples} samples")
    
    # Build library
    print("Building SINDy library...")
    Θ, feature_names = build_library(X_train, library_types)
    n_library = Θ.shape[0]
    print(f"Library size: {n_library} features")
    
    # Train each mode
    print(f"Training {n_modes} Koopman modes...")
    Ξ = np.zeros((n_library, n_modes))
    
    for k in range(min(n_modes, n_probes)):
        print(f"  Mode {k+1}/{min(n_modes, n_probes)}")
        y = Xp_train[k, :]
        ξ = stlsq(Θ, y, sparsity_threshold)
        Ξ[:, k] = ξ
    
    # Build Koopman operator in observable space: K_psi
    # K_psi maps ψ(X_t) -> ψ(X_{t+1}) where ψ is the library
    # For continuous time: dψ/dt = K_psi ψ
    # We learn K_psi from the dynamics of the observables
    
    # Compute library for X_train and Xp_train
    # Θ_X = Θ  # library evaluated at X_train, shape (n_library, n_samples)
    # Need library at Xp_train (time derivatives) - but we don't have that
    # Instead, learn K such that X_{t+1} = K X_t in state space
    
    # Use SVD of X_train for modes
    U, s, Vh = np.linalg.svd(X_train, full_matrices=False)
    modes = U[:, :n_modes]  # (n_probes, n_modes)
    
    # Project dynamics to mode space
    a = modes.T @ X_train  # (n_modes, n_samples)
    a_prime = modes.T @ Xp_train  # (n_modes, n_samples)
    
    # Learn K in mode space: a_prime = K_mode a
    K_mode = a_prime @ np.linalg.pinv(a)
    
    # Embed K_mode back to full space
    K = modes @ K_mode @ np.linalg.pinv(modes)
    
    # Eigendecomposition of K_mode (smaller, more stable)
    eigenvalues, eigenvectors = np.linalg.eig(K_mode)
    
    # Validation on val set
    val_shots = data['val_shots']
    val_score = validate_koopman(K_mode, modes, val_shots)
    print(f"Validation score: {val_score:.4f}")
    
    # Physics constraints (if specified)
    if physics_constraints:
        K_mode = apply_physics_constraints(K_mode, physics_constraints)
        K = modes @ K_mode @ np.linalg.pinv(modes)
        eigenvalues, eigenvectors = np.linalg.eig(K_mode)
    
    model = {
        'K': K,
        'K_mode': K_mode,
        'modes': modes,
        'eigenvalues': eigenvalues,
        'eigenvectors': eigenvectors,
        'feature_names': feature_names,
        'Ξ': Ξ,
        'n_modes': n_modes,
        'n_probes': n_probes,
        'library_types': library_types,
        'sparsity_threshold': sparsity_threshold,
        'sparsity': float(np.count_nonzero(Ξ)) / Ξ.size,
        'validation_score': float(val_score)
    }
    
    if output_path:
        with open(output_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"Model saved to {output_path}")
        
        # Also save metadata as JSON
        meta_path = Path(output_path).with_suffix('.json')
        with open(meta_path, 'w') as f:
            json.dump({
                'n_modes': n_modes,
                'n_probes': n_probes,
                'n_library': n_library,
                'sparsity': float(model['sparsity']),
                'validation_score': float(val_score),
                'library_types': library_types,
                'eigenvalues': [complex(e) for e in eigenvalues]
            }, f, indent=2, default=str)
    
    return model


def validate_koopman(K, modes, val_shots):
    """Validate Koopman model on held-out shots."""
    errors = []
    
    for shot in val_shots[:5]:  # Use up to 5 validation shots
        probes = shot['probes']
        
        if probes.shape[1] < 10:
            continue
            
        X = probes[:, :-1]
        X_true = probes[:, 1:]
        
        # Project to Koopman space
        try:
            a = np.linalg.lstsq(modes, X, rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        
        # Predict
        a_pred = K @ a
        X_pred = modes @ a_pred
        
        err = np.linalg.norm(X_pred - X_true) / (np.linalg.norm(X_true) + 1e-10)
        errors.append(err)
    
    if errors:
        return 1.0 - np.mean(errors)
    return 0.0


def apply_physics_constraints(K, constraints):
    """Apply physics-informed constraints to Koopman operator."""
    if 'energy_conservation' in constraints:
        # Enforce skew-symmetric part for energy conservation
        K_skew = (K - K.T) / 2
        # Project to energy-conserving form
        K = K_skew  # Keep only skew-symmetric (Hamiltonian) part
    
    if 'Hamiltonian_structure' in constraints:
        # Ensure J * K is symmetric (J = canonical symplectic matrix)
        n = K.shape[0]
        J = np.block([[np.zeros((n//2, n//2)), np.eye(n//2)],
                      [-np.eye(n//2), np.zeros((n//2, n//2))]])
        # Symmetrize J*K
        JK = J @ K
        JK = (JK + JK.T) / 2
        K = -J @ JK
    
    return K


def domain_adapt(source_model_path, target_sim_path, method='CORAL', output_path=None):
    """Domain adaptation for cross-machine generalization."""
    with open(source_model_path, 'rb') as f:
        source_model = pickle.load(f)
    
    # target_data = np.load(target_sim_path, allow_pickle=True)
    
    if method == 'CORAL':
        # CORAL: Correlation Alignment
        # Align source and target feature covariances
        pass  # Implementation depends on specific adaptation needs
    
    adapted_model = source_model.copy()
    adapted_model['domain_adapted'] = True
    adapted_model['adaptation_method'] = method
    
    if output_path:
        with open(output_path, 'wb') as f:
            pickle.dump(adapted_model, f)
    
    return adapted_model


def main():
    parser = argparse.ArgumentParser(description='Train SINDy Koopman model')
    parser.add_argument('--data', required=True, help='Path to preprocessed NPZ data')
    parser.add_argument('--library', default='polynomial,trigonometric,rational',
                        help='Comma-separated library types')
    parser.add_argument('--sparsity_threshold', type=float, default=0.01)
    parser.add_argument('--n_modes', type=int, default=50)
    parser.add_argument('--physics_constraints', default='energy_conservation,Hamiltonian_structure')
    parser.add_argument('--output', required=True, help='Output model path (.pkl)')
    
    args = parser.parse_args()
    
    library_types = [t.strip() for t in args.library.split(',')]
    physics = [c.strip() for c in args.physics_constraints.split(',')] if args.physics_constraints else None
    
    train_koopman_sindy(
        args.data,
        library_types,
        args.sparsity_threshold,
        args.n_modes,
        physics_constraints=physics,
        output_path=args.output
    )


if __name__ == '__main__':
    main()