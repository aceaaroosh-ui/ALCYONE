#!/usr/bin/env python3
"""
Unit tests for MPC Design
"""

import numpy as np
import pytest
import tempfile
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'mpc'))

from design_mpc import design_mpc, load_koopman_model


def test_load_koopman_model():
    """Test loading a Koopman model."""
    # This would need a real model file
    # For now, just test the function exists
    assert callable(load_koopman_model)


def test_mpc_config_structure():
    """Test that MPC config has all required fields."""
    # Create a minimal mock model
    mock_model = {
        'K_mode': np.eye(10) * 0.9,
        'modes': np.random.randn(32, 10),
        'n_probes': 32
    }
    
    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
        import pickle
        pickle.dump(mock_model, f)
        model_path = f.name
    
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = design_mpc(model_path, horizon=20, dt=50e-6, output_dir=tmpdir)
            
            # Check required fields
            required_fields = [
                'nx', 'nu', 'N', 'dt', 'A', 'B', 'Q', 'R', 'P',
                'x_min', 'x_max', 'u_min', 'u_max', 'du_min', 'du_max',
                'tube_radius', 'w_bound', 'modes', 'n_probes'
            ]
            
            for field in required_fields:
                assert field in config, f"Missing field: {field}"
            
            # Check dimensions
            assert config['nx'] == 10
            assert config['nu'] == 6
            assert config['N'] == 20
            assert config['A'].shape == (10, 10)
            assert config['B'].shape == (10, 6)
            assert config['Q'].shape == (10, 10)
            assert config['R'].shape == (6, 6)
            assert config['P'].shape == (10, 10)
            assert config['x_min'].shape == (10,)
            assert config['x_max'].shape == (10,)
            assert config['u_min'].shape == (6,)
            assert config['u_max'].shape == (6,)
            assert config['du_min'].shape == (6,)
            assert config['du_max'].shape == (6,)
            assert config['tube_radius'].shape == (10,)
            assert config['modes'].shape == (32, 10)
            assert config['n_probes'] == 32
            
            # Check n=1 mode has tighter bounds
            assert config['x_min'][0] == -0.5
            assert config['x_max'][0] == 0.5
            
            # Check heavy weight on n=1 mode
            assert config['Q'][0, 0] == 100.0
            
    finally:
        os.unlink(model_path)


def test_generated_files():
    """Test that all expected files are generated."""
    mock_model = {
        'K_mode': np.eye(10) * 0.9,
        'modes': np.random.randn(32, 10),
        'n_probes': 32
    }
    
    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
        import pickle
        pickle.dump(mock_model, f)
        model_path = f.name
    
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            design_mpc(model_path, horizon=20, dt=50e-6, output_dir=tmpdir)
            
            # Check all expected files
            expected_files = [
                'mpc_config.json',
                'acados_model.json',
                'mpc_matrices.h',
                'hls/mpc_kernel.cpp',
                'hls/build.tcl'
            ]
            
            for fname in expected_files:
                fpath = os.path.join(tmpdir, fname)
                assert os.path.exists(fpath), f"Missing file: {fname}"
            
            # Check header content
            with open(os.path.join(tmpdir, 'mpc_matrices.h'), 'r') as f:
                header = f.read()
                assert 'MPC_NX 10' in header
                assert 'MPC_NU 6' in header
                assert 'MPC_N 20' in header
                assert 'MPC_N_PROBES 32' in header
                assert 'MPC_A' in header
                assert 'MPC_B' in header
                assert 'MPC_Q' in header
                assert 'MPC_R' in header
                assert 'MPC_P' in header
            
            # Check HLS kernel content
            with open(os.path.join(tmpdir, 'hls', 'mpc_kernel.cpp'), 'r') as f:
                kernel = f.read()
                assert 'mat_vec_mul' in kernel
                assert 'mpc_solve_kernel' in kernel
                assert 'koopman_eval_kernel' in kernel
                assert 'alcyone_pipeline' in kernel
                assert 'ap_fixed<18,8>' in kernel
                assert '#pragma HLS PIPELINE II=1' in kernel
            
    finally:
        os.unlink(model_path)


def test_acados_model_json():
    """Test acados model JSON structure."""
    mock_model = {
        'K_mode': np.eye(10) * 0.9,
        'modes': np.random.randn(32, 10),
        'n_probes': 32
    }
    
    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
        import pickle
        pickle.dump(mock_model, f)
        model_path = f.name
    
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            design_mpc(model_path, horizon=20, dt=50e-6, output_dir=tmpdir)
            
            import json
            with open(os.path.join(tmpdir, 'acados_model.json'), 'r') as f:
                acados = json.load(f)
            
            assert acados['model_name'] == 'alcyone_mpc'
            assert acados['nx'] == 10
            assert acados['nu'] == 6
            assert acados['N'] == 20
            assert acados['dynamics']['type'] == 'linear'
            assert 'A' in acados['dynamics']
            assert 'B' in acados['dynamics']
            assert acados['cost']['type'] == 'quadratic'
            assert 'Q' in acados['cost']
            assert 'R' in acados['cost']
            assert 'P' in acados['cost']
            assert 'constraints' in acados
            assert 'tube' in acados
            
    finally:
        os.unlink(model_path)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])