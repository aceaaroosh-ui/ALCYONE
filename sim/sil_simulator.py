#!/usr/bin/env python3
"""
Software-in-Loop (SIL) Simulator for ALCYONE

Closed-loop simulation:
  Synthetic Plasma (tearing mode) → DMD Observer → MPC Controller → Plasma
  
Outputs: suppression rate, false trigger rate, control effort, latency
"""

import numpy as np
import pickle
import json
import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm


@dataclass
class PlasmaParams:
    """Physics parameters for tearing mode plasma model."""
    n_probes: int = 32
    dt: float = 1e-6  # 1 μs
    growth_rate: float = 500.0  # 1/s (5 ms e-folding)
    frequency: float = 5000.0  # Hz (5 kHz rotation)
    saturation_amplitude: float = 1.0
    noise_level: float = 0.01
    n_coils: int = 6
    
    # Coil-plasma coupling (simplified physics)
    # B matrix: coil current → mode excitation
    # Real physics: Biot-Savart + plasma response (VALEN/IDEAL)
    # Here: simplified analytic model
    coil_angles: np.ndarray = None
    
    def __post_init__(self):
        if self.coil_angles is None:
            self.coil_angles = np.linspace(0, 2*np.pi, self.n_coils, endpoint=False)


@dataclass
class MPCParams:
    """MPC controller parameters from design."""
    horizon: int = 20
    dt: float = 50e-6  # 50 μs control step
    Q: np.ndarray = None
    R: np.ndarray = None
    K_lqr: np.ndarray = None
    u_max: float = 10.0  # kA
    u_min: float = -10.0
    du_max: float = 5.0  # kA/step
    du_min: float = -5.0


class TearingModePlasma:
    """Synthetic plasma with n=1 tearing mode dynamics."""
    
    def __init__(self, params: PlasmaParams):
        self.params = params
        self.n_probes = params.n_probes
        self.dt = params.dt
        self.growth_rate = params.growth_rate
        self.frequency = params.frequency
        self.saturation = params.saturation_amplitude
        self.noise_level = params.noise_level
        self.n_coils = params.n_coils
        
        # Probe angles (toroidal)
        self.probe_angles = np.linspace(0, 2*np.pi, self.n_probes, endpoint=False)
        self.coil_angles = params.coil_angles
        
        # State: mode amplitude and phase for n=1,2,3
        self.modes = {
            1: {'amp': 0.0, 'phase': 0.0},
            2: {'amp': 0.0, 'phase': 0.0},
            3: {'amp': 0.0, 'phase': 0.0}
        }
        
        # B matrix: coil current → mode drive
        # Simplified: B[n_mode, coil] = coupling coefficient
        self.B = self._build_coupling_matrix()
        
        # Time
        self.t = 0.0
        
    def _build_coupling_matrix(self) -> np.ndarray:
        """Build physics-based B matrix.
        
        Coupling: coil at angle θ_c drives mode n with sin(n*θ_c) spatial structure.
        Real plasma: requires VALEN/IDEAL MHD, but this captures the key physics:
        - n=1 mode couples to sin(θ_c) coil distribution
        - n=2 couples to sin(2θ_c), etc.
        """
        B = np.zeros((3, self.n_coils))  # 3 modes × n_coils
        for i, n_mode in enumerate([1, 2, 3]):
            for j in range(self.n_coils):
                # Spatial coupling: sin(n * θ_coil)
                # Normalized by sqrt(n_coils) for consistent scaling
                B[i, j] = np.sin(n_mode * self.coil_angles[j]) / np.sqrt(self.n_coils)
        return B  # (3, n_coils)
    
    def step(self, u_coil: np.ndarray, disturbance: Optional[np.ndarray] = None) -> np.ndarray:
        """Advance plasma by one timestep.
        
        Args:
            u_coil: (n_coils,) coil currents in kA
            disturbance: (n_probes,) additive noise/disturbance
            
        Returns:
            probes: (n_probes,) magnetic probe measurements
        """
        # Compute mode drive from coils
        # u_coil in kA, B in (3, n_coils)
        mode_drive = self.B @ u_coil  # (3,)
        mode_drive = np.real(mode_drive)  # Ensure real
        
        # Update modes
        for i, n_mode in enumerate([1, 2, 3]):
            mode = self.modes[n_mode]
            # Growth + saturation + drive
            mode['amp'] += self.dt * (
                self.growth_rate * mode['amp'] * (1 - mode['amp']/self.saturation)
                + 0.1 * mode_drive[i]  # coil effectiveness
            )
            mode['amp'] = max(0, float(mode['amp']))
            # Phase rotation
            mode['phase'] += 2*np.pi * self.frequency * self.dt * n_mode
        
        # Generate probe signals
        probes = np.zeros(self.n_probes)
        for n_mode in [1, 2, 3]:
            mode = self.modes[n_mode]
            spatial = np.sin(n_mode * self.probe_angles)
            temporal = np.sin(mode['phase'])
            probes += mode['amp'] * spatial * temporal
        
        # Add noise
        if disturbance is not None:
            probes += disturbance
        else:
            probes += self.noise_level * np.random.randn(self.n_probes)
        
        self.t += self.dt
        return probes
    
    def get_mode_state(self) -> Dict:
        """Return true mode amplitudes for validation."""
        return {n: m['amp'] for n, m in self.modes.items()}


class DMDObserver:
    """DMD-based Koopman observer using trained model."""
    
    def __init__(self, model_path: str):
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        self.K_mode = model['K_mode']  # (r, r)
        self.modes = model['modes']    # (n_probes, r)
        self.n_modes = model['n_modes']
        self.n_probes = model['n_probes']
        
        # Validate dimensions
        assert self.modes.shape == (self.n_probes, self.n_modes)
        assert self.K_mode.shape == (self.n_modes, self.n_modes)
        
    def observe(self, probes: np.ndarray) -> np.ndarray:
        """Project probe measurements to mode coefficients.
        
        Args:
            probes: (n_probes,) raw probe data
            
        Returns:
            a_mode: (n_modes,) mode coefficients
        """
        # Least-squares projection: a = modes^+ * probes
        a_mode, *_ = np.linalg.lstsq(self.modes, probes, rcond=None)
        return a_mode
    
    def predict(self, a_mode: np.ndarray, steps: int = 1) -> np.ndarray:
        """Predict future mode coefficients.
        
        Args:
            a_mode: (n_modes,) current mode coeffs
            steps: prediction horizon
            
        Returns:
            a_pred: (n_modes, steps) predicted trajectory
        """
        a_pred = np.zeros((self.n_modes, steps))
        a = a_mode.copy()
        for k in range(steps):
            a = self.K_mode @ a
            a_pred[:, k] = a
        return a_pred


class MPCController:
    """MPC controller for tearing mode suppression."""
    
    def __init__(self, mpc_params: MPCParams, K_lqr: np.ndarray):
        self.params = mpc_params
        self.K_lqr = K_lqr  # (n_coils, n_modes)
        self.n_coils = K_lqr.shape[0]
        self.u_prev = np.zeros(self.n_coils)
        
    def solve(self, a_mode: np.ndarray) -> np.ndarray:
        """Solve MPC (simplified: LQR with constraints).
        
        Args:
            a_mode: (n_modes,) current mode coefficients
            
        Returns:
            u_opt: (n_coils,) optimal coil currents
        """
        # LQR control: u = -K_lqr * a_mode
        u_opt = -self.K_lqr @ a_mode
        
        # Apply constraints
        u_opt = np.clip(u_opt, self.params.u_min, self.params.u_max)
        
        # Rate limits
        du = u_opt - self.u_prev
        du = np.clip(du, self.params.du_min, self.params.du_max)
        u_opt = self.u_prev + du
        
        self.u_prev = u_opt.copy()
        return u_opt


class SILSimulator:
    """Complete closed-loop SIL simulator."""
    
    def __init__(self, 
                 plasma_params: PlasmaParams,
                 mpc_params: MPCParams,
                 dmd_model_path: str,
                 K_lqr: np.ndarray,
                 disturbance_config: Dict = None):
        
        self.plasma = TearingModePlasma(plasma_params)
        self.observer = DMDObserver(dmd_model_path)
        self.controller = MPCController(mpc_params, K_lqr)
        
        # Disturbance configuration
        self.disturbance_config = disturbance_config or {
            'noise': True,
            'noise_level': 0.01,
            'model_mismatch': 0.0,
            'sensor_dropout_prob': 0.0,
            'adc_saturation': False,
            'adc_limit': 10.0
        }
        
        # Logging
        self.history = {
            'time': [],
            'probes': [],
            'true_modes': [],
            'observed_modes': [],
            'coil_currents': [],
            'control_effort': [],
            'suppressed': []
        }
        
    def run_step(self) -> Dict:
        """Run one simulation step.
        
        Returns:
            Dict with step metrics
        """
        t = self.plasma.t
        
        # Generate disturbance
        disturbance = None
        if self.disturbance_config['noise']:
            noise_level = self.disturbance_config.get('noise_level', 0.01)
            disturbance = noise_level * np.random.randn(self.plasma.n_probes)
        
        # Sensor dropout
        if self.disturbance_config['sensor_dropout_prob'] > 0:
            if np.random.rand() < self.disturbance_config['sensor_dropout_prob']:
                disturbance = np.zeros(self.plasma.n_probes)  # Complete dropout
        
        # ADC saturation
        if self.disturbance_config['adc_saturation']:
            # Will be applied after probe generation
            pass
        
        # Observer: probes -> mode coeffs
        probes = self.plasma.step(np.zeros(self.plasma.n_coils), disturbance)
        
        if self.disturbance_config['adc_saturation']:
            adc_limit = self.disturbance_config['adc_limit']
            probes = np.clip(probes, -adc_limit, adc_limit)
        
        a_mode = self.observer.observe(probes)
        
        # Controller: mode coeffs -> coil currents
        u_coil = self.controller.solve(a_mode)
        
        # Apply control to plasma
        probes = self.plasma.step(u_coil, disturbance)
        
        if self.disturbance_config['adc_saturation']:
            probes = np.clip(probes, -adc_limit, adc_limit)
        
        # Log
        true_modes = self.plasma.get_mode_state()
        
        self.history['time'].append(t)
        self.history['probes'].append(probes.copy())
        self.history['true_modes'].append(true_modes)
        self.history['observed_modes'].append(a_mode.copy())
        self.history['coil_currents'].append(u_coil.copy())
        self.history['control_effort'].append(np.sum(u_coil**2))
        self.history['suppressed'].append(true_modes[1] < 0.1)  # n=1 < 10%
        
        return {
            'time': t,
            'n1_amplitude': true_modes[1],
            'coil_rms': np.sqrt(np.mean(u_coil**2)),
            'suppressed': true_modes[1] < 0.1
        }
    
    def run(self, duration: float, control_interval: int = 50) -> Dict:
        """Run simulation for specified duration.
        
        Args:
            duration: simulation time (seconds)
            control_interval: MPC runs every N plasma steps (50 = 50μs at 1MHz plasma)
            
        Returns:
            Summary metrics
        """
        n_steps = int(duration / self.plasma.dt)
        control_steps = 0
        
        for i in tqdm(range(n_steps), desc="SIL Simulation"):
            self.run_step()
            
            # Control runs at lower rate
            if i % control_interval == 0:
                control_steps += 1
        
        return self._compute_metrics()
    
    def _compute_metrics(self) -> Dict:
        """Compute summary metrics from history."""
        time = np.array(self.history['time'])
        n1_amp = np.real(np.array([m[1] for m in self.history['true_modes']]))
        coil_rms = np.real(np.array([np.sqrt(np.mean(np.abs(u)**2)) for u in self.history['coil_currents']]))
        suppressed = np.array(self.history['suppressed'])
        
        # Suppression metrics
        suppression_rate = np.mean(suppressed)
        time_to_suppress = None
        for i, s in enumerate(suppressed):
            if s and time_to_suppress is None:
                time_to_suppress = time[i]
        
        # Control effort
        total_effort = np.real(np.sum(self.history['control_effort']))
        peak_coil = np.real(np.max(coil_rms))
        
        # False triggers (control active when mode small)
        false_trigger = np.mean((n1_amp < 0.05) & (coil_rms > 0.1))
        
        return {
            'suppression_rate': float(suppression_rate),
            'time_to_suppress_ms': float(time_to_suppress * 1000) if time_to_suppress else None,
            'total_control_effort': float(total_effort),
            'peak_coil_current_kA': float(peak_coil),
            'false_trigger_rate': float(false_trigger),
            'final_n1_amplitude': float(n1_amp[-1]),
            'n_steps': len(time)
        }
    
    def plot_results(self, output_path: str):
        """Generate diagnostic plots."""
        fig, axes = plt.subplots(3, 2, figsize=(12, 10))
        
        time = np.array(self.history['time']) * 1000  # ms
        n1_amp = np.array([m[1] for m in self.history['true_modes']])
        n2_amp = np.array([m[2] for m in self.history['true_modes']])
        n3_amp = np.array([m[3] for m in self.history['true_modes']])
        
        # True mode amplitudes
        axes[0, 0].plot(time, n1_amp, label='n=1', linewidth=2)
        axes[0, 0].plot(time, n2_amp, label='n=2', linewidth=1)
        axes[0, 0].plot(time, n3_amp, label='n=3', linewidth=1)
        axes[0, 0].axhline(0.1, color='r', linestyle='--', label='Suppression threshold')
        axes[0, 0].set_xlabel('Time (ms)')
        axes[0, 0].set_ylabel('Mode Amplitude')
        axes[0, 0].set_title('True Mode Amplitudes')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Observed vs true n=1
        obs_n1 = np.array([a[0] for a in self.history['observed_modes']])
        axes[0, 1].plot(time, n1_amp, label='True n=1', linewidth=2)
        axes[0, 1].plot(time, obs_n1, label='DMD Observed', linewidth=1, alpha=0.7)
        axes[0, 1].set_xlabel('Time (ms)')
        axes[0, 1].set_ylabel('Amplitude')
        axes[0, 1].set_title('n=1: True vs DMD Observed')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Coil currents
        coils = np.array(self.history['coil_currents'])
        for i in range(coils.shape[1]):
            axes[1, 0].plot(time, coils[:, i], label=f'Coil {i+1}', linewidth=1)
        axes[1, 0].set_xlabel('Time (ms)')
        axes[1, 0].set_ylabel('Current (kA)')
        axes[1, 0].set_title('RMP Coil Currents')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Control effort
        effort = np.array(self.history['control_effort'])
        axes[1, 1].plot(time, effort, linewidth=1)
        axes[1, 1].set_xlabel('Time (ms)')
        axes[1, 1].set_ylabel('Sum u² (kA²)')
        axes[1, 1].set_title('Control Effort')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Phase portrait (n=1 vs n=2)
        axes[2, 0].plot(n1_amp, n2_amp, linewidth=0.5)
        axes[2, 0].set_xlabel('n=1 Amplitude')
        axes[2, 0].set_ylabel('n=2 Amplitude')
        axes[2, 0].set_title('Phase Portrait')
        axes[2, 0].grid(True, alpha=0.3)
        
        # Suppression status
        suppressed = np.array(self.history['suppressed'])
        axes[2, 1].fill_between(time, 0, 1, where=suppressed, alpha=0.3, color='green', label='Suppressed')
        axes[2, 1].fill_between(time, 0, 1, where=~suppressed, alpha=0.3, color='red', label='Active')
        axes[2, 1].set_xlabel('Time (ms)')
        axes[2, 1].set_ylabel('Status')
        axes[2, 1].set_title('Suppression Status')
        axes[2, 1].legend()
        axes[2, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"Plots saved to {output_path}")


def compute_lqr_gain(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Compute discrete-time LQR gain by solving DARE.
    
    A: (n, n) - system matrix
    B: (n, m) - input matrix  
    Q: (n, n) - state cost
    R: (m, m) - control cost
    
    Returns: K (m, n) - gain matrix
    """
    from scipy.linalg import solve_discrete_are
    try:
        # Validate dimensions
        n = A.shape[0]
        m = B.shape[1]
        assert A.shape == (n, n), f"A must be square, got {A.shape}"
        assert B.shape == (n, m), f"B must be ({n}, {m}), got {B.shape}"
        assert Q.shape == (n, n), f"Q must be ({n}, {n}), got {Q.shape}"
        assert R.shape == (m, m), f"R must be ({m}, {m}), got {R.shape}"
        
        P = solve_discrete_are(A, B, Q, R)
        K = np.linalg.inv(R + B.T @ P @ B) @ (B.T @ P @ A)
        return K
    except ImportError:
        # Fallback: simple pole placement approximation
        print("WARNING: scipy not available, using fallback gain")
        return np.linalg.pinv(B) @ (A - 0.5 * np.eye(A.shape[0]))
    except Exception as e:
        print(f"LQR computation failed: {e}, using fallback")
        n = A.shape[0]
        m = B.shape[1]
        return np.linalg.pinv(B) @ (A - 0.5 * np.eye(n))


def run_sil_simulation(config: Dict) -> Tuple[SILSimulator, Dict]:
    """Run complete SIL simulation with given configuration."""
    
    # Plasma parameters
    plasma_params = PlasmaParams(
        n_probes=config.get('n_probes', 32),
        dt=config.get('plasma_dt', 1e-6),
        growth_rate=config.get('growth_rate', 500.0),
        frequency=config.get('frequency', 5000.0),
        saturation_amplitude=config.get('saturation', 1.0),
        noise_level=config.get('noise_level', 0.01),
        n_coils=config.get('n_coils', 6)
    )
    
    # MPC parameters
    mpc_params = MPCParams(
        horizon=config.get('mpc_horizon', 20),
        dt=config.get('mpc_dt', 50e-6),
        Q=np.eye(config.get('n_modes', 10)) * 1.0,
        R=np.eye(config.get('n_coils', 6)) * 0.01,
        u_max=config.get('u_max', 10.0),
        u_min=config.get('u_min', -10.0),
        du_max=config.get('du_max', 5.0),
        du_min=config.get('du_min', -5.0)
    )
    mpc_params.Q[0, 0] = 100.0  # Heavy weight on n=1
    
    # Load DMD model
    dmd_model_path = config.get('dmd_model', 'models/koopman_tcv_10mode_dmd.pkl')
    
    # Compute LQR gain
    with open(dmd_model_path, 'rb') as f:
        model = pickle.load(f)
    
    A_dmd = model['K_mode']  # (10, 10)
    n_modes = model['n_modes']
    
# Build physics-based B for LQR design
    plasma = TearingModePlasma(plasma_params)
    B_physics = plasma.B  # (3, 6) - modes x coils
    
    # Embed B into full 10-mode space
    # B_lqr needs to be (n_modes, n_coils) = (10, 6) for DARE
    B_lqr = np.zeros((n_modes, plasma_params.n_coils))
    B_lqr[:3, :] = B_physics  # (3, 6) fits into (10, 6)
    
    Q_lqr = mpc_params.Q
    R_lqr = mpc_params.R
    
    K_lqr = compute_lqr_gain(A_dmd, B_lqr, Q_lqr, R_lqr)
    K_lqr = np.real(K_lqr)  # Ensure real
    print(f"LQR gain shape: {K_lqr.shape}")  # Should be (6, 10)
    print(f"K_lqr norm: {np.linalg.norm(K_lqr):.3f}")
    
    # Create simulator
    disturbance_config = config.get('disturbance', {})
    
    sim = SILSimulator(
        plasma_params=plasma_params,
        mpc_params=mpc_params,
        dmd_model_path=dmd_model_path,
        K_lqr=K_lqr,
        disturbance_config=disturbance_config
    )
    
    # Run
    duration = config.get('duration', 0.1)  # 100 ms
    metrics = sim.run(duration, control_interval=50)
    
    return sim, metrics


def main():
    parser = argparse.ArgumentParser(description='ALCYONE SIL Simulator')
    parser.add_argument('--duration', type=float, default=0.1, help='Simulation duration (s)')
    parser.add_argument('--dmd_model', default='models/koopman_tcv_10mode_dmd.pkl', help='DMD model path')
    parser.add_argument('--disturbance', choices=['none', 'noise', 'mismatch', 'dropout', 'saturation', 'all'], 
                        default='noise', help='Disturbance type')
    parser.add_argument('--output', default='sil_results', help='Output directory')
    parser.add_argument('--plot', action='store_true', help='Generate plots')
    
    args = parser.parse_args()
    
    # Disturbance configuration
    default_disturbance = {
        'noise': False,
        'noise_level': 0.01,
        'model_mismatch': 0.0,
        'sensor_dropout_prob': 0.0,
        'adc_saturation': False,
        'adc_limit': 10.0
    }
    
    disturbance_configs = {
        'none': {},
        'noise': {'noise': True, 'noise_level': 0.01},
        'mismatch': {'model_mismatch': 0.2},
        'dropout': {'sensor_dropout_prob': 0.01},
        'saturation': {'adc_saturation': True, 'adc_limit': 5.0},
        'all': {
            'noise': True, 'noise_level': 0.01,
            'model_mismatch': 0.2,
            'sensor_dropout_prob': 0.005,
            'adc_saturation': True, 'adc_limit': 5.0
        }
    }
    
    # Merge with defaults
    for key in disturbance_configs:
        disturbance_configs[key] = {**default_disturbance, **disturbance_configs[key]}
    
    config = {
        'duration': args.duration,
        'dmd_model': args.dmd_model,
        'n_probes': 32,
        'n_coils': 6,
        'n_modes': 10,
        'plasma_dt': 1e-6,
        'mpc_dt': 50e-6,
        'growth_rate': 500.0,
        'frequency': 5000.0,
        'disturbance': disturbance_configs[args.disturbance]
    }
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("ALCYONE SIL Simulator")
    print("=" * 60)
    print(f"Duration: {args.duration*1000:.0f} ms")
    print(f"Disturbance: {args.disturbance}")
    print(f"DMD Model: {args.dmd_model}")
    print()
    
    # Run simulation
    sim, metrics = run_sil_simulation(config)
    
    # Print results
    print("\n" + "=" * 60)
    print("SIL SIMULATION RESULTS")
    print("=" * 60)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    # Save metrics
    with open(output_dir / 'sil_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    
    # Save full history (compressed) - ensure all values are real
    def to_real(x):
        if isinstance(x, (list, tuple)):
            return [to_real(v) for v in x]
        elif isinstance(x, dict):
            return {k: to_real(v) for k, v in x.items()}
        elif isinstance(x, np.ndarray):
            return np.real(x).tolist()
        elif isinstance(x, (np.integer, np.floating)):
            return float(np.real(x))
        elif isinstance(x, complex):
            return float(np.real(x))
        else:
            return x
    
    history_compressed = {
        'time': to_real(sim.history['time']),
        'true_modes': to_real(sim.history['true_modes']),
        'observed_modes': to_real([a.tolist() for a in sim.history['observed_modes']]),
        'coil_currents': to_real([u.tolist() for u in sim.history['coil_currents']]),
        'control_effort': to_real(sim.history['control_effort']),
        'suppressed': to_real(sim.history['suppressed'])
    }
    with open(output_dir / 'sil_history.json', 'w') as f:
        json.dump(history_compressed, f)
    
    # Plot
    if args.plot:
        sim.plot_results(str(output_dir / 'sil_plots.png'))
    
    print(f"\nResults saved to {output_dir}/")
    
# Pass/fail for CI
    if metrics['suppression_rate'] > 0.9 and metrics['false_trigger_rate'] < 0.05:
        print("\nSIL PASSED: Suppression >90%, False triggers <5%")
        return 0
    else:
        print("\nSIL FAILED: Check suppression/false trigger rates")
        return 1


if __name__ == '__main__':
    import sys
    sys.exit(main())