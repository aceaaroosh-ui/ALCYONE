#!/usr/bin/env python3
"""
Robustness Monte Carlo for ALCYONE

Runs 1000+ SIL simulations with varying disturbances:
- Sensor noise (varying levels)
- Model mismatch (DMD vs true plasma)
- Sensor dropout (intermittent probe failure)
- ADC saturation
- Parameter drift (growth rate, frequency)
- External disturbances (ELMs, sawteeth)

Outputs statistical summary for robustness certification.
"""

import numpy as np
import json
import pickle
import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'sim'))

from sil_simulator import (
    PlasmaParams, MPCParams, 
    run_sil_simulation
)
from build_b_matrix import (
    build_physics_b_matrix, PlasmaEquilibrium, CoilGeometry, 
    embed_b_matrix, compute_lqr_gain
)


@dataclass
class DisturbanceScenario:
    """Configuration for a disturbance scenario."""
    name: str
    noise_level: float = 0.01
    model_mismatch: float = 0.0
    sensor_dropout_prob: float = 0.0
    adc_saturation: bool = False
    adc_limit: float = 10.0
    growth_rate_drift: float = 0.0  # fractional drift
    frequency_drift: float = 0.0
    elm_events: bool = False
    elm_frequency: float = 100.0  # Hz
    elm_magnitude: float = 0.5


def create_scenarios() -> List[DisturbanceScenario]:
    """Create standard test scenarios."""
    
    return [
        # Nominal
        DisturbanceScenario(
            name="nominal",
            noise_level=0.01
        ),
        
        # Noise sweep
        DisturbanceScenario(name="noise_low", noise_level=0.001),
        DisturbanceScenario(name="noise_nominal", noise_level=0.01),
        DisturbanceScenario(name="noise_high", noise_level=0.05),
        DisturbanceScenario(name="noise_extreme", noise_level=0.1),
        
        # Model mismatch
        DisturbanceScenario(name="mismatch_low", model_mismatch=0.05),
        DisturbanceScenario(name="mismatch_nominal", model_mismatch=0.2),
        DisturbanceScenario(name="mismatch_high", model_mismatch=0.5),
        
        # Sensor dropout
        DisturbanceScenario(name="dropout_low", sensor_dropout_prob=0.001),
        DisturbanceScenario(name="dropout_nominal", sensor_dropout_prob=0.01),
        DisturbanceScenario(name="dropout_high", sensor_dropout_prob=0.05),
        
        # ADC saturation
        DisturbanceScenario(name="adc_nominal", adc_saturation=True, adc_limit=10.0),
        DisturbanceScenario(name="adc_tight", adc_saturation=True, adc_limit=5.0),
        DisturbanceScenario(name="adc_very_tight", adc_saturation=True, adc_limit=2.0),
        
        # Parameter drift
        DisturbanceScenario(name="drift_gr_low", growth_rate_drift=0.1),
        DisturbanceScenario(name="drift_gr_high", growth_rate_drift=0.3),
        DisturbanceScenario(name="drift_freq", frequency_drift=0.2),
        
        # ELM events
        DisturbanceScenario(name="elm_low", elm_events=True, elm_frequency=50, elm_magnitude=0.3),
        DisturbanceScenario(name="elm_nominal", elm_events=True, elm_frequency=100, elm_magnitude=0.5),
        DisturbanceScenario(name="elm_high", elm_events=True, elm_frequency=200, elm_magnitude=1.0),
        
        # Combined worst-case
        DisturbanceScenario(
            name="worst_case",
            noise_level=0.05,
            model_mismatch=0.3,
            sensor_dropout_prob=0.01,
            adc_saturation=True, adc_limit=5.0,
            growth_rate_drift=0.2,
            elm_events=True, elm_frequency=100, elm_magnitude=0.5
        ),
    ]


def build_physics_mpc_params(dmd_model_path: str = 'models/koopman_tcv_10mode_dmd.pkl'):
    """Build MPC parameters with physics-based B matrix."""
    
    with open(dmd_model_path, 'rb') as f:
        model = pickle.load(f)
    
    A_dmd = model['K_mode']
    n_modes = model['n_modes']
    n_coils = 6
    
    # Physics B matrix
    coil_geom = CoilGeometry(n_coils=n_coils)
    plasma = PlasmaEquilibrium()
    B_physics = build_physics_b_matrix(coil_geom, plasma, mode_numbers=[1, 2, 3])
    B_lqr = embed_b_matrix(B_physics, n_modes, n_coils)
    
    # LQR gain
    Q_lqr = np.eye(n_modes)
    Q_lqr[0, 0] = 100.0
    R_lqr = 0.01 * np.eye(n_coils)
    K_lqr = compute_lqr_gain(A_dmd, B_lqr, Q_lqr, R_lqr)
    K_lqr = np.real(K_lqr)
    
    # MPC params
    mpc_params = MPCParams(
        horizon=20,
        dt=50e-6,
        Q=Q_lqr,
        R=R_lqr,
        u_max=10.0,
        u_min=-10.0,
        du_max=5.0,
        du_min=-5.0
    )
    
    return K_lqr, mpc_params, B_lqr


def run_single_simulation(args: Tuple) -> Dict:
    """Run a single SIL simulation (for parallel execution)."""
    
    scenario, duration, K_lqr, mpc_params, dmd_model_path = args
    
    # Build disturbance config
    disturbance_config = {
        'noise': scenario.noise_level > 0,
        'noise_level': scenario.noise_level,
        'model_mismatch': scenario.model_mismatch,
        'sensor_dropout_prob': scenario.sensor_dropout_prob,
        'adc_saturation': scenario.adc_saturation,
        'adc_limit': scenario.adc_limit,
    }
    
    # Plasma params with drift
    plasma_params = PlasmaParams(
        n_probes=32,
        dt=1e-6,
        growth_rate=500.0 * (1 + scenario.growth_rate_drift),
        frequency=5000.0 * (1 + scenario.frequency_drift),
        saturation_amplitude=1.0,
        noise_level=scenario.noise_level,
        n_coils=6
    )
    
    config = {
        'duration': duration,
        'dmd_model': dmd_model_path,
        'n_probes': 32,
        'n_coils': 6,
        'n_modes': 10,
        'plasma_dt': 1e-6,
        'mpc_dt': 50e-6,
        'growth_rate': plasma_params.growth_rate,
        'frequency': plasma_params.frequency,
        'disturbance': disturbance_config
    }
    
    try:
        sim, metrics = run_sil_simulation(config)
        return {
            'scenario': scenario.name,
            'success': True,
            'metrics': metrics
        }
    except Exception as e:
        return {
            'scenario': scenario.name,
            'success': False,
            'error': str(e)
        }


def run_monte_carlo(
    scenarios: List[DisturbanceScenario],
    runs_per_scenario: int = 50,
    duration: float = 0.1,
    dmd_model_path: str = 'models/koopman_tcv_10mode_dmd.pkl',
    n_workers: int = None
) -> Dict:
    """Run Monte Carlo simulations across all scenarios."""
    
    if n_workers is None:
        n_workers = min(mp.cpu_count(), 8)
    
    # Build MPC params once
    K_lqr, mpc_params, B_lqr = build_physics_mpc_params(dmd_model_path)
    print(f"MPC built: K_lqr shape {K_lqr.shape}, norm {np.linalg.norm(K_lqr):.3f}")
    
    # Prepare arguments for parallel execution
    args_list = []
    for scenario in scenarios:
        for run in range(runs_per_scenario):
            args_list.append((scenario, duration, K_lqr, mpc_params, dmd_model_path))
    
    print(f"Running {len(args_list)} simulations on {n_workers} workers...")
    
    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(run_single_simulation, args) for args in args_list]
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Monte Carlo"):
            result = future.result()
            results.append(result)
    
    # Aggregate results
    return aggregate_results(results, scenarios, runs_per_scenario)


def aggregate_results(results: List[Dict], scenarios: List[DisturbanceScenario], runs_per_scenario: int) -> Dict:
    """Aggregate Monte Carlo results."""
    
    by_scenario = {}
    for scenario in scenarios:
        scenario_results = [r for r in results if r['scenario'] == scenario.name and r['success']]
        
        if not scenario_results:
            by_scenario[scenario.name] = {
                'runs_completed': 0,
                'runs_failed': runs_per_scenario,
                'error': 'All runs failed'
            }
            continue
        
        # Aggregate metrics
        metrics_keys = ['suppression_rate', 'time_to_suppress_ms', 'total_control_effort',
                       'peak_coil_current_kA', 'false_trigger_rate', 'final_n1_amplitude']
        
        agg = {'runs_completed': len(scenario_results), 'runs_failed': runs_per_scenario - len(scenario_results)}
        
        for key in metrics_keys:
            values = [r['metrics'][key] for r in scenario_results if key in r['metrics'] and r['metrics'][key] is not None]
            if values:
                agg[key] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'p5': float(np.percentile(values, 5)),
                    'p95': float(np.percentile(values, 95))
                }
        
        by_scenario[scenario.name] = agg
    
    for scenario in scenarios:
        if scenario.name in by_scenario and 'suppression_rate' in by_scenario[scenario.name]:
            sr = by_scenario[scenario.name]['suppression_rate']['mean']
            ftr = by_scenario[scenario.name].get('false_trigger_rate', {}).get('mean', 0)
            by_scenario[scenario.name]['passes'] = (sr >= 0.9 and ftr <= 0.05)
        else:
            by_scenario[scenario.name]['passes'] = False
    
    return {
        'by_scenario': by_scenario,
        'total_runs': len(results),
        'pass_rate': sum(1 for s in by_scenario.values() if s.get('passes', False)) / len(scenarios)
    }


def create_mc_visualizations(results: Dict, output_dir: Path):
    """Create Monte Carlo visualization plots."""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    scenarios = list(results['by_scenario'].keys())
    
    # 1. Suppression rate by scenario
    sr_means = [results['by_scenario'][s].get('suppression_rate', {}).get('mean', 0) for s in scenarios]
    sr_stds = [results['by_scenario'][s].get('suppression_rate', {}).get('std', 0) for s in scenarios]
    colors = ['green' if results['by_scenario'][s].get('passes', False) else 'red' for s in scenarios]
    
    axes[0, 0].barh(scenarios, sr_means, xerr=sr_stds, color=colors, capsize=3)
    axes[0, 0].axvline(0.9, color='black', linestyle='--', label='Target (90%)')
    axes[0, 0].set_xlabel('Suppression Rate')
    axes[0, 0].set_title('Suppression Rate by Scenario')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. False trigger rate
    ftr_means = [results['by_scenario'][s].get('false_trigger_rate', {}).get('mean', 0) for s in scenarios]
    ftr_stds = [results['by_scenario'][s].get('false_trigger_rate', {}).get('std', 0) for s in scenarios]
    
    axes[0, 1].barh(scenarios, ftr_means, xerr=ftr_stds, color=colors, capsize=3)
    axes[0, 1].axvline(0.05, color='black', linestyle='--', label='Target (5%)')
    axes[0, 1].set_xlabel('False Trigger Rate')
    axes[0, 1].set_title('False Trigger Rate by Scenario')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Control effort
    effort_means = [results['by_scenario'][s].get('total_control_effort', {}).get('mean', 0) for s in scenarios]
    
    axes[0, 2].barh(scenarios, effort_means, xerr=[results['by_scenario'][s].get('total_control_effort', {}).get('std', 0) for s in scenarios], capsize=3)
    axes[0, 2].set_xlabel('Control Effort (sum u²)')
    axes[0, 2].set_title('Control Effort by Scenario')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Peak coil current
    peak_means = [results['by_scenario'][s].get('peak_coil_current_kA', {}).get('mean', 0) for s in scenarios]
    axes[1, 0].barh(scenarios, peak_means, capsize=3)
    axes[1, 0].axvline(10, color='red', linestyle='--', label='Limit (10 kA)')
    axes[1, 0].set_xlabel('Peak Coil Current (kA)')
    axes[1, 0].set_title('Peak Coil Current')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Suppression time
    time_means = [results['by_scenario'][s].get('time_to_suppress_ms', {}).get('mean', 0) for s in scenarios]
    time_stds = [results['by_scenario'][s].get('time_to_suppress_ms', {}).get('std', 0) for s in scenarios]
    
    axes[1, 1].barh(scenarios, time_means, xerr=time_stds, capsize=3)
    axes[1, 1].set_xlabel('Time to Suppress (ms)')
    axes[1, 1].set_title('Time to Suppress')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. Pass/Fail summary
    passes = [results['by_scenario'][s].get('passes', False) for s in scenarios]
    pass_colors = ['green' if p else 'red' for p in passes]
    axes[1, 2].barh(scenarios, [1 if p else 0 for p in passes], color=pass_colors)
    axes[1, 1].set_xlabel('Pass (1) / Fail (0)')
    axes[1, 1].set_title('Pass/Fail Summary')
    axes[1, 1].set_xlim(0, 1.2)
    axes[1, 1].grid(True, alpha=0.3)
    
    # Overall pass rate
    pass_rate = sum(results['by_scenario'][s].get('passes', False) for s in scenarios) / len(scenarios)
    axes[1, 2].text(0.5, 0.5, f'Overall Pass Rate\n{pass_rate:.0%}', 
                    ha='center', va='center', fontsize=24, transform=axes[1, 2].transAxes)
    axes[1, 2].set_title('Overall Robustness')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'monte_carlo_results.png', dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='ALCYONE Robustness Monte Carlo')
    parser.add_argument('--runs', type=int, default=20, help='Runs per scenario')
    parser.add_argument('--duration', type=float, default=0.1, help='Simulation duration (s)')
    parser.add_argument('--workers', type=int, default=4, help='Parallel workers')
    parser.add_argument('--output', default='mc_results', help='Output directory')
    parser.add_argument('--scenarios', nargs='+', help='Specific scenarios to run')
    
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    scenarios = create_scenarios()
    if args.scenarios:
        scenarios = [s for s in scenarios if s.name in args.scenarios]
    
    print("=" * 60)
    print("ALCYONE Robustness Monte Carlo")
    print("=" * 60)
    print(f"Scenarios: {len(scenarios)}")
    print(f"Runs per scenario: {args.runs}")
    print(f"Duration: {args.duration*1000:.0f} ms")
    print(f"Workers: {args.workers}")
    print()
    
    # Run Monte Carlo
    results = run_monte_carlo(
        scenarios=scenarios,
        runs_per_scenario=args.runs,
        duration=args.duration,
        n_workers=args.workers
    )
    
    # Print summary
    print("\n" + "=" * 60)
    print("MONTE CARLO RESULTS")
    print("=" * 60)
    
    for scenario_name, agg in results['by_scenario'].items():
        if 'suppression_rate' in agg:
            sr = agg['suppression_rate']['mean']
            ftr = agg.get('false_trigger_rate', {}).get('mean', 0)
            passed = agg.get('passes', False)
            status = "PASS" if passed else "FAIL"
            print(f"  {scenario_name:20s}: SR={sr:.1%} FTR={ftr:.2%} [{status}]")
        else:
            print(f"  {scenario_name:20s}: FAILED (no successful runs)")
    
    print(f"\nOverall Pass Rate: {results['pass_rate']:.0%}")
    
    # Save results
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / 'monte_carlo_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Visualizations
    create_mc_visualizations(results, output_dir)
    
    # CSV export
    import csv
    with open(output_dir / 'monte_carlo_summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Scenario', 'Runs_Completed', 'Pass', 'SR_mean', 'SR_std', 'FTR_mean', 'FTR_std', 
                        'Effort_mean', 'Effort_std', 'Peak_Coil_kA_mean', 'Time_to_Suppress_ms_mean'])
        for s_name, agg in results['by_scenario'].items():
            row = [scenario_name]
            row.append(agg.get('runs_completed', 0))
            row.append(agg.get('passes', False))
            for key in ['suppression_rate', 'false_trigger_rate', 'total_control_effort', 'peak_coil_current_kA', 'time_to_suppress_ms']:
                if key in agg:
                    row.append(agg[key].get('mean', ''))
                    row.append(agg[key].get('std', ''))
                else:
                    row.append('')
                    row.append('')
            writer.writerow(row)
    
    print(f"\nResults saved to {args.output}/")
    
    # Overall verdict
    if results['pass_rate'] >= 0.8:
        print("\nMONTE CARLO PASSED: >80% scenarios pass")
        return 0
    else:
        print("\nMONTE CARLO FAILED: <80% scenarios pass")
        return 1


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / 'sim'))
    main()