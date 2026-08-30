# ALCYONE — FPGA-Accelerated Plasma Disruption Avoidance

## Project Overview
**Infinity Stone: Space Stone** — Real-time adaptive magnetic confinement of plasma using FPGA-accelerated nonlinear MPC with learned Koopman operators. Achieves <500μs end-to-end latency for tearing mode suppression on TCV/SPARC/ITER.

## Build Commands
```bash
# Phase 1: Koopman Training (Python)
python src/koopman/generate_synthetic.py --output_dir data/synthetic --n_shots 50 --n_probes 32 --n_timesteps 2000
python src/koopman/prepare_tcv_data.py --shot_list data/synthetic/shot_list.txt --probe_locations data/synthetic/probe_locations.csv --output data/tcv_koopman_dataset.npz --preprocess detrend,normalize,outlier_remove
python src/koopman/train_dmd.py --data data/tcv_koopman_dataset.npz --n_modes 10 --output models/koopman_tcv_10mode.pkl
python src/koopman/validate.py --model models/koopman_tcv_10mode.pkl --test_shots data/tcv_koopman_dataset.npz

# Kill Criterion Gate
python probes/koopman_horizon.py --model models/koopman_tcv_10mode.pkl --threshold 5.0

# Testing
python -m pytest tests/ -v --cov=src --cov-report=term-missing
ruff check src/ tests/
mypy src/
```

## Project Structure
```
ALCYONE/
├── src/
│   ├── koopman/           # Phase 1: Koopman learning (Python)
│   │   ├── generate_synthetic.py
│   │   ├── prepare_tcv_data.py
│   │   ├── train_dmd.py     # DMD-based (replaces broken SINDy)
│   │   └── validate.py
│   ├── mpc/               # Phase 2: MPC design (Python → acados)
│   └── fpga/              # Phase 3: HLS/Vivado (C++)
├── data/synthetic/        # Generated TCV-like shots
├── models/                # Trained Koopman models
├── probes/                # Kill criterion CI gates
├── tests/                 # Unit + integration tests
└── vnv/                   # V&V dossier outputs
```

## ECC Skills Installed
- `python-patterns` — Pythonic idioms, type hints, PEP 8
- `python-testing` — pytest, TDD, fixtures, mocking, coverage
- `pytorch-patterns` — PyTorch training pipelines (for future NN Koopman)
- `e2e-testing` — Playwright patterns (for HIL validation)
- `documentation-lookup` — Context7 MCP for library docs
- `search-first` — Research before coding
- `security-review` — Security checklist
- `tdd-workflow` — Test-driven development (80%+ coverage)
- `codebase-onboarding` — Auto-generate project context
- `verification-loop` — Comprehensive verification before done
- `production-audit` — Production readiness checklist
- `git-workflow` — Branching, commits, merge vs rebase
- `github-ops` — Issue/PR management, CI/CD

## Phase 1 Status: Koopman Training
**Current**: SINDy pipeline broken (growth rates ~1e-11 vs expected 500 1/s)
**Fix**: Replace with exact DMD (Dynamic Mode Decomposition) — 5-line change
**Target**: Growth rates ~500 1/s on synthetic data, horizon >5ms

## Kill Criteria (CI Gates)
| Criterion | Probe | Threshold |
|-----------|-------|-----------|
| FPGA latency | `probes/koopman_horizon.py` | <500μs |
| Koopman horizon | `probes/koopman_horizon.py` | >5ms |
| Cross-shot suppression | `validate.py` | >90% on 1000 unseen shots |

## Next Steps
1. **Week 1**: Implement `train_dmd.py` (exact DMD), verify on synthetic data
2. **Week 2**: Request TCV shot database access, retrain on real data
3. **Week 3**: MPC design with acados, HLS kernel development
4. **Week 4**: FPGA integration, bitstream build, V&V dossier

## References
- BUILD_GUIDE.md — 19-week build plan with V&V
- PHASE1_STATUS.md — Detailed Phase 1 status
- infinity-stones/PORTFOLIO_SUMMARY.md — Full portfolio context