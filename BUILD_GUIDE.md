# ALCYONE — Build Guide: FPGA Bitstream + V&V Dossier Delivery

## Overview
Build a qualified FPGA bitstream for tearing mode suppression on a specific tokamak (TCV, SPARC, ITER). This guide covers the internal V&V flow — the client receives the bitstream + V&V dossier.

---

## Phase 0: Prerequisites (Week 0)

### Hardware Access
- [ ] AMD Versal VCK190 development board (or client-target ACAP)
- [ ] High-voltage analog frontend (16-bit ADC/DAC, 1 MHz BW, ±10V)
- [ ] Mirnov coil simulator / TCV shot database access
- [ ] Coil driver test load (inductive, matches RMP coils)

### Software Environment
```bash
# Ubuntu 22.04 + AMD Vitis 2023.2 + Vivado 2023.2
# acados (custom build for embedded)
# Python 3.11 + JAX, numpy, scipy
# Julia 1.10 for Koopman learning

# Verify toolchain
vitis -version
vivado -version
acados --version
```

### Tokamak-Specific Inputs (Client Provides)
- [ ] Magnetic probe locations / coil geometry (CAD)
- [ ] Safety limits: max coil current, dI/dt, q-profile boundaries
- [ ] CODAC interface spec (data format, latency budget, watchdog)
- [ ] Shot database for training (TCV: 5000+ shots; SPARC: simulated)

---

## Phase 1: Koopman Model Training (Weeks 1-4)

### 1.1 Data Preparation
```bash
# TCV shot preprocessing
python src/koopman/prepare_tcv_data.py \
  --shot_list tcv_training_shots.txt \
  --probe_locations tcv_mirnov_geometry.csv \
  --output data/tcv_koopman_dataset.npz \
  --preprocess "detrend, normalize, outlier_remove"

# Output: N_shots × N_timesteps × N_probes tensor
```

### 1.2 SINDy Koopman Learning
```bash
# Train sparse Koopman model with physics constraints
python src/koopman/train_sindy.py \
  --data data/tcv_koopman_dataset.npz \
  --library "polynomial, trigonometric, rational" \
  --sparsity_threshold 0.01 \
  --physics_constraints "energy_conservation, Hamiltonian_structure" \
  --n_modes 50 \
  --output models/koopman_tcv_50mode.pkl

# Validate on held-out shots
python src/koopman/validate.py \
  --model models/koopman_tcv_50mode.pkl \
  --test_shots tcv_test_shots.txt \
  --metrics "mode_energy_capture, prediction_horizon, n=1_growth_rate"
```

### 1.3 Kill Criterion: Prediction Horizon
```bash
# Must achieve >5ms horizon for n=1 mode growth
python probes/koopman_horizon.py \
  --model models/koopman_tcv_50mode.pkl \
  --test_shots tcv_test_shots.txt \
  --mode "n=1" \
  --threshold 5e-3  # seconds

# Exit 0 = pass, 1 = fail
```

### 1.4 Cross-Machine Generalization (SPARC/ITER)
```bash
# Domain adaptation using simulated data
python src/koopman/domain_adapt.py \
  --source_model models/koopman_tcv_50mode.pkl \
  --target_sim sparc_sim_shots.npz \
  --method "CORAL" \
  --output models/koopman_sparc_50mode.pkl
```

---

## Phase 2: MPC Design & Code Generation (Weeks 5-8)

### 2.1 acados MPC Formulation
```bash
# Define tube-based robust MPC
python src/mpc/design_mpc.py \
  --koopman_model models/koopman_sparc_50mode.pkl \
  --horizon 20 \
  --dt 50e-6 \
  --constraints "q_min>1.0, coil_I_max, coil_dI_dt_max" \
  --tube_method "affine" \
  --output mpc/acados_mpc_sparc.json
```

### 2.2 C Code Generation
```bash
# Generate embedded C code from acados
cd mpc/
acados_build acados_mpc_sparc.json \
  --target "versal_ai_engine" \
  --precision "float32" \
  --output ../fpga/hls/mpc_kernels/

# Verify generated code
acados_test acados_mpc_sparc.json --test_vectors test_vectors.npz
```

### 2.3 HLS Kernel Development
```cpp
// fpga/hls/koopman_eval.cpp - Koopman evaluation kernel
#include "koopman_eval.h"
void koopman_eval(float* x, float* K, float* x_next, int n_modes) {
  #pragma HLS PIPELINE II=1
  // Matrix-vector multiply: x_next = K * x
  for (int i = 0; i < N_MODES; i++) {
    float sum = 0;
    for (int j = 0; j < N_MODES; j++) {
      sum += K[i*N_MODES + j] * x[j];
    }
    x_next[i] = sum;
  }
}
```

### 2.4 HLS Synthesis & Verification
```bash
# Synthesize Koopman + MPC kernels
vitis_hls -f fpga/hls/build_kernels.tcl

# Verify latency
vitis_hls -f fpga/hls/verify_latency.tcl
# Target: Koopman eval < 10μs, MPC solve < 200μs
```

---

## Phase 3: FPGA Integration & Bitstream Build (Weeks 9-14)

### 3.1 Platform Design (Vivado)
```tcl
# fpga/vivado/platform.tcl
create_bd_design "alcyone_platform"
# Add: Versal CIPS, NoC, AI Engines, PL, DDR4, GTY transceivers
# Connect: ADC/DAC (GTY), Coil drivers (GPIO), Mirnov probes (GPIO)
# Clocking: 100 MHz system, 500 MHz AI Engine, 200 MHz PL
```

### 3.2 AI Engine Graph
```cpp
// fpga/aie/alcyone_graph.cpp
#include <adf.h>
using namespace adf;

class AlcyoneGraph : public graph {
  kernel koopman_kernel;
  kernel mpc_kernel;
  // ... connections, buffers, ping-pong
};
```

### 3.3 Full Bitstream Build
```bash
# Complete Vitis flow
vitis -batch -source fpga/vitis/build_alcyone.tcl

# Outputs:
# - alcyone.bit (PL bitstream)
# - alcyone.elf (AI Engine binary)
# - boot.bin (full boot image)
# - xsa (hardware handoff for PetaLinux)
```

### 3.4 Kill Criterion: End-to-End Latency
```bash
# Hardware-in-loop latency measurement
cd fpga/validation/
./measure_latency --bitstream ../build/alcyone.bit \
  --adc_dac ../hw/analog_frontend \
  --input_signal "n=1_growing_mode.npz" \
  --n_trials 10000

# Must pass: p99 < 500μs (probe ADC → coil DAC)
```

---

## Phase 4: V&V Dossier Generation (Weeks 12-18)

### 4.1 Requirements Traceability
```bash
# Auto-generate RTM from requirements → tests
python src/vnv/generate_rtm.py \
  --requirements docs/requirements/ALCYONE_REQS.xlsx \
  --test_results fpga/validation/test_results/ \
  --output vnv/RTM_ALCYONE.xlsx
```

### 4.2 Unit Test Suite
```bash
# Run all unit tests (acados, SINDy, HLS kernels)
python -m pytest tests/unit/ -v --junitxml=vnv/unit_tests.xml
# Coverage target: >90% for MPC/koopman cores
```

### 4.3 Integration Tests (HIL)
```bash
# TCV shot replay on hardware
for shot in tcv_validation_shots.txt; do
  python tests/integration/replay_shot.py \
    --shot $shot \
    --bitstream fpga/build/alcyone.bit \
    --output vnv/hil/shot_${shot}/
done

# Metrics: suppression rate, false trigger rate, latency
python tests/integration/analyze_hil.py --data vnv/hil/
```

### 4.4 Fault Injection Tests
```bash
# IEC 61508 fault injection
python tests/fault_injection/run_fi.py \
  --bitstream fpga/build/alcyone.bit \
  --faults "stuck_at, bit_flip, timing_violation" \
  --n_injections 10000 \
  --output vnv/fault_injection/

# Safety goal: no unsafe coil current without watchdog trigger
```

### 4.5 DO-254 Artifacts
```bash
# Generate DO-254 compliant documentation
python src/vnv/generate_do254.py \
  --rtm vnv/RTM_ALCYONE.xlsx \
  --unit_tests vnv/unit_tests.xml \
  --hil_results vnv/hil/ \
  --fi_results vnv/fault_injection/ \
  --output vnv/DO254_Dossier/
```

---

## Phase 5: Client Delivery (Week 19)

### Deliverables Package
```
delivery/$CLIENT/
├── 01_FPGA_Artifacts/
│   ├── alcyone.bit                 # PL bitstream
│   ├── alcyone.elf                 # AI Engine binary
│   ├── boot.bin                    # Full boot image
│   ├── alcyone.xsa                 # XSA for PetaLinux
│   └── hls_kernels/                # HLS source (IP protection)
├── 02_V&V_Dossier/
│   ├── RTM_ALCYONE.xlsx
│   ├── Unit_Test_Report.xml
│   ├── HIL_Test_Report.pdf
│   ├── Fault_Injection_Report.pdf
│   └── DO254_Dossier/
├── 03_Integration_Package/
│   ├── CODAC_Interface_Library/    # C++ headers + lib
│   ├── Commissioning_Scripts/      # Gain scheduling, safety
│   ├── Model_Retraining_Pipeline/  # Python + scripts
│   └── Interface_Control_Document.pdf
├── 04_Configuration_Management/
│   ├── Build_Manifest.json         # Git SHA, tool versions
│   ├── Requirements_Baseline.pdf
│   └── Change_Log.md
└── 05_Onsite_Support_Plan.pdf
```

### Client Acceptance Tests (On-Site, Week 19-20)
```bash
# Client runs on their hardware
./acceptance_test.sh --bitstream alcyone.bit \
  --cocad_config client_codac.yaml \
  --test_shots client_acceptance_shots.txt

# Must pass:
# - Latency < 500μs on their hardware
# - Suppression on their validation shots
# - CODAC integration functional
```

---

## Kill Criteria Probes (CI/CD Gates)

```yaml
# .github/workflows/alcyone_build.yml
jobs:
  koopman_training:
    run: python probes/koopman_horizon.py --threshold 5e-3
  
  hls_latency:
    run: vitis_hls -f verify_latency.tcl && python probes/hls_latency.py --max 200e-6
  
  e2e_latency:
    run: ./measure_latency --bitstream build/alcyone.bit --threshold 500e-6
  
  hil_suppression:
    run: python probes/hil_suppression.py --min_rate 0.95
  
  false_triggers:
    run: python probes/false_triggers.py --max_rate 0.01
  
  fault_injection:
    run: python probes/fault_injection_safety.py
```

---

## Estimated Effort

| Role | Weeks | Notes |
|------|-------|-------|
| Plasma Control Engineer | 18 | Koopman, MPC, physics validation |
| FPGA Engineer (Vitis/HLS) | 16 | Bitstream, latency optimization |
| V&V Engineer (DO-254) | 12 | Dossier, fault injection, traceability |
| Integration Engineer | 8 | CODAC, commissioning, client site |
| **Total** | **19 weeks** | **~$250k internal cost** |

---

## Revenue Recognition
- 30% on bitstream delivery (Week 19)
- 40% on client acceptance tests (Week 20)
- 30% on 12-month maintenance (retraining, updates)

---

## Next Project Acceleration
- Koopman training pipeline → new tokamak in 2 weeks
- HLS kernel library → reuse across clients
- V&V framework → 80% reuse per new bitstream