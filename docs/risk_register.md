# ALCYONE Risk Register

**Project**: FPGA-Accelerated Plasma Disruption Avoidance (Space Stone)
**Version**: 1.0
**Date**: 2026-08-31

---

## Risk Matrix

| ID | Risk | Likelihood | Impact | Score | Mitigation | Owner | Status |
|----|------|------------|--------|-------|------------|-------|--------|
| R1 | **Physics B matrix uncontrollable** | High | Critical | 25 | Redesign B matrix with VALEN/IDEAL MHD; add synthetic aperture coil geometry | Plasma Control | 🔴 Active |
| R2 | **MPC latency exceeds 500µs** | Low | Critical | 10 | AIE pipeline optimization; fallback to PL kernel; latency profiling in CI | FPGA | 🟢 Monitored |
| R3 | **DMD model fails on real TCV data** | Medium | High | 15 | Domain adaptation pipeline; fallback to linear MPC; online retraining | ML/Control | 🟢 Monitored |
| R4 | **ADC/DAC radiation damage** | Low | High | 8 | Rad-hard components (Versal qualified); SEU scrubbing; TMR on critical paths | FPGA/HW | 🟢 Designed In |
| R5 | **TCV shot database access denied** | Medium | High | 15 | Synthetic data validation; NSTX/DIII-D fallback; early NDA engagement | PM | 🟡 In Progress |
| R6 | **Versal VCK190 supply chain** | Low | Medium | 4 | Dual-source (Xilinx/AMD); early PO; emulator backup (VCK190 eval board) | PM | 🟢 Ordered |
| R7 | **acados real-time feasibility** | Medium | Medium | 9 | Pre-generate C code; explicit MPC fallback; benchmark in CI | Control | 🟢 In CI |
| R8 | **Coil driver thermal overload** | Low | High | 8 | Current limiting in firmware; thermal monitoring; interlock | FPGA/HW | 🟢 Designed In |
| R9 | **Model mismatch >30%** | Medium | High | 15 | Tube MPC with adaptive tube; online model update trigger; fallback gain | Control | 🟢 In Design |
| R10 | **FPGA bitstream corruption** | Very Low | Critical | 5 | ECC on configuration memory; golden bitstream watchdog; SEU mitigation | FPGA | 🟢 Designed In |
| R11 | **Clock domain crossing metastability** | Low | High | 6 | CDC verification (SpyGlass); async FIFOs; multi-flop synchronizers | FPGA | 🟢 In RTL |
| R12 | **NoC congestion at 1MHz probe rate** | Low | Medium | 4 | QoS priority for probe stream; bandwidth reservation; backpressure | FPGA/NoC | 🟢 Analyzed |
| R13 | **LQR gain too weak (B matrix rank)** | High | Critical | 25 | Physics-based B redesign; VALEN coupling; synthetic aperture coils | Plasma/Control | 🔴 Active |
| R14 | **DMD model retraining latency** | Medium | Medium | 9 | Incremental SVD update; GPU-accelerated retraining; <1s target | ML | 🟢 In Design |
| R15 | **Supply chain: AMD Versal qualification** | Low | Medium | 4 | Early engagement with AMD; alternative Xilinx UltraScale+ fallback | PM | 🟢 In Progress |

---

## Risk Summary

| Category | Count | Active High/Critical |
|----------|-------|---------------------|
| Physics/Control | 4 | 2 (R1, R13) |
| FPGA/Hardware | 6 | 0 |
| ML/Software | 3 | 0 |
| Program/Project | 3 | 1 (R5) |
| **Total** | **15** | **3** |

---

## Top 3 Risks Detail

### R1/R13: Physics B Matrix Uncontrollable (COMBINED)
**Root Cause**: Simplified coil coupling model (sin(n·φ) toroidal only) yields rank-1 controllability for n=1 mode.
**Evidence**: Monte Carlo shows 56-84% suppression (target >90%). Random B matrix achieves better suppression.
**Fix**: 
1. Use VALEN/IDEAL MHD for coil→plasma coupling
2. Add poloidal field coils for n=1 access
3. Synthetic aperture: 6 toroidal × 4 poloidal = 24 coils
**Timeline**: Week 2-3

### R3: DMD Model Fails on Real TCV Data
**Risk**: Domain gap between synthetic/TCV data and SPARC/ITER.
**Mitigation**: 
- Domain adaptation (CORAL) in training pipeline
- Online retraining with incremental SVD
- Fallback: linearized MPC with fixed gains
**Timeline**: Week 3 (after TCV data access)

### R5: TCV Shot Database Access
**Risk**: EPFL/TCV data sharing agreement delays.
**Mitigation**:
- NDA submitted Week 1
- Parallel: NSTX (PPPL), DIII-D (GA), EAST (ASIPP) data
- Synthetic data validated to 99% DMD accuracy
**Timeline**: Week 1-2

---

## Risk Burn-Down Plan

| Week | Target | Risks Addressed |
|------|--------|-----------------|
| 1 | B matrix redesign complete | R1, R13 |
| 2 | TCV data access + TCV validation | R3, R5 |
| 3 | Monte Carlo re-run with new B | R1, R13 |
| 4 | Hardware latency validation | R2, R7 |
| 5 | Risk register all 🟢 | All |

---

## Acceptance Criteria for Hardware Test

| Criterion | Threshold | Verification |
|-----------|-----------|--------------|
| End-to-end latency | < 500 µs | HW-in-loop test on VCK190 |
| Suppression rate (Monte Carlo) | > 90% | 1000 runs, 6 scenarios |
| False trigger rate | < 5% | 1000 runs |
| Peak coil current | < 10 kA | HW measurement |
| FPGA resource utilization | < 50% | Vivado report |
| Bitstream reliability | 0 upsets/24h | 24h burn-in |

---

## Sign-Off

| Role | Name | Date | Signature |
|------|------|------|-----------|
| Plasma Control Lead | | | |
| FPGA Lead | | | |
| ML/Control Lead | | | |
| Project Manager | | | |

---

*This risk register is a living document. Update weekly during active development.*