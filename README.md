# From Occluded Joints to Uncertain Stability: Turn-Aware Probabilistic Biomechanical Assessment of Parkinsonian Turning

![Status](https://shields.io)
![Python](https://shields.io)
![Domain](https://shields.io)
![Visibility](https://shields.io)

## Overview
Conventional pose-estimation pipelines evaluate reconstruction quality using spatial position metrics like Mean Per Joint Position Error (MPJPE). However, during complex axial movements such as **Parkinsonian turning**, monocular self-occlusion corrupts lower-limb velocity estimates even when reconstructed skeletons look visually smooth. Because dynamic balance metrics like the **Extrapolated Center of Mass (XCoM)** and **Margin of Stability (MoS)** scale directly with Center of Mass (CoM) velocity, hidden velocity lags can flip downstream clinical stability conclusions.

This repository implements a **turn-aware probabilistic state-estimation and biomechanical uncertainty propagation framework** designed to answer a critical clinical AI question:
> *Can turn-aware probabilistic reconstruction preserve velocity-dependent biomechanical stability measurements under structured joint occlusion, and can calibrated uncertainty estimates identify when clinical interpretations become unreliable?*

---

## Core Architecture & Contributions

1. **2-Mode Interacting Multiple Model (IMM) Turn Estimator**
   * Replaces brittle hard-switching phase thresholds with continuous probabilistic mode blending between **Linear Constant-Velocity (M₁)** and **Coordinated Turn / Rotational Pivot (M₂)** dynamics.
   * Incorporates visibility-aware measurement covariance \(R_{j,t}\), χ² Mahalanobis innovation gating, and bilateral limb-swap rejection.
2. **Monte Carlo Probabilistic Margin of Stability (MoS) Engine**
   * Bypasses non-differentiable polygon linearization traps by propagating state posterior samples \(\mathbf{x}_t^{(m)} \sim \mathcal{N}(\hat{\mathbf{x}}_t, P_t)\) through a soft-contact Base of Support (BoS) convex-hull mixture.
   * Outputs frame-wise boundary-crossing risk \(P(\text{MoS}_t < 0 \mid \mathbf{z}_{1:t})\), calibrated prediction intervals, and Continuous Ranked Probability Score (CRPS).
3. **Structured Monocular Failure Simulation & Clinical Robustness**
   * Evaluates **MoS Decision-Flip Rate** and **Freezer vs. Non-Freezer subgroup retention** across clean dropouts, temporal phantom lag, and contralateral ankle/knee swaps.

---

## Repository Structure

```text
turn-mos-probabilistic-pd/
├── data/                   # Local dataset storage (git-ignored; CARE-PD pickles)
├── models/
│   └── smpl/               # Neutral SMPL skeleton model (git-ignored; SMPL_NEUTRAL.pkl)
├── docs/                   # Architectural specs & pre-implementation risk mitigation
├── outputs/                # Generated figures, calibration curves, and metric logs
├── check_smpl.py           # Pure-NumPy SMPL forward kinematics & dataset verifier
├── run_48hr_gate.py        # 48-Hour feasibility gate (MPJPE vs. MoS Decision-Flip proof)
├── .gitignore              # Protects repo from >100MB restricted clinical/model binaries
└── README.md
```

---

## Datasets & Local Setup (Not Tracked in Git)

Due to clinical data licensing (`CC BY-NC-ND 4.0`) and GitHub file-size limits, datasets and body models must be placed locally before running experiments:

1. **CARE-PD Benchmark (`KUL-DT-T` & `E-LC` Turning Cohorts)**
   * Request access and download `KUL-DT-T_canonical.pkl` (100 Hz harmonized 3D SMPL gait/turn trials with `freezer` / `nonfreezer` labels) from [Hugging Face (`vida-adl/CARE-PD`)](https://huggingface.co) or Borealis Dataverse.
   * Place at: `data/KUL-DT-T_canonical.pkl`
2. **SMPL Neutral Skeleton (`v1.1.0`)**
   * Download `SMPL_python_v.1.1.0.zip` from [MPI SMPL](https://mpg.de), extract the neutral `.pkl` model, and place at:
   * `models/smpl/SMPL_NEUTRAL.pkl`
3. **External Monocular Video Validation (Optional Phase 2)**
   * De Souza et al. (2022) Turning-in-Place PD Video & IMU Dataset ([Figshare DOI](https://doi.org)) for empirical pose-detector failure profiling.

---

## Quickstart

```bash
# 1. Create virtual environment & install lightweight dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy scipy matplotlib

# 2. Verify pure-NumPy SMPL kinematics & KUL-DT-T trial metadata
python check_smpl.py

# 3. Run the 48-Hour Gate feasibility experiment
python run_48hr_gate.py
```

---

## Experimental Roadmap

- [x] **Phase 0:** Environment setup, pure-NumPy SMPL forward kinematics (Python 3.14 compatible), and `KUL-DT-T` 100 Hz axis verification.
- [ ] **Phase 1 (48-Hour Gate):** Empirical proof of low-MPJPE / high-MoS decision-flip under 0.5s mid-pivot occlusion (`run_48hr_gate.py`).
- [ ] **Phase 2:** 2-Mode IMM estimator + swap-aware Mahalanobis gating implementation.
- [ ] **Phase 3:** Vectorized Monte Carlo ($M=500$) MoS propagation & reliability calibration (Coverage, CRPS, Conformal intervals).
- [ ] **Phase 4:** Cross-cohort clinical subgroup retention (`KUL-DT-T` $\leftrightarrow$ `E-LC`) & manuscript preparation.

---

## License & Citation Note
**Confidential Research Repository** — All code and documentation are strictly private prior to peer-reviewed publication. Underlying clinical motion datasets remain subject to their respective institutional licenses (`CARE-PD` / MPI `SMPL`).
