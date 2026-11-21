# From Occluded Joints to Uncertain Stability
### Turn-Aware Probabilistic Biomechanical Assessment of Parkinsonian Turning

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![NumPy / SciPy](https://img.shields.io/badge/Core-Pure%20NumPy%20%2F%20SciPy-013243.svg)](https://numpy.org/)
[![Dataset: CARE-PD](https://img.shields.io/badge/Benchmark-CARE--PD%20(KUL--DT--T)-brightgreen.svg)](https://huggingface.co/datasets/vida-adl/CARE-PD)
[![Status: Milestone 1 Complete](https://img.shields.io/badge/Milestone%201-2--Mode%20Turn--IMM%20Validated-success.svg)](#validated-milestone-1-results)

> **Core Scientific Question:** *Can we trust AI-derived dynamic stability metrics ($\text{XCoM}$ and Margin of Stability) during Parkinsonian turning when monocular self-occlusion corrupts lower-limb observations?*

Standard pose-estimation benchmarks judge tracking quality by spatial joint error (**MPJPE**). However, dynamic balance indicators scale directly with **Center of Mass velocity** ($\text{XCoM} = \text{CoM} + \dot{\text{CoM}}/\omega_0$). Our experiments on **593 clinical Parkinsonian turning trials** from the CARE-PD `KUL-DT-T` cohort reveal the **MPJPE Paradox**: visually plausible reconstructed skeletons can harbor severe velocity lag and re-acquisition spikes under realistic contralateral limb-swaps, falsely flipping patients across the Medio-Lateral stability boundary ($\text{MoS}_{ML} = 0$) on over **55%** of re-acquisition frames.

This repository implements a lightweight, CPU-native **Decoupled 2-Mode Turn-Aware Interacting Multiple Model (IMM) Filter** coupled with a **Vectorized Monte Carlo Soft-BoS Stability Engine** designed to preserve turning kinematics under occlusion and output calibrated stability uncertainty intervals.

---

## Visual Proof (Milestone 1 — Subject P008, `KUL-DT-T`)

![2-Mode Turn-Aware IMM Benchmark Comparison](outputs/imm_gate_comparison.png)

*During a 0.50 s mid-pivot contralateral limb-swap occlusion (red shading), both Offline Cubic Spline (blue) and Causal CV-Kalman (orange) are hijacked across $\text{MoS}_{ML} = 0$ into false-positive stability before suffering severe re-acquisition spikes (orange shading). The proposed **2-Mode Turn-Aware IMM** (green) detects the turn continuously via $\mu_2$ (top panel), rejects deceptive swapped observations via Three-Tier Mahalanobis/Anatomical gating, and tracks ground-truth lateral stability cleanly through recovery.*

---

## Validated Milestone 1 Results

Evaluated on a subject-stratified benchmark of **24 turning trials across 24 unique subjects** from `KUL-DT-T` (`100 Hz`), using identical 3-joint far-side leg occlusion (`0.50 s` at smoothed peak yaw rate + `0.20 s` re-acquisition window) and matched measurement noise ($\sigma_{\text{meas}} = 0.008\text{ m}$):

| Method | Type | Occluded MPJPE | CoM Vel RMSE *(Occ / Reacq)* | $\text{MoS}_{ML}$ MAE | $\text{MoS}_{ML}$ Flip% *(Occ / Reacq)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Cubic Spline *(Clean Mask — Oracle)* | Offline | `34.4 mm` | `2.0 / 0.3 cm/s` | `0.78 cm` | `8.8% / 0.8%` |
| Cubic Spline *(Limb-Swap / Lag)* | Offline | `187.4 mm` | `31.4 / 45.7 cm/s` | `4.39 cm` | `30.8% / 10.6%` |
| CV-Kalman *(Clean Mask)* | Causal | `183.7 mm` | `7.1 / 4.3 cm/s` | `3.65 cm` | `28.2% / 30.2%` |
| CV-Kalman *(Limb-Swap / Lag)* | Causal | `180.9 mm` | `7.6 / 19.0 cm/s` | `5.24 cm` | `28.4% / 55.6%` |
| **Turn-IMM (Ours — Clean Mask)** | **Causal** | **`114.5 mm`** | **`4.3 / 2.2 cm/s`** | **`2.90 cm`** | **`24.0% / 32.9%`** |
| **Turn-IMM (Ours — Limb-Swap / Lag)** | **Causal** | **`128.2 mm`** | **`5.1 / 3.4 cm/s`** | **`3.08 cm`** | **`23.8% / 33.1%`** |

### Key Highlights (Limb-Swap/Lag vs. Causal CV-Kalman)
* **−29.1%** Occluded-Joint MPJPE (`180.9 mm` $\to$ `128.2 mm`)
* **−82.1%** Re-acquisition CoM Velocity RMSE (`19.0 cm/s` $\to$ `3.4 cm/s`)
* **−41.2%** Medio-Lateral Margin of Stability MAE (`5.24 cm` $\to$ `3.08 cm`)
* **−22.5 pts** Re-acquisition clinical boundary flip rate (`55.6%` $\to$ `33.1%`), nearly matching Clean-Mask oracle performance (`3.08 cm` vs. `2.90 cm` MAE)

---

## System Architecture

1. **Biomechanics & Pure-NumPy SMPL Engine (`src/kinematics.py`)**
   * Dependency-free SMPL neutral forward kinematics (Python 3.14 compatible; bypasses legacy `chumpy`).
   * Exact **de Leva (1996)** segmental Center of Mass weighting mapped linearly onto SMPL-22 joints (including adjusted distal forearm+hand CoM ratio).
   * Smooth logistic foot-contact probabilities ($p_L, p_R$) over physical toe-plane floor height, driving a continuous **Soft Base-of-Support (BoS) Mixture** ($w_{LR}, w_L, w_R$) that eliminates hard binary support-switching artifacts.

2. **Decoupled 2-Mode Turn-Aware IMM (`src/imm_filter.py`)**
   * **Global Pelvis IMM:** Smoothly blends Mode 1 (Straight/Pause CV with exponentially damped yaw rate) and Mode 2 (Nonlinear Coordinated-Turn EKF with analytical $6 \times 6$ Jacobian), naturally inflating posterior covariance $P_t$ during turning hesitation via the IMM spread-of-means term.
   * **Pelvis-Local Articulated Limb IMM:** Tracks lower-limb chains in the rotating pelvis frame with coast-only viscous damping, anatomical bone-length arc projection, a **Three-Tier Anti-Swap Gate** (Confidence + Bone-Length/Contralateral/Midline Crossover + Mahalanobis $\chi^2_{3,0.99}$), and a 50 ms exponential re-acquisition ramp.
   * **Transport-Theorem Velocity Reconstruction:** Computes exact global velocities $\mathbf{v}_j = \mathbf{v}_p + R_y(\psi)\dot{\mathbf{u}}_j + \omega_\psi \frac{dR_y}{d\psi}\mathbf{u}_j$ and exports full pelvis + local posterior covariances for downstream probabilistic MoS propagation.

3. **Monte Carlo Probabilistic Stability Engine (`src/mc_mos.py` — *Milestone 2 In Progress*)**
   * Jointly samples $M = 500$ particles per frame from $(\hat{\mathbf{x}}_t, P_t)$ through sample-level soft foot polygons to output empirical $90\%/95\%$ intervals, $\hat{P}(\text{MoS}_{ML} < 0 \mid \mathbf{z}_{1:t})$, CRPS, and Flip-Detection AUROC.

---

## Repository Structure

```text
turn_mos_gate/
├── docs/
│   └── RESEARCH_PROPOSAL.md        # Full mathematical spec, novelty audit & experimental plan
├── src/
│   ├── __init__.py
│   ├── kinematics.py               # Pure-NumPy SMPL FK, de Leva CoM, Soft-BoS & Hof MoS
│   ├── imm_filter.py               # Decoupled 2-Mode Turn-Aware IMM + Three-Tier Anti-Swap Gate
│   └── mc_mos.py                   # [Milestone 2] Vectorized Monte Carlo MoS & calibration engine
├── outputs/
│   ├── gate_proof_plot.png         # Initial 48-hour feasibility proof (v1)
│   ├── gate_proof_plot_v2.png      # Reviewer-hardened soft-BoS & AR(1) swap baseline (v2)
│   └── imm_gate_comparison.png     # Milestone 1 Turn-IMM vs. Spline & CV-Kalman comparison
├── run_48hr_gate.py                # Subject-stratified baseline feasibility harness
├── run_imm_benchmark.py            # Milestone 1 Turn-IMM benchmark & diagnostic visualizer
├── data/                           # [Gitignored] Place CARE-PD pickles here (e.g., KUL-DT-T_canonical.pkl)
└── models/                         # [Gitignored] Place SMPL_NEUTRAL.pkl under models/smpl/
```

---

## Quickstart

### 1. Environment Setup
```bash
git clone [https://github.com/kusalxn0506/turn-mos-probabilistic-pd.git](https://github.com/kusalxn0506/turn-mos-probabilistic-pd.git)
cd turn-mos-probabilistic-pd
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib
```

### 2. Required External Assets (Not Redistributed)
Due to clinical data governance and SMPL licensing, dataset and body-model files are excluded from version control:
1. Download the `KUL-DT-T` cohort from the [CARE-PD Benchmark](https://huggingface.co/datasets/vida-adl/CARE-PD) and place `KUL-DT-T_canonical.pkl` inside `data/`.
2. Obtain `SMPL_NEUTRAL.pkl` from the [official SMPL portal](https://smpl.is.tue.mpg.de/) and place it at `models/smpl/SMPL_NEUTRAL.pkl`.

### 3. Run Benchmarks
```bash
# Run the reviewer-hardened baseline gate (Offline Spline vs. Causal CV-Kalman)
python run_48hr_gate.py

# Run Milestone 1 benchmark (2-Mode Turn-Aware IMM vs. baselines across 24 unique subjects)
python run_imm_benchmark.py
```

---

## Development Roadmap

- [x] **48-Hour Feasibility Gate:** Verified 593 turning trials ($\ge 75^\circ, \ge 2.2\text{ s}$) in `KUL-DT-T` and confirmed the MPJPE vs. MoS decision-flip paradox.
- [x] **Milestone 1 (`src/imm_filter.py`):** Implemented and tuned the decoupled 2-Mode Turn-Aware IMM + Three-Tier Anti-Swap Gate; validated across 24 unique subjects.
- [ ] **Milestone 2 (`src/mc_mos.py`):** Implement vectorized $M=500$ Monte Carlo MoS propagation, 90%/95% PICP calibration, CRPS, and Flip-Detection AUROC evaluation.
- [ ] **Milestone 3 (Full Clinical Study):** Scale to all 593 `KUL-DT-T` trials + `E-LC` cross-cohort validation, 30 Hz clinical frame-rate stress tests, Freezer vs. Non-Freezer association retention, and ablation tables.

---

## Citation & Disclaimer

If you reference this framework or benchmark methodology in academic work:

```bibtex
@misc{nirmala2026turnmos,
  author       = {Nirmala, Kusal},
  title        = {From Occluded Joints to Uncertain Stability: Turn-Aware Probabilistic Biomechanical Assessment of Parkinsonian Turning},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{[https://github.com/kusalxn0506/turn-mos-probabilistic-pd](https://github.com/kusalxn0506/turn-mos-probabilistic-pd)}}
}
```

> **Clinical Disclaimer:** This codebase is developed strictly for academic computational biomechanics research. Model-derived Margin of Stability distributions and boundary-crossing probabilities $\hat{P}(\text{MoS}_{ML} < 0)$ reflect kinematic uncertainty and are **not** clinical fall-risk diagnoses or medical advice.
