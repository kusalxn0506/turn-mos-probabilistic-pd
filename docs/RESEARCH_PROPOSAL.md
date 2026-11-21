# Research Proposal: From Occluded Joints to Uncertain Stability
## Turn-Aware Probabilistic Biomechanical Assessment of Parkinsonian Turning

**Principal Investigator:** Kusal Nirmala  
**Affiliation:** Faculty of Computing, NSBM Green University (University of Plymouth BSc Artificial Intelligence Program), Sri Lanka  
**Repository:** `https://github.com/kusalxn0506/turn-mos-probabilistic-pd`  
**Status:** Active Implementation — Milestone 1 Validated (2-Mode Turn-Aware IMM Complete; Milestone 2 Monte Carlo MoS Engine Next)  
**Target Venues:** IEEE-Indexed Conferences (MERCon / ICARC) — Core Probabilistic Framework; International Biomedical Journal Extension (*IEEE JBHI* / *Journal of Biomechanics*)

---

## 1. Executive Summary & Scientific Motivation

Markerless computer vision has unlocked low-cost clinical movement analysis for Parkinson's disease (PD), yet its biomechanical trustworthiness breaks down precisely during the highest-risk maneuver in daily living: **180°–360° turning**. During a turn, the inner pivot limb frequently crosses behind the stance leg, inducing monocular self-occlusion. Rather than outputting clean missing values (`NaN`), real pose estimators exhibit **contralateral limb-swapping** (latching onto the visible stance leg with deceptive confidence $c_t \in [0.55, 0.75]$), temporal freezing, and abrupt re-acquisition jumps.

Conventional pose-reconstruction literature evaluates success primarily through spatial joint error (Mean Per Joint Position Error, **MPJPE**). However, dynamic balance metrics such as **Extrapolated Center of Mass ($\text{XCoM}$)** and **Medio-Lateral Margin of Stability ($\text{MoS}_{ML}$)** scale directly with Center of Mass velocity ($\dot{\mathbf{p}}_{\text{CoM}} / \omega_0$). Our 48-hour empirical feasibility gate on the CARE-PD `KUL-DT-T` cohort exposed a fundamental clinical failure mode we term the **MPJPE Paradox**:

> A reconstructed 3D skeleton can appear visually accurate at the full-body level ($\sim 25\text{ mm}$ Full-Body MPJPE) while harboring severe hidden velocity lag and re-acquisition spikes ($19.0\text{–}45.7\text{ cm/s}$), distorting $\text{MoS}_{ML}$ by $4.4\text{–}5.2\text{ cm}$ and falsely flipping patients across the dynamic stability boundary ($\text{MoS}_{ML} = 0$) on up to $55.6\%$ of re-acquisition frames.

**Central Research Question:**  
*Can a turn-aware probabilistic state estimator coupled with non-linear Monte Carlo stability propagation preserve velocity-dependent biomechanical stability estimates under realistic monocular self-occlusion, and can its calibrated uncertainty intervals reliably flag frames where clinical stability conclusions should not be trusted?*

---

## 2. Literature Gap & Novelty Positioning

Individual building blocks of markerless Parkinsonian gait analysis exist across recent literature, including Kalman/UKF-based PD occlusion recovery (*RecovGait*, Yeong et al., *Sensors*, 2025), 360° turning kinematics and Freezing of Gait (FoG) classification (Park et al., *JNER*, 2021; Gong et al., *Sensors*, 2023), deterministic $\text{XCoM}/\text{MoS}$ turning assessment, and emerging multi-view clinical gait uncertainty calibration (Donahue et al., *IEEE TBME*, 2026). Furthermore, CARE-PD itself includes engineered deterministic MoS features.

Accordingly, this study **explicitly avoids** incremental claims around generic pose repair or standalone FoG classifiers. Instead, it targets the under-explored intersection of **structured turning occlusion, kinematic uncertainty propagation into dynamic stability, and clinical decision-reliability**:

| Research Component | Existing Literature | Proposed Study Positioning |
| :--- | :--- | :--- |
| PD keypoint occlusion reconstruction | Established (e.g., RecovGait, 2025) | Extended via decoupled Pelvis/Limb 2-Mode IMM + Three-Tier Anti-Swap Gate |
| Deterministic $\text{XCoM}$ / $\text{MoS}$ during PD turning | Established (e.g., CARE-PD features) | Elevated to full posterior distributions $p(\text{MoS}_{t} \mid \mathbf{z}_{1:t})$ |
| Multi-view straight-gait uncertainty | Emerging (Donahue et al., *IEEE TBME*, 2026) | Specialized to **single-view occluded Parkinsonian turning** & non-smooth BoS boundaries |
| **Clinical stability decision-flip detection** | **Unestablished gap** | **Core Contribution:** Quantifying & flagging $\text{MoS}_{ML} = 0$ flips and FoG group-ranking retention |

---

## 3. Technical Architecture & Core Contributions

To satisfy rigorous double-blind peer review, three classic mathematical vulnerabilities were engineered out prior to implementation: (1) brittle hard-switching turn state machines, (2) non-differentiable first-order Jacobian linearization across discontinuous foot-support polygons, and (3) unrealistic clean-`NaN` occlusion masking.

### Contribution A — Decoupled 2-Mode Turn-Aware IMM with Three-Tier Anti-Swap Gating *(Implemented & Validated)*
Parkinsonian turning—particularly in Freezer (FoG) phenotypes—features start hesitation, festination, and *en bloc* axial rotation that cause rule-based phase classifiers to chatter. We formulate a continuous, threshold-free **2-Mode Interacting Multiple Model (IMM)** architecture operating in decoupled coordinates:

1. **Global Pelvis 2-Mode IMM (`run_pelvis_turn_imm`):** Tracks horizontal pelvis state $\mathbf{x}_p = [x, z, \dot{x}, \dot{z}, \psi, \omega_\psi]^T$ alongside a parallel vertical filter $(y, \dot{y})$.
   * **Mode 1 ($M_1$, Straight / Hesitation CV):** Equal linear agility ($\sigma_{\text{lin}} = 2.0\text{ m/s}^2$) paired with exponentially damped yaw rate ($\tau_\omega = 0.12\text{ s}$) so straight-walking hip sway never triggers false turn transitions.
   * **Mode 2 ($M_2$, Coordinated Turn EKF):** Nonlinear rotational velocity coupling with exact analytical $6 \times 6$ Jacobian $F_{\text{CT}}(\mathbf{x}_p)$ and sustained angular agility ($\sigma_{\text{ang}} = 3.5\text{ rad/s}^2$).
   * **Moment-Matched Uncertainty Inflation:** Posterior fusion combines modes via the law of total variance:
     $$P_t = \sum_{i=1}^{2} \mu_t^{(i)} \left[ P_t^{(i)} + (\hat{\mathbf{x}}_t^{(i)} - \hat{\mathbf{x}}_t)(\hat{\mathbf{x}}_t^{(i)} - \hat{\mathbf{x}}_t)^T \right]$$
     automatically inflating state covariance whenever turning hesitation creates ambiguity between walking and pivoting.

2. **Pelvis-Local Articulated 2-Mode IMM (`_run_local_joint_imm`):** Lower-limb chains ($\text{Hip} \to \text{Knee} \to \text{Ankle} \to \text{Foot}$) are transformed into the rotating pelvis frame via $R_y(\psi_t)^T$ so occluded limbs co-rotate naturally with the torso rather than drifting along world-space tangents.
   * Uses undamped constant-velocity prediction on visible frames (eliminating swing phase lag) and applies mode-specific viscous damping ($\tau_1 = 0.14\text{ s}$, $\tau_2 = 0.35\text{ s}$) plus anatomical bone-length arc projection strictly during gated coasting.
   * **Three-Tier Anti-Swap Gate:** Rejects deceptive high-confidence limb swaps via **(i)** Confidence threshold ($c_t < 0.35$), **(ii)** Anatomical bone-length tolerance ($>22\%$), contralateral proximity ($<9.5\text{ cm}$), and pelvis-local medial midline crossover checks, and **(iii)** **Mahalanobis Innovation Gating** ($d_{M,t}^2 = \boldsymbol{\nu}_t^T S_t^{-1} \boldsymbol{\nu}_t > \chi^2_{3,0.99} = 11.34$), followed by a brisk $50\text{ ms}$ exponential re-acquisition ramp.
   * **Exact Rigid-Body Transport Velocity:** Global joint velocities are reconstructed analytically without noisy finite differences:
     $$\mathbf{v}_{j,t} = \mathbf{v}_{p,t} + R_y(\psi_t)\dot{\mathbf{u}}_{j,t} + \omega_{\psi,t}\frac{dR_y}{d\psi}\mathbf{u}_{j,t}$$

### Contribution B — Vectorized Monte Carlo Soft-BoS Stability Propagation *(Milestone 2)*
Whole-body Center of Mass ($\mathbf{p}_{\text{CoM}}$) and velocity ($\dot{\mathbf{p}}_{\text{CoM}}$) are mapped linearly from exact **de Leva (1996)** anatomical segment mass fractions and longitudinal CoM ratios (including adjusted $0.682$ forearm+hand distal weighting for SMPL-22). Extrapolated CoM is computed as:
$$\text{XCoM}_t = \mathbf{p}_{\text{CoM},t} + \frac{\dot{\mathbf{p}}_{\text{CoM},t}}{\omega_0}, \qquad \omega_0 = \sqrt{\frac{g}{l}}$$

Because signed Euclidean distance to a 2D convex foot-support polygon $\partial \text{BoS}_t$ is piecewise nonlinear and non-differentiable—and because CARE-PD lacks force plates—analytic Jacobian propagation ($J_g P_t J_g^T$) fails near polygon boundaries. Instead, we propagate posterior uncertainty via **fast vectorized Monte Carlo particle sampling ($M = 500$ per frame)**:

1. Draw $M = 500$ coupled samples jointly from the pelvis posterior $(\hat{\mathbf{x}}_{p,t}, P_{p,t})$, vertical state, and local lower-limb posteriors $(\hat{\mathbf{u}}_{j,t}, P_{j,t})$, rotating each particle's limbs by its sampled heading $\psi_t^{(m)}$.
2. Compute smooth logistic foot-contact probabilities $p_{L,t}^{(m)}, p_{R,t}^{(m)} \in (0, 1)$ **per particle** from physical toe clearance and causal ankle speed, forming normalized soft support-mode weights ($w_{LR}^{(m)}, w_{L}^{(m)}, w_{R}^{(m)}$) so ankle occlusion automatically propagates into Base-of-Support uncertainty.
3. Evaluate exact empirical distributions for both **Medio-Lateral $\text{MoS}_{ML}$** (in the rotating pelvis frame) and **2D Polygon $\text{MoS}_{2D}$** to output:
   * Empirical medians and $90\% / 95\%$ prediction intervals.
   * Probabilistic instability risk: $\hat{P}(\text{MoS}_{ML,t} < 0 \mid \mathbf{z}_{1:t}) = \frac{1}{M}\sum_{m=1}^M \mathbb{I}(\text{MoS}_{ML,t}^{(m)} < 0)$.
   * Distribution-free **Subject-Level Split Conformal Calibration** (evaluated under cross-cohort shift if warranted by empirical coverage error).

### Contribution C — Clinical Interpretation Reliability & Decision-Flip Auditing *(Milestone 3)*
Rather than optimizing a generic FoG classifier, we audit whether occlusion distorts clinical biomechanical conclusions across Freezer vs. Non-Freezer cohorts:
* **Decision-Flip Rate & Flip-Detection AUROC:** Measures how often deterministic baselines silently cross $\text{MoS}_{ML} = 0$, and whether our predicted interval width / boundary entropy flags those exact corrupted frames.
* **Clinical Association Retention:** Evaluates whether subject-level stability rankings (Spearman $\rho$) and Freezer vs. Non-Freezer turning group differences (minimum turning $\text{MoS}_{ML}$, $\text{XCoM}$ variability, pivot velocity) remain statistically preserved under progressive observation loss.

---

## 4. Datasets, Corruption Protocol & Governance

### Primary Clinical Benchmark: CARE-PD (NeurIPS 2025)
CARE-PD provides anonymized 3D SMPL motion sequences (`pose`, `trans`, `fps`, clinical labels) with zeroed body-shape parameters (`beta`) for patient privacy. We isolate its two dedicated non-straight-walking cohorts:
* **`KUL-DT-T` (Primary Turning Cohort — Verified):** 29 participants, 763 total walking trials recorded at native **100 Hz** (confirmed via pickle metadata). Screening for turns $\ge 75^\circ$ with $\ge 2.2\text{ s}$ duration (ensuring a clean $0.75\text{ s}$ buffer on both sides of mid-pivot occlusion) yields **593 valid turning trials (265 Freezer | 328 Non-Freezer)**.
* **`E-LC` (Cross-Cohort Generalization):** 59 participants across medication states and FoG subtypes (to be verified for retained Turn-360° and TUG segments in Milestone 3).
* **Sampling-Rate Realism:** All final benchmarks will evaluate both native **100 Hz** laboratory kinematics and downsampled **30 Hz** sequences matching standard clinical monocular video.

### Realistic Corruption & External Failure Profiling
Because CARE-PD does not release raw RGB video, we explicitly label CARE-PD corruption tests as **controlled synthetic self-occlusion** and defeat the "inverse crime" via two safeguards:
1. **Temporally Coherent Crossover Corruption:** Far-side swing leg joints (Knee, Ankle, Foot) experience an initial confidence dip followed by an AR(1) spatial drift onto the contralateral stance leg with deceptive elevated confidence ($c_t \approx 0.65$), defeating naive confidence thresholding.
2. **External Real-Video Failure Profiling (Journal Extension):** Lower-limb turning videos synchronized with 128 Hz IMUs from *De Souza et al. (Frontiers in Neuroscience, 2022; 35 PD-FoG participants)* will be used strictly to profile real monocular pose-estimator failure distributions (dropout burst lengths, swap frequencies, frozen-pixel holds)—without claiming full-body 3D ground truth.

---

## 5. Preliminary Validated Results (Milestone 1 Gate)

Before proceeding to Monte Carlo propagation, our decoupled **2-Mode Turn-Aware IMM (`v1.1`)** was benchmarked against Offline Cubic Spline and Causal Constant-Velocity Kalman baselines under identical measurement noise ($\sigma_{\text{meas}} = 0.008\text{ m}$), identical 3-joint far-side leg occlusion ($0.50\text{ s}$ at smoothed peak turn rate + $0.20\text{ s}$ re-acquisition window), and strict subject stratification (**24 turning trials across 24 unique subjects** in `KUL-DT-T`):

| Method | Mode | Occluded MPJPE | CoM Vel RMSE (Occ / Reacq) | $\text{MoS}_{ML}$ MAE | $\text{MoS}_{ML}$ Flip% (Occ / Reacq) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Cubic Spline *(Clean Mask — Oracle)* | Offline | `34.4 mm` | `2.0 / 0.3 cm/s` | `0.78 cm` | `8.8% / 0.8%` |
| Cubic Spline *(Limb-Swap / Lag)* | Offline | `187.4 mm` | `31.4 / 45.7 cm/s` | `4.39 cm` | `30.8% / 10.6%` |
| CV-Kalman *(Clean Mask)* | Causal | `183.7 mm` | `7.1 / 4.3 cm/s` | `3.65 cm` | `28.2% / 30.2%` |
| CV-Kalman *(Limb-Swap / Lag)* | Causal | `180.9 mm` | `7.6 / 19.0 cm/s` | `5.24 cm` | `28.4% / 55.6%` |
| **Turn-IMM (Ours — Clean Mask)** | **Causal** | **`114.5 mm`** | **`4.3 / 2.2 cm/s`** | **`2.90 cm`** | **`24.0% / 32.9%`** |
| **Turn-IMM (Ours — Limb-Swap / Lag)** | **Causal** | **`128.2 mm`** | **`5.1 / 3.4 cm/s`** | **`3.08 cm`** | **`23.8% / 33.1%`** |

**Key Validated Takeaways:**
* **Offline Spline Fails Catastrophically Under Realistic Swaps:** Once deceptive limb-swaps slip past confidence thresholds, Cubic Spline degrades to `187.4 mm` Occ MPJPE and `45.7 cm/s` re-acquisition velocity error.
* **Near-Oracle Swap Immunity:** Against Causal CV-Kalman under Limb-Swap, our 2-Mode Turn-IMM cuts Occluded MPJPE by **29.1%** (`180.9` $\to$ `128.2 mm`), slashes re-acquisition CoM velocity RMSE by **82.1%** (`19.0` $\to$ `3.4 cm/s`), reduces $\text{MoS}_{ML}$ MAE by **41.2%** (`5.24` $\to$ `3.08 cm`), and drops re-acquisition lateral stability flips by **22.5 percentage points** (`55.6%` $\to$ `33.1%`)—nearly matching its own Clean-Mask oracle performance (`3.08 cm` vs. `2.90 cm`).
* **Motivation for Milestone 2:** The remaining ~24% causal flip rate during blind 0.50 s pivot occlusion represents irreducible physical observability limits—confirming why propagating $P_t$ into calibrated $\text{MoS}_{ML}$ uncertainty intervals (`src/mc_mos.py`) is clinically essential.

---

## 6. Experimental Evaluation Plan & Metrics

1. **Experiment 1 — Full-Cohort Structured Occlusion Stress Test (`N = 593` `KUL-DT-T` turns at 100 Hz & 30 Hz):** Sweep occlusion durations ($0.17\text{ s}\text{–}0.83\text{ s}$), Clean Mask vs. Limb-Swap/Lag vs. View-Dependent Self-Occlusion, comparing Spline, Savitzky–Golay, One Euro, CV-Kalman, UKF, and 2-Mode Turn-IMM.
2. **Experiment 2 — Probabilistic Calibration & Uncertainty Quality:** Evaluate 90%/95% Prediction Interval Coverage Probability (PICP), Mean Prediction Interval Width (MPIW), Continuous Ranked Probability Score (CRPS), reliability diagrams for $\hat{P}(\text{MoS}_{ML} < 0)$, and **Flip-Detection AUROC** (evaluating how well predictive uncertainty flags boundary flips).
3. **Experiment 3 — Clinical Subgroup Retention & Ablation Study:** Audit Freezer vs. Non-Freezer turning differences under strict subject-level splits, run anthropometric sensitivity checks (perturbing de Leva mass fractions and pendulum length $l$ by $\pm 10\%$), and ablate the IMM components (Single-Mode CV vs. 2-Mode IMM; No Gate vs. Three-Tier Gate; Analytic Jacobian vs. Monte Carlo Soft-BoS).

---

## 7. Methodological Limitations & Clinical Scope

* **Model-Derived Indicator, Not Fall Probability:** $\hat{P}(\text{MoS}_{ML} < 0 \mid \mathbf{z}_{1:t})$ quantifies *kinematic boundary-crossing likelihood under measurement uncertainty*; it must never be interpreted as an absolute clinical fall probability.
* **Anonymized Anthropometry & No Force Plates:** Because CARE-PD zeros `beta` shape parameters and omits ground-reaction forces, segment masses follow de Leva (1996) averages and foot contact is modeled probabilistically with explicit sensitivity analysis.
* **Research Disclaimer:** All software and findings are strictly for academic biomechanics research and computational validation, not for clinical diagnosis or treatment.

---

## 8. Execution Roadmap

- [x] **Gate Phase:** Pure-NumPy SMPL forward kinematics, `KUL-DT-T` turning audit (593 valid trials), MPJPE Paradox verification.
- [x] **Milestone 1:** Reviewer-hardened de Leva/Soft-BoS engine (`src/kinematics.py`) + Decoupled 2-Mode Turn-Aware IMM (`src/imm_filter.py`) verified across 24 unique subjects.
- [ ] **Milestone 2:** Vectorized Monte Carlo Soft-BoS Uncertainty Engine (`src/mc_mos.py`) + Calibration, CRPS, & Flip-Detection AUROC evaluation (`run_probabilistic_eval.py`).
- [ ] **Milestone 3:** Full 593-trial `KUL-DT-T` + `E-LC` cross-cohort clinical retention analysis, 30 Hz clinical frame-rate stress test, ablation suite, and IEEE manuscript drafting.
