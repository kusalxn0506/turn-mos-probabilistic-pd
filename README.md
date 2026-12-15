<div align="center">

# From Occluded Joints to Uncertain Stability

### Strictly Causal Turn-Aware Probabilistic Biomechanics for Parkinsonian Turning

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pure NumPy / SciPy](https://img.shields.io/badge/Core-Pure%20NumPy%20%2F%20SciPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![CARE-PD Benchmark](https://img.shields.io/badge/CARE--PD-1%2C154%20Turns%20%7C%2084%20Subjects-16a34a)](https://huggingface.co/datasets/vida-adl/CARE-PD)
[![Causality Verified](https://img.shields.io/badge/Causality-Bit--Exact%200.0%20Leak-059669)](#benchmarks--full-statistical-audit)
[![Throughput](https://img.shields.io/badge/1--Core%20CPU-892%20Hz%20(29.7x%20RT)-6d28d9)](#benchmarks--full-statistical-audit)
[![Offline Tests](https://img.shields.io/badge/Offline%20Tests-9%2F9%20Passing-2563eb)](#quickstart)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b)](LICENSE)

*By **SWM Kusal Nirmala** · [Portfolio](https://kusalnirmala.pages.dev/)*

[Why This Matters](#why-this-matters) · [How It Works](#how-it-works) · [Visual Proofs](#visual-proofs) · [Benchmarks](#benchmarks--full-statistical-audit) · [Quickstart](#quickstart) · [Citation](#citation--disclaimer)

</div>

---

## Why This Matters

> **Without turn-aware kinematic filtering, mid-turn self-occlusion doesn't just add noise — during the pivotal turning window it collapses subject rankings and erases or distorts real mixed-effects clinical findings across two continents.**

Markerless 3D pose estimation is usually evaluated by spatial joint error (**MPJPE**). Dynamic balance during turning, however, scales directly with **Center of Mass velocity** through Hof's outer-lateral Margin of Stability ($\mathrm{XCoM}_t = \mathbf{c}_t + \dot{\mathbf{c}}_t / \omega_0$).

When a patient with Parkinson's disease executes a 180° turn in front of a fixed camera, one leg passes behind the other and pose estimators can momentarily swap left and right limbs. Across **1,154 optical-MoCap turning bouts and 84 unique subjects across two continents** (`KUL-DT-T`, Belgium and external `E-LC`, USA via CARE-PD), a strictly causal World Constant-Velocity (CV) Kalman filter ingests mid-pivot swaps as `22.0–26.1 cm/s` re-acquisition CoM velocity spikes (`47.6 cm/s` for non-causal offline splines) — collapsing subject stability rankings (`ρ = 0.256–0.456`) and erasing mixed-effects clinical associations inside the `0.7 s` occlusion window (`KUL-DT-T` Freezer vs. Non-Freezer LMM `p = 0.112`; `E-LC` 120 Hz Full `p = 0.068`, Paired-17 `p = 0.092`). Even a strong **Mahalanobis-Gated World CV** baseline equipped with Kalman track-reset and divergence recovery beats World CV-Kalman across all four rates (`3.83–4.63 cm`), yet still drifts off curved turns in World coordinates — erasing `KUL-DT-T` (`100 Hz` `p = 0.0808`), inflating `E-LC` slopes `3.0–3.9×`, and wiping out between-subject Mundlak severity (`p = 0.501–0.609`).

**Candid Camera Reality Check:** In a post-freeze rendered-video benchmark using off-the-shelf Google **MediaPipe Heavy** (`40` CARE-PD subjects, zero synthetic corruption), frozen **Turn-IMM does not beat raw MediaPipe on point accuracy** (`3.72 vs. 2.82 cm` 2-Cam; `7.57 vs. 7.52 cm` 1-Cam) — demonstrating that synthetic limb swaps overstate filtering gains and that unassisted single-camera video is bottlenecked by `12 cm` monocular depth drift — while calibrated LOSO conformal abstention retains clinical safety value by suppressing 2-Cam silent flips **`3.1×` (`0.68% → 0.22%`)** and flagging `35.0%` of under-constrained 1-Cam frames (`MPIW90 = 36.0 cm`).

### At-a-Glance Impact

| Evaluation Dimension | Baselines *(World CV / Resetting Maha-GCV)* | Proposed **Turn-IMM + Conformal MC** |
| :--- | :--- | :--- |
| **Occluded Turning MoS<sub>ML</sub> Error** *(2 Continents, 4 Rates)* | `5.07 – 7.75 cm` *(CV)* · `3.83 – 4.63 cm` *(Maha-GCV)* | **`1.59 – 2.80 cm`** *(−61%–70% vs. CV; −39%–59% vs. Maha-GCV)* |
| **Subject Ranking & Paired Drug-Response Fidelity** | `ρ = 0.256 – 0.456` *(CV)* · `0.219 – 0.591` *(GCV)* | **`ρ = 0.926 – 0.966`** · Paired **`Δρ = +0.870 – 0.963`** |
| **Mid-Pivot (`0.7 s`) Mixed-Effects LMM** *(KUL / E-LC)* | **Erased / Inflated** (`p = 0.112 / 0.081` KUL; `3.0–3.9×` E-LC) | **Preserved** (`p = 0.0095` KUL · `p = 2.5×10⁻⁵` E-LC) |
| **Clean-Turn False Gating & `±20%` Sensitivity** | World Maha-GCV `3.83–4.63 cm` MoCap / `0/40` video lockouts | **`0.00%` narrow-stance FP** · `0/20` `3.5 mm` AR(1) crossover · `±0.10 cm` |
| **Calibration, Causality & Single-Core Speed** | No uncertainty (`6.2%–10.1%` silent flips) | **`0.00% – 0.07%` safe flips** · `BSS +0.47–0.74` · **`1.12 ms/fr` (`892 Hz`)** |
| **Rendered-Video MediaPipe Heavy** *(`40` Subj, `2-Cam` / `1-Cam`)* | Raw-Causal `2.82 / 7.52 cm` · Resetting GCV `3.81 / 7.84 cm` | `3.72 / 7.57 cm` *(no point-MAE gain; **2-Cam flips `3.1×` lower**, 1-Cam flagged)* |

---

## How It Works

Every component is **100% strictly causal** (frame-by-frame streaming with bit-exact `0.0` future leakage) and runs in pure NumPy/SciPy on a single CPU core (`< 3.4%` of a 30 Hz frame budget):

```mermaid
flowchart LR
    A["1. 3D Pose Stream<br/>(Frame t only, 22 SMPL Joints)"] --> B["2. Pelvis-Local Turn-IMM<br/>(2P + 2L Modes · Zero-Lag Yaw Fusion<br/>+ Innovation-Coupled 3-Tier Anti-Swap Gate)"]
    B --> C["3. Vectorized M=500<br/>Monte Carlo Soft-BoS<br/>(3.0s Causal Floor & Pendulum → Hof MoS_ML)"]
    C --> D["4. Cluster-Weighted<br/>Split Conformal Gate<br/>(Zero-Straddling Abstention)"]
    D --> E["Safe Clinical MoS_ML<br/>or Flagged Uncertain Frame"]
```

1. **Pelvis-Local Rotating Frame + Zero-Lag Yaw Fusion:** Separates whole-body turning rotation from relative limb swing with exact rigid-body transport velocity — even under `10°` AR(1) pelvis-yaw jitter.
2. **Two-Stage `2×2` Turn-IMM + Innovation-Coupled 3-Tier Anti-Swap Gate:** Switches dynamically between straight/pivot pelvis modes and stance/swing limb modes while requiring kinematic innovation anomaly for high-confidence (`c >= 0.85`) medial/contralateral gating (`0.00%` false gating on clean narrow stances across both cohorts) and running a whole-leg contralateral CUSUM + 3-frame pre-drift rollback to defeat flat `conf = 0.95` swaps.
3. **Vectorized `M = 500` Monte Carlo Soft-BoS Engine:** Propagates full filter posterior covariance through the exact 12-segment de Leva (1996) → 22-joint linear CoM map, sampling-rate invariant `3.0 s` causal floor buffer, and Classical Hof outer-lateral MoS<sub>ML</sub> to emit calibrated instability probabilities `P(MoS_ML < 0)`.
4. **Equal-Subject-Weight Cluster-Weighted LOSO Conformal Abstention:** Accounts for subject-level clustering (Dunn et al., 2023) to achieve near-nominal target `90%` subject-averaged coverage (`89.8%` visible and `91.9%–92.3%` conservatively over-covered occluded on `KUL-DT-T`; `89.9%–90.0%` on `E-LC`; `89.6%–90.0%` on our post-freeze 40-subject MediaPipe rendered-video benchmark), flagging zero-straddling frames before silent stability sign-flips corrupt downstream decisions.

---

## Visual Proofs

### 1. Strictly Causal Conformal Hof Outer-Lateral MoS<sub>ML</sub> (Hero Proof)

![Strictly Causal Conformal Hof Outer-Lateral MoS](outputs/mc_probabilistic_mos.png)

*Across the `0.50 s` mid-pivot limb-swap occlusion (red shading), Causal CV-Kalman (dotted orange) plunges 20+ cm off ground truth, whereas strictly causal **Turn-IMM** (green) preserves the trajectory, widens its 90%/95% conformal bands, and triggers amber abstention flags solely around genuine boundary transitions (`0.7%` visible clip flags; `1.3%` across `KUL-DT-T`).*

### 2. Clinical Ranking Retention & Video-Rate Robustness (`KUL-DT-T`, `N = 593` Turns)

![Subject-Level Clinical Retention and Frame-Rate Robustness](outputs/study_clinical_retention.png)

*Left: Across all 27 `KUL-DT-T` subjects, Turn-IMM preserves individual turning stability near the identity line (`ρ = 0.966`, `MAE = 0.73 cm`) while CV-Kalman collapses (`ρ = 0.350`, `MAE = 6.30 cm`). Right: Accuracy holds from `100 Hz` MoCap (`1.59 cm`) down to `33.3 Hz` clinical video (`1.83 cm`).*

### 3. External Cross-Site Transfer (`KUL-DT-T` Belgium → `E-LC` USA, `N = 1,154` Turns)

![Two-Continent Generalization and Zero-Shot Reliability](outputs/cross_site_elc_validation.png)

*Transferred from Belgium (`KUL-DT-T`) to 57 US participants (`E-LC`, 561 turns) without site-specific parameter re-tuning across `120 Hz` (`2.66 vs. 7.75 cm`) and `30.0 Hz` (`2.80 vs. 7.11 cm`), with `ECE = 0.0026–0.0053` and `AUROC = 0.995–0.996`.*

### 4. Probabilistic Reliability & Safety Abstention (`KUL-DT-T`, LOSO Conformal)

![Calibration Reliability Diagram and Risk-Coverage Curve](outputs/study_calibration_and_abstention.png)

*Monte Carlo + LOSO conformal probabilities closely track empirical boundary exceedance (`ECE = 0.0101`, `BSS = +0.689` for `100 Hz` CW-LOSO) and suppress silent decision flips from `6.21%` (CV-Kalman) down to `0.04%–0.06%` via selective abstention.*

### 5. Component Ablation & Occlusion Duration Scaling (`0.25 s → 0.75 s`)

![Component Ablation and Occlusion Duration Stress Sweep](outputs/study_ablation_and_duration.png)

*Left: Removing the Tier-2 gate (`4.72 cm`) or switching to World coordinates (`3.84–5.38 cm`) degrades accuracy. Right: Resetting Mahalanobis-Gated World CV improves on CV-Kalman at `0.25–0.50 s` (`1.69 → 3.84 cm`) before rising to `6.89 cm` at `0.75 s` due to World-frame curved-turn drift, whereas Turn-IMM scales smoothly (`0.90 → 1.59 → 2.87 cm`).*

### 6. Post-Freeze Rendered-Video + MediaPipe Heavy Benchmark (`N = 40` Subjects, `5,290` Frames)

![Post-Freeze Rendered-Video MediaPipe Heavy Benchmark](outputs/rendered_pose_benchmark.png)

*Post-freeze evaluation (`TurnIMMOnlineTracker` frozen at commit `27eb262`) on 40 CARE-PD subjects (`20` KUL @ `33.3 Hz`, `20` E-LC @ `30.0 Hz`, `5,290` uniform-clothing SMPL frames, zero synthetic corruption; underlying subjects overlap Stage 1 while rendered videos and off-the-shelf detector errors are unseen) processed by Google **MediaPipe `PoseLandmarker Heavy`**. Left: Natural profile self-occlusion during 180° turns. Center: With track-reset fixed, all causal trackers stay stable (`0/40` catastrophic bouts), and frozen Turn-IMM does **not** beat raw MediaPipe on point accuracy (`3.72 vs. 2.82 cm` 2-Cam due to unscaled `R/Q` lag; `7.57 vs. 7.52 cm` 1-Cam where `121.5 mm` depth drift dominates). Right: Equal-subject-weight LOSO conformal calibration against ground truth hits `89.6% / 90.0%` coverage, slashes 2-Cam silent flips **`3.1×` (`0.68% → 0.22%`, `AUROC = 0.940`)**, and exposes 1-Cam monocular PnP (`MPIW90 = 36.0 cm`, `BSS = −0.124`, `35.0%` flagged) as clinically under-constrained.*

---

## Benchmarks & Full Statistical Audit

### Headline Summary Across Two Continents & Four Sampling Rates

| Cohort & Sampling Rate | Turns / Subj | World CV-Kalman MoS<sub>ML</sub> MAE (`ρ`) | Maha-Gated CV MoS<sub>ML</sub> MAE (`ρ`) | **Turn-IMM** MoS<sub>ML</sub> MAE (`ρ`) | Safe Flip% *(Raw → Guarded)* | `0.7 s` Clinical LMM Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`KUL-DT-T` 100 Hz** *(Belgium MoCap)* | `593 / 27` | `5.38 cm` (`0.350`) | `3.84 cm` (`0.228`) | **`1.59 cm`** (**`0.966`**) | `1.70% →` **`0.04%`** | Preserved (`p = 0.0095` vs. CV `0.112`) |
| **`KUL-DT-T` 33.3 Hz** *(Belgium Video)* | `593 / 27` | `5.07 cm` (`0.456`) | `3.83 cm` (`0.219`) | **`1.83 cm`** (**`0.937`**) | `2.12% →` **`0.06%`** | Preserved (`p = 0.0106` vs. CV `0.079`) |
| **`E-LC` 120 Hz** *(USA External)* | `561 / 57` | `7.75 cm` (`0.256`) | `4.63 cm` (`0.591`) | **`2.66 cm`** (**`0.963`**) | `0.29% →` **`0.00%`** | Preserved (`p = 2.5×10⁻⁵` vs. CV `0.068`) |
| **`E-LC` 30.0 Hz** *(USA External)* | `561 / 57` | `7.11 cm` (`0.302`) | `4.61 cm` (`0.562`) | **`2.80 cm`** (**`0.926`**) | `0.50% →` **`0.01%`** | Preserved (`p = 0.0074` vs. CV `0.063`*) |

*\*Paired-17 within-subject `E-LC` LMM at `30.0 Hz` (note: CV-Kalman retains `E-LC` Full `30 Hz` at `p = 0.0281` while losing Paired-17 `p = 0.063` and individual response `Δρ = −0.020`).*

---

<details>
<summary><strong>1. Full 4-Rate Deterministic Reconstruction Table (All 4 Baselines × 1,154 Turns)</strong></summary>

<br>

All causal estimators use bit-exact zero future leakage (`0.0` max diff under `+99 m` future perturbation), sampling-rate invariant `3.0 s` causal floor height, causal pendulum length, and Classical Hof (2005/2008) Outer-Lateral MoS<sub>ML</sub>.

| Cohort & Rate | Method | Occ MPJPE | CoM Vel RMSE *(Occ / Reacq)* | Hof MoS<sub>ML</sub> MAE | Flip% *(Occ / Reacq)* | Subject `ρ` / MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`KUL-DT-T` 100 Hz** *(593 turns, 27 subj)* | Offline Spline* | `187.4 mm` | `32.8 / 47.6 cm/s` | `4.41 cm` | `7.96% / 1.66%` | `0.863` / `5.02 cm` |
| | World CV-Kalman | `178.6 mm` | `8.4 / 24.7 cm/s` | `5.38 cm` | `8.32% / 0.94%` | `0.350` / `6.30 cm` |
| | Maha-Gated World CV | `204.5 mm` | `9.4 / 4.1 cm/s` | `3.84 cm` | `9.11% / 4.92%` | `0.228` / `4.75 cm` |
| | **Turn-IMM (Ours)** | **`115.3 mm`** | **`6.1 / 4.2 cm/s`** | **`1.59 cm`** | **`2.24% / 0.46%`** | **`0.966` / `0.73 cm`** |
| **`KUL-DT-T` 33.3 Hz** *(593 turns, 27 subj)* | Offline Spline* | `180.3 mm` | `19.8 / 27.4 cm/s` | `4.53 cm` | `6.60% / 0.94%` | `0.767` / `4.54 cm` |
| | World CV-Kalman | `172.1 mm` | `8.3 / 26.1 cm/s` | `5.07 cm` | `7.63% / 0.94%` | `0.456` / `5.84 cm` |
| | Maha-Gated World CV | `194.0 mm` | `9.0 / 3.6 cm/s` | `3.83 cm` | `9.17% / 5.84%` | `0.219` / `4.85 cm` |
| | **Turn-IMM (Ours)** | **`120.8 mm`** | **`5.8 / 3.7 cm/s`** | **`1.83 cm`** | **`3.00% / 0.48%`** | **`0.937` / `1.22 cm`** |
| **`E-LC` 120 Hz** *(561 turns, 57 subj, External)* | Offline Spline* | `173.8 mm` | `31.5 / 45.1 cm/s` | `5.41 cm` | `3.43% / 0.72%` | `0.849` / `5.22 cm` |
| | World CV-Kalman | `164.6 mm` | `8.0 / 22.0 cm/s` | `7.75 cm` | `10.14% / 0.25%` | `0.256` / `9.83 cm` |
| | Maha-Gated World CV | `134.6 mm` | `7.0 / 4.3 cm/s` | `4.63 cm` | `7.15% / 3.64%` | `0.591` / `4.83 cm` |
| | **Turn-IMM (External)** | **`87.8 mm`** | **`5.8 / 4.7 cm/s`** | **`2.66 cm`** | **`0.40% / 0.10%`** | **`0.963` / `0.69 cm`** |
| **`E-LC` 30.0 Hz** *(561 turns, 57 subj, External)* | Offline Spline* | `164.3 mm` | `16.5 / 22.5 cm/s` | `5.82 cm` | `3.74% / 0.18%` | `0.671` / `5.63 cm` |
| | World CV-Kalman | `155.5 mm` | `7.7 / 23.5 cm/s` | `7.11 cm` | `8.47% / 0.18%` | `0.302` / `8.89 cm` |
| | Maha-Gated World CV | `127.8 mm` | `6.5 / 3.6 cm/s` | `4.61 cm` | `7.17% / 4.34%` | `0.562` / `5.31 cm` |
| | **Turn-IMM (External)** | **`92.7 mm`** | **`5.5 / 4.1 cm/s`** | **`2.80 cm`** | **`0.90% / 0.06%`** | **`0.926` / `1.00 cm`** |

*\*Offline Spline is non-causal (peeks at post-occlusion future frames) and retains `4.54–5.63 cm` subject-level MAE.*

</details>

<details>
<summary><strong>2. Probabilistic Calibration, Base Rates, Brier Skill Score (BSS) &amp; Cluster-Weighted LOSO</strong></summary>

<br>

| Cohort & Regime | PICP 90 / 95% | Per-Subj PICP90 | MPIW90 | `P(MoS < 0)` | Brier *(CV → MC)* | BSS | ECE | Flip AUROC / AUPRC *(Lift)* | Flip: Raw → Safe *(Flag%)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `KUL` 100 Hz — CW-LOSO Visible | `90.8 / 95.3%` | **`89.8 ± 4.6%`** | `3.4 cm` | `0.96%` | `0.0033 → 0.0024` | `+0.744` | `0.0019` | `0.942` / `0.298` *(`99.4×`)* | `0.30% → 0.07%` (`1.4%`) |
| **`KUL` 100 Hz — CW-LOSO Occ+Reacq** | `92.0 / 96.9%` | `92.3 ± 4.2%` | `7.4 cm` | `4.40%` | `0.0621 → 0.0131` | `+0.689` | `0.0101` | **`0.975` / `0.369`** *(`21.7×`)* | **`1.70% → 0.04%`** (`11.0%`) |
| `KUL` 33.3 Hz — CW-LOSO Occ+Reacq | `91.7 / 96.7%` | `91.9 ± 4.9%` | `8.3 cm` | `4.31%` | `0.0576 → 0.0159` | `+0.615` | `0.0186` | `0.968` / `0.374` *(`17.6×`)* | **`2.12% → 0.06%`** (`13.4%`) |
| `E-LC` 120 Hz — Zero-Shot Visible | `71.5 / 83.2%` | `69.8 ± 12.6%` | `2.8 cm` | `0.14%` | `0.0005 → 0.0007` | `+0.491` | `0.0009` | `0.992` / `0.396` *(`402.7×`)* | `0.10% → 0.01%` (`0.3%`) |
| `E-LC` 120 Hz — Zero-Shot Occ+Reacq | `82.2 / 90.1%` | `81.9 ± 10.7%` | `8.2 cm` | `0.84%` | `0.0731 → 0.0024` | `+0.715` | `0.0026` | **`0.996` / `0.283`** *(`95.8×`)* | **`0.29% → 0.00%`** (`2.2%`) |
| `E-LC` 120 Hz — CW-LOSO Visible | `90.6 / 95.2%` | **`89.9 ± 6.7%`** | `4.2 cm` | `0.14%` | `0.0005 → 0.0007` | `+0.508` | `0.0011` | `0.996` / `0.392` *(`398.8×`)* | `0.10% → 0.00%` (`0.5%`) |
| **`E-LC` 120 Hz — CW-LOSO Occ+Reacq** | **`90.8 / 95.4%`** | **`90.0 ± 8.4%`** | `11.8 cm` | `0.84%` | `0.0731 → 0.0028` | `+0.665` | `0.0064` | `0.996` / `0.279` *(`94.5×`)* | **`0.29% → 0.00%`** (`4.2%`) |
| `E-LC` 30.0 Hz — Zero-Shot Visible | `83.5 / 91.5%` | `82.9 ± 7.1%` | `3.4 cm` | `0.14%` | `0.0003 → 0.0006` | `+0.563` | `0.0008` | `0.984` / `0.470` *(`527.5×`)* | `0.09% → 0.00%` (`0.3%`) |
| `E-LC` 30.0 Hz — Zero-Shot Occ+Reacq | `81.2 / 89.6%` | `81.4 ± 8.8%` | `9.6 cm` | `0.80%` | `0.0621 → 0.0035` | `+0.560` | `0.0053` | `0.995` / `0.447` *(`89.0×`)* | `0.50% → 0.02%` (`3.5%`) |
| `E-LC` 30.0 Hz — CW-LOSO Visible | `90.3 / 95.3%` | **`89.9 ± 5.4%`** | `4.1 cm` | `0.14%` | `0.0003 → 0.0006` | `+0.566` | `0.0009` | `0.984` / `0.476` *(`534.4×`)* | `0.09% → 0.00%` (`0.4%`) |
| **`E-LC` 30.0 Hz — CW-LOSO Occ+Reacq** | **`89.9 / 95.2%`** | **`89.9 ± 7.9%`** | `13.4 cm` | `0.80%` | `0.0621 → 0.0042` | `+0.473` | `0.0105` | `0.995` / `0.445` *(`88.5×`)* | **`0.50% → 0.01%`** (`6.3%`) |

*Pooled `KUL` 100 Hz LOSO Occ+Reacq achieves `92.6 / 97.3%` (Subj `92.9 ± 4.0%`, `0.03%` safe flips). Boundary-exceedance AUPRC on `KUL-DT-T` reaches `0.859–0.897`.*

</details>

<details>
<summary><strong>3. Multi-Window Clinical LMMs (<code>eval_0.7s</code>, <code>turn_3s</code>, <code>whole_turn</code>), Mundlak &amp; Biomechanical Mechanism</strong></summary>

<br>

**Bout-level clinical outcome:** 5th percentile of outer-lateral Hof MoS<sub>ML</sub> over each evaluation window.

| Window | Method | `KUL` 100 Hz FoG LMM | `E-LC` 120 Hz Full *(N=561)* | `E-LC` Paired-17 *(N=273)* | Mundlak `β_w / β_b` *(p_w / p_b)* | Drug `Δρ` / `ΔMAE` *(120 \| 30 Hz)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`eval_0.7s`** *(0.5 s occ + 0.2 s reacq)* | **Ground-Truth** | `+3.29 ± 1.26` (`p=.0107`) | `+1.40 ± 0.41` (`6.7e-4`) | `+1.14 ± 0.40` (`p=.0043`) | `+1.12 / +4.24` (`.0088/.0018`) | `1.000/0.00` \| `1.000/0.00 cm` |
| | Offline Spline* | `+2.85 ± 1.08` (`p=.0099`) | `+1.47 ± 0.45` (`p=.0011`) | `+1.14 ± 0.48` (`p=.0165`) | `+1.10 / +3.29` (`.0245/.0026`) | `0.441/1.34` \| `0.520/1.39 cm` |
| | World CV-Kalman | `+1.04 ± 0.66` (**`p=.112`**) | `+0.94 ± 0.51` (**`p=.068`**) | `+0.95 ± 0.56` (**`p=.092`**) | `+0.99 / +0.61` (**`.072/.670`**) | **`−0.002`/2.67** \| **`−0.020`/2.44 cm** |
| | Maha-Gated CV | `+1.61 ± 0.93` (**`p=.0808`**) | `+4.15 ± 0.89` (`3.0×` infl.) | `+4.42 ± 1.06` (`3.9×` infl.) | `+4.53 / +1.62` (`2e-6/`**`.501`**) | `+0.196/4.44` \| `+0.270/4.42 cm` |
| | **Turn-IMM (Ours)** | **`+3.51 ± 1.32` (`p=.0095`)** | **`+1.71 ± 0.40` (`2.5e-5`)** | **`+1.48 ± 0.40` (`2.2e-4`)** | **`+1.46 / +4.49` (`5.5e-4/.0013`)** | **`+0.907`/0.47** \| **`+0.870`/0.66 cm** |
| **`turn_3s`** *(±1.5 s peak turn)* | **Ground-Truth** | `+3.17 ± 1.17` (`p=.0085`) | `+1.97 ± 0.35` (`3.7e-8`) | `+1.85 ± 0.36` (`4.2e-7`) | `+1.85 / +3.57` (`6e-7/.0079`) | `1.000/0.00` \| `1.000/0.00 cm` |
| | World CV-Kalman | `+1.85 ± 0.75` (`p=.0155`) | `+1.32 ± 0.34` (`1.2e-4`) | `+1.22 ± 0.38` (`p=.0014`) | `+1.24 / +1.94` (`8e-4/.0488`) | `0.390/2.05` \| `0.515/1.73 cm` |
| | Maha-Gated CV | `+2.54 ± 0.85` (`p=.0040`) | `+3.17 ± 0.56` (`1.6×` infl.) | `+3.26 ± 0.67` (`1.8×` infl.) | `+3.30 / +2.09` (`5e-8/`**`.224`**) | `0.498/2.38` \| `0.525/2.40 cm` |
| | **Turn-IMM (Ours)** | **`+3.24 ± 1.23` (`p=.0101`)** | **`+2.29 ± 0.33` (`1.4e-11`)** | **`+2.18 ± 0.34` (`7.1e-10`)** | **`+2.18 / +3.84` (`5e-10/.0034`)** | **`+0.963`/0.38** \| **`+0.875`/0.48 cm** |
| **`whole_turn`** *(full ~5.5 s clip)* | **Ground-Truth** | `+3.02 ± 1.13` (`p=.0089`) | `+1.95 ± 0.30` (`1.5e-10`) | `+1.90 ± 0.30` (`1.2e-9`) | `+1.90 / +2.74` (`1e-9/.0288`) | `1.000/0.00` \| `1.000/0.00 cm` |
| | World CV-Kalman | `+2.40 ± 0.90` (`p=.0096`) | `+1.89 ± 0.24` (`6.3e-15`) | `+1.86 ± 0.26` (`3.4e-12`) | `+1.87 / +2.21` (`7e-14/.0270`) | `0.801/0.62` \| `0.890/0.58 cm` |
| | Maha-Gated CV | `+2.62 ± 0.82` (`p=.0023`) | `+2.80 ± 0.36` (`1.4×` infl.) | `+2.86 ± 0.44` (`1.5×` infl.) | `+2.88 / +1.80` (`1e-13/`**`.165`**) | `0.814/1.42` \| `0.828/1.29 cm` |
| | **Turn-IMM (Ours)** | **`+3.18 ± 1.18` (`p=.0086`)** | **`+2.27 ± 0.27` (`5.8e-16`)** | **`+2.23 ± 0.28` (`1.1e-13`)** | **`+2.23 / +3.09` (`1e-14/.0110`)** | **`+0.892`/0.36** \| **`+0.919`/0.43 cm** |

* **Biomechanical Mechanism (`run_biomechanical_mechanism_audit.py` across all `1,154` Ground-Truth turns):** Larger positive outer-lateral MoS<sub>ML</sub> in Freezers and observational OFF-Levodopa turns reflects cautious *en-bloc* compensation, not superior agility. Separating raw bout means from subject-clustered REML LMM `β`: KUL Freezers reduce peak yaw rate (`97.6 vs. 129.0°/s`, raw diff `−31.4°/s`, LMM `β = −32.6°/s`, `p = 8.9×10⁻⁴`), slow CoM speed (LMM `−6.1 cm/s`, `p = 0.041`), and prolong double support (LMM `+7.3%`, `p = 0.033`). E-LC OFF turns slash peak yaw rate (`79.3 vs. 110.0°/s`, raw diff `−30.7°/s`, LMM `β = −35.1°/s`, `p = 1.6×10⁻²⁴`), slow CoM speed (LMM `−9.8 cm/s`, `p = 2.6×10⁻⁷`), prolong double support (LMM `+9.8%`, `p = 9.1×10⁻⁸`), stiffen shoulder–pelvis twist (`3.66° vs. 4.75°`, raw diff `−1.09°`, LMM `β = −1.19°`, `p = 3.7×10⁻⁵`), and shrink lateral velocity excursion `|v_ML|/ω_0` (LMM `−1.52 cm`, `p = 1.7×10⁻¹²`).

</details>

<details>
<summary><strong>4. Adversarial Stress Suite (KUL 593 + Reproducible E-LC 223), <code>±20%</code> Sensitivity &amp; Clean-Turn FP Audit</strong></summary>

<br>

| Stress-Test Scenario | Turn-IMM (Ours) | Maha-Gated CV | World CV-Kalman | Offline Spline* |
| :--- | :---: | :---: | :---: | :---: |
| **Occlusion Duration Sweep (`0.25 → 0.50 → 0.75 s`, KUL)** | **`0.90 → 1.59 → 2.87 cm`** | `1.69 → 3.84 → 6.89 cm` | `4.39 → 5.38 → 6.28 cm` | `4.55 → 4.41 → 4.72 cm` |
| **Inner-Pivot Leg Occlusion (`0.50 s`, KUL)** | **`1.76 cm`** (`3.30%` Flip) | `1.89 cm` | `4.46 cm` | `4.99 cm` |
| **15 mm AR(1) 22-Joint Pose Noise + Swap (KUL)** | **`3.96 cm`** (`5.82%` Flip) | `5.88 cm` | `6.74 cm` | `6.43 cm` |
| **Virtual Fixed-Camera Ray-Cast (`591/593`) + 10 mm Noise** | **`3.50 cm`** (`3.65%` Flip) | `4.43 cm` | `5.08 cm` | `5.56 cm` |
| **Overconfident Smooth / Hard Swap (`conf = 0.95`, KUL)** | **`1.85 / 1.37 cm`** | `4.83 / 3.86 cm` | `5.58 / 7.31 cm` | `4.46 / 5.37 cm` |
| **Noisy Pelvis / Whole-Body Yaw (`10°` AR(1), KUL)** | **`2.21 / 3.26 cm`** | `4.51 / 4.63 cm` | `5.80 / 5.39 cm` | `5.08 / 5.63 cm` |
| **Combined `conf = 0.95` + `10°` Pelvis-Yaw (KUL)** | **`2.39 cm`** (`3.78%` Flip) | `5.24 cm` | `5.95 cm` | `5.14 cm` |
| **E-LC 120 Hz (`223` bouts, `55` subj): Smooth / Hard `0.95`** | **`3.09 / 2.48 cm`** | `7.31 / 4.30 cm` | `8.09 / 11.31 cm` | `5.44 / 6.80 cm` |
| **E-LC 120 Hz (`223` bouts, `55` subj): `10°` Yaw / Combined** | **`2.89 / 3.26 cm`** | `4.60 / 7.50 cm` | `7.90 / 8.19 cm` | `5.59 / 5.69 cm` |
| **Gate Threshold `±20%` Sensitivity (`−20%` / Nom / `+20%`)** | **`1.52 / 1.59 / 1.69 cm`** | — | — | — |

* **Clean-Turn & Noisy-Crossover False-Positive Audit:** `0.00%` gated on narrow-stance frames across both cohorts (`3,998` glitch-free KUL frames, `7,135` E-LC frames), `0.00%` on E-LC crossovers (`295` frames), and `0.59%` on glitch-free KUL crossovers (`4,082` frames; `0.15%` KUL / `0.005%` E-LC overall). On synthetic `30 cm` 1-second crossovers across `20` seeds, Turn-IMM fires `0/20` times at `0.0 mm` (`0.40 cm`), `1.0 mm` white (`0.45 cm`), and `3.5 mm` correlated AR(1) (`φ = 0.90`, `1.36 cm`), whereas `3.5 mm` uncorrelated frame-to-frame white noise at `100 Hz` trips the `d_M² > 9.0` innovation tail (`20/20`, `26.8 cm` median worst foot error) — reported explicitly as a noisy-crossover gating trade-off.

</details>

<details>
<summary><strong>5. Two-Continent <code>2×2</code> Turn-IMM vs. 1-Mode KF Audit &amp; Single-Core Streaming Speed</strong></summary>

<br>

| Cohort & Rate | Variant | MoS<sub>ML</sub> MAE | Q4 Fast Turns MAE | Yaw-Rate RMSE | Subj `ρ` | LOSO `MPIW 90 / 95` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`KUL-DT-T` 100 Hz** | `full_2x2` (`2P+2L`) | `1.59 cm` | `1.54 cm` | **`20.64°/s`** | `0.966` | `7.60` / **`10.53 cm`** |
| | `pelvis_imm_1limb` (`2P+1L`) | **`1.56 cm`** | **`1.33 cm`** | **`20.64°/s`** | `0.968` | **`7.42`** / `11.05 cm` |
| | `pure_1x1` (`1P+1L`) | `1.60 cm` | `1.47 cm` | `26.14°/s` | **`0.969`** | `7.60 / 12.02 cm` |
| **`E-LC` 120 Hz** *(External)* | **`full_2x2` (`2P+2L`)** | **`2.66 cm`** | `3.28 cm` | **`16.84°/s`** | **`0.963`** | **`11.35 / 15.90 cm`** |
| | `pelvis_imm_1limb` (`2P+1L`) | `2.80 cm` | `3.39 cm` | **`16.84°/s`** | `0.949` | `11.86 / 17.41 cm` |
| | `pure_1x1` (`1P+1L`) | `2.76 cm` | **`3.25 cm`** | `24.53°/s` | `0.941` | `11.94 / 17.83 cm` |
| **`E-LC` 30.0 Hz** *(External)* | **`full_2x2` (`2P+2L`)** | **`2.80 cm`** | **`3.32 cm`** | **`15.77°/s`** | **`0.926`** | **`13.51 / 18.12 cm`** |
| | `pure_1x1` (`1P+1L`) | `2.95 cm` | `3.34 cm` | `23.36°/s` | `0.874` | `14.03 / 18.60 cm` |

* **Single-Core Streaming Latency (`OMP/BLAS threads = 1`, Apple ARM64, 20 `E-LC` clips):**
  * **Bit-Exact Causality:** `+99 m` future perturbation yields **`0.0` max diff** across `Turn-IMM`, `MC-500`, and `Maha-Gated-CV`.
  * **30.0 Hz Clinical Video:** **`1.121 ms/frame`** (**`891.7 Hz`**, **`29.7×` real-time headroom**, `< 3.4%` of the 33.33 ms budget).
  * **120 Hz MoCap:** `1.136 ms/frame` (**`880.7 Hz`**, `7.3×` real-time).

</details>

<details>
<summary><strong>6. Post-Freeze Rendered-Video + MediaPipe Heavy Benchmark (<code>N = 40</code> Subjects, <code>5,290</code> Frames)</strong></summary>

<br>

| Camera Modality | Method | Feet MPJPE | Vel RMSE | All MoS<sub>ML</sub> MAE | Natural-Fail MAE | Subj `ρ` | Catastrophic `>15 cm` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2-Cam Triangulated** *(OpenCap-style, `0.00%` swaps, `4.48%` low-vis)* | Raw-Causal | `28.8 mm` | `10.8 cm/s` | **`2.82 cm`** | **`3.19 cm`** | `0.815` | `0/40` |
| | Raw-Offline *(6 Hz `filtfilt`)* | `28.8 mm` | `6.2 cm/s` | `2.61 cm` | `3.08 cm` | `0.800` | `0/40` |
| | World CV-Kalman | `32.9 mm` | `13.7 cm/s` | `3.72 cm` | `3.72 cm` | `0.811` | `0/40` |
| | Maha-Gated World CV | `40.3 mm` | `13.8 cm/s` | `3.81 cm` | `3.95 cm` | **`0.822`** | `0/40` |
| | **Turn-IMM (Frozen)** | `32.6 mm` | `13.1 cm/s` | `3.72 cm` | `3.36 cm` | `0.786` | `0/40` |
| **1-Cam Monocular PnP** *(`5.22%` natural swaps, `3.02%` low-vis)* | Raw-Causal | `121.5 mm` | `45.8 cm/s` | **`7.52 cm`** | **`7.91 cm`** | `0.386` | `0/40` |
| | Raw-Offline *(6 Hz `filtfilt`)* | `121.5 mm` | `35.0 cm/s` | `7.27 cm` | `7.93 cm` | `0.295` | `0/40` |
| | World CV-Kalman | `124.7 mm` | `30.0 cm/s` | `7.66 cm` | `8.49 cm` | `0.205` | `0/40` |
| | Maha-Gated World CV | `130.6 mm` | `29.6 cm/s` | `7.84 cm` | `8.83 cm` | `0.132` | `0/40` |
| | **Turn-IMM (Frozen)** | `131.1 mm` | **`29.4 cm/s`** | `7.57 cm` | `8.84 cm` | **`0.456`** | `0/40` |

* **Honest Boundary Conditions:** (1) **Point accuracy does not beat raw MediaPipe:** Across both camera modalities, frozen Turn-IMM does not improve overall or natural-failure MoS<sub>ML</sub> MAE over `Raw-Causal` (`3.72 vs. 2.82 cm` 2-Cam; `7.57 vs. 7.52 cm` 1-Cam), and with track-reset fixed all three causal trackers stay stable (`0/40` catastrophic bouts). (2) **Why synthetic swaps overstate filtering gains:** On **1-Cam Monocular PnP**, continuous `121.5 mm` monocular depth drift dominates every frame (which kinematic filtering cannot remove), though Turn-IMM still cuts raw velocity noise `36%` (`45.8 → 29.4 cm/s`) and keeps the highest subject ranking (`ρ = 0.456`). On unobstructed **2-Cam OpenCap-style** video (`0%` swaps), inflating `R` (`15 mm`) without scaling `Q` introduces a `0.90 cm` lag vs. `Raw-Causal`. (3) **Conformal abstention retains clinical safety value:** 40-subject LOSO conformal calibration against ground truth achieves near-nominal `89.6%` (2-Cam) and `90.0%` (1-Cam) subject coverage, cutting 2-Cam silent sign-flips **`3.1×` (`0.68% → 0.22%`, `AUROC = 0.940`, `BSS = +0.103`, `8.1%` flag rate)** while widening 1-Cam bands to `36.0 cm` (`BSS = −0.124`, `35.0%` flagged) — quantitatively confirming unassisted monocular PnP is too uncertain for clinical MoS<sub>ML</sub> monitoring.

</details>

---

## Quickstart

### 1. Instant Offline Verification (No Private Datasets Required, `~1.5 s`)

Verify bit-exact `0.0` causality, frame-by-frame streaming equivalence, clean narrow-stance/crossover & noisy AR(1) crossover zero-false-gating, resetting `Maha-Gated World CV` track recovery, exact 12-segment de Leva → 22-joint equivalence, overconfident `conf = 0.95` swap + `10°` pelvis-yaw recovery, tie-safe `AUPRC`, REML/Mundlak LMM recovery, and strict RFC-8259 JSON compliance out of the box:

```bash
git clone https://github.com/kusalxn0506/turn-mos-probabilistic-pd.git
cd turn-mos-probabilistic-pd

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m unittest discover -s tests -v
```

### 2. Full Two-Continent & Rendered-Video Reproduction (Optional)

The benchmark scripts require two externally licensed datasets (gitignored under `data/` and `models/`):
1. **CARE-PD Dataset** — request access at [vida-adl/CARE-PD (HuggingFace)](https://huggingface.co/datasets/vida-adl/CARE-PD) and place `KUL-DT-T_canonical.pkl` and `E-LC.pkl` inside `data/`.
2. **SMPL Neutral Model** — register at [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de/) and place `SMPL_NEUTRAL.pkl` inside `models/smpl/`.

```bash
# Verify bit-exact causality (0.0 leak) & single-core streaming latency (~1.12 ms/frame)
python run_latency_benchmark.py

# Generate hero Figure 1 (24-subject strictly causal conformal Hof MoS_ML)
python run_probabilistic_eval.py

# Run full two-continent benchmarks, ablations, stress tests, multi-window LMMs & mechanism audit
python run_full_study.py
python run_ablation_study.py
python run_imm_vs_1mode_audit.py --fresh
python run_cross_site_elc.py
python run_clinical_stats_audit.py
python run_biomechanical_mechanism_audit.py

# Optional: Post-freeze rendered-video + MediaPipe Heavy benchmark (requires mediapipe & opencv-python-headless)
python run_rendered_pose_benchmark.py
```

---

## Repository Structure

```text
turn_mos_gate/
├── src/
│   ├── kinematics.py                        # Pure-NumPy SMPL FK, de Leva CoM, Soft-BoS & Classical Hof Outer-Lateral MoS_ML
│   ├── imm_filter.py                        # Strictly causal TurnIMMOnlineTracker.step(), Innovation-Coupled 3-Tier Gate & Maha-Gated CV
│   ├── mc_mos.py                            # Vectorized M=500 Monte Carlo Soft-BoS propagation & tie-safe AUROC/AUPRC
│   └── corruption.py                        # AR(1) / overconfident swaps, 10° yaw jitter, 22-joint noise, ray-cast occlusion
├── run_full_study.py                        # 593-turn KUL-DT-T study (100 & 33.3 Hz), LOSO & Cluster-Weighted LOSO conformal
├── run_cross_site_elc.py                    # 561-bout deduplicated external Emory E-LC study (120 & 30.0 Hz)
├── run_clinical_stats_audit.py              # Multi-window (0.7s / 3s / whole-turn) REML LMM, Paired-17 & Mundlak audit
├── run_biomechanical_mechanism_audit.py     # Reproducible 1,154-turn kinematic decomposition (raw means vs. REML LMM β)
├── run_ablation_study.py                    # Ablation, duration sweep, +/-20% sensitivity, clean-turn FP, KUL & E-LC adversarial suites
├── run_imm_vs_1mode_audit.py                # Two-continent 2×2 Turn-IMM vs. 1-mode Pelvis-Local KF probabilistic audit
├── run_rendered_pose_benchmark.py           # Post-freeze SMPL rendered-video + MediaPipe Heavy 1-Cam & 2-Cam benchmark (N=40)
├── run_latency_benchmark.py                 # Bit-exact causality assertion + single-core true frame-by-frame streaming latency
├── run_probabilistic_eval.py                # 24-subject probabilistic verification & hero Figure 1 generator
├── tests/
│   └── test_core_pipeline.py                # Self-contained offline verification suite (9/9 tests, ~2.0 s, zero dataset files)
├── outputs/                                 # All 6 300-DPI publication figures and 8 strict RFC-8259 JSON summaries
├── requirements.txt                         # Minimal core dependencies (numpy, scipy, matplotlib)
├── LICENSE                                  # MIT License
├── data/                                    # [Gitignored] CARE-PD pickles (KUL-DT-T_canonical.pkl, E-LC.pkl)
└── models/                                  # [Gitignored] SMPL_NEUTRAL.pkl & optional pose_landmarker_heavy.task
```

---

## Citation & Disclaimer

If you build on this code or benchmark findings, please cite this repository alongside the **CARE-PD** benchmark (Adeli et al., NeurIPS 2025) and its required source cohort studies (**KUL-DT-T**: Spildooren et al., *Movement Disorders* 2010; Filtjens et al., *J. NeuroEng. Rehabil.* 2022; **E-LC**: McKay et al., *npj Parkinson's Disease* 2019; Kwon et al., *Sensors* 2023):

```bibtex
@misc{nirmala2026turnmos,
  author       = {Nirmala, SWM Kusal},
  title        = {From Occluded Joints to Uncertain Stability: Strictly Causal Turn-Aware Probabilistic Biomechanical Assessment of Parkinsonian Turning},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/kusalxn0506/turn-mos-probabilistic-pd}}
}
```

**Acknowledgments:** Benchmarks are evaluated on the `KUL-DT-T` and `E-LC` cohorts provided via the **CARE-PD** repository ([vida-adl/CARE-PD](https://huggingface.co/datasets/vida-adl/CARE-PD)) using the **SMPL** body model.

> **Clinical Disclaimer:** This codebase is developed strictly for academic computational biomechanics research. Model-derived Margin of Stability distributions and boundary-crossing probabilities P̂(MoS<sub>ML</sub> < 0 | z<sub>1:t</sub>) reflect kinematic uncertainty and are **not** clinical fall-risk diagnoses or medical advice.
