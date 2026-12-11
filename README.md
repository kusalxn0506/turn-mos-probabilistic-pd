<div align="center">

# From Occluded Joints to Uncertain Stability

### Strictly Causal Turn-Aware Probabilistic Biomechanics for Parkinsonian Turning

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pure NumPy / SciPy](https://img.shields.io/badge/Core-Pure%20NumPy%20%2F%20SciPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![CARE-PD Benchmark](https://img.shields.io/badge/CARE--PD-1%2C154%20Turns%20%7C%2084%20Subjects-16a34a)](https://huggingface.co/datasets/vida-adl/CARE-PD)
[![Causality Verified](https://img.shields.io/badge/Causality-Bit--Exact%200.0%20Leak-059669)](#benchmarks--full-statistical-audit)
[![Throughput](https://img.shields.io/badge/1--Core%20CPU-907%20Hz%20(30.2x%20RT)-6d28d9)](#benchmarks--full-statistical-audit)
[![Offline Tests](https://img.shields.io/badge/Offline%20Tests-6%2F6%20Passing-2563eb)](#quickstart)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b)](LICENSE)

*By **SWM Kusal Nirmala** · [Portfolio](https://kusalnirmala.pages.dev/)*

[Why This Matters](#why-this-matters) · [How It Works](#how-it-works) · [Visual Proofs](#visual-proofs) · [Benchmarks](#benchmarks--full-statistical-audit) · [Quickstart](#quickstart) · [Citation](#citation--disclaimer)

</div>

---

## Why This Matters

> **Without turn-aware kinematic filtering, mid-turn self-occlusion doesn't just add noise — it literally erases real clinical findings across two continents.**

Markerless 3D pose estimation is usually evaluated by spatial joint error (**MPJPE**). Dynamic balance during turning, however, scales directly with **Center of Mass velocity** through Hof's outer-lateral Margin of Stability ($`\text{XCoM}_t = \mathbf{c}_t + \dot{\mathbf{c}}_t / \omega_0`$).

When a patient with Parkinson's disease executes a 180° turn in front of a single camera, one leg passes behind the other and monocular pose estimators momentarily swap left and right limbs. Across **1,154 Parkinsonian turning bouts and 84 unique subjects across two continents** (`KUL-DT-T`, Belgium and `E-LC`, USA via CARE-PD), standard causal Kalman filters ingest that deceptive swap as a `22–48 cm/s` CoM velocity spike — collapsing subject stability rankings (`ρ = 0.25–0.35`) and **erasing statistically significant clinical effects** on both continents (`KUL-DT-T` Freezer vs. Non-Freezer LMM `p = 0.112`; `E-LC` OFF vs. ON Levodopa LMM `p = 0.076`).

### At-a-Glance Impact

| Evaluation Dimension | Deterministic Baseline *(World CV-Kalman)* | Proposed **Turn-IMM + Conformal MC** |
| :--- | :--- | :--- |
| **Outer-Lateral MoS<sub>ML</sub> Error** *(2 Continents, 4 Rates)* | `5.07 – 7.77 cm` | **`1.59 – 2.80 cm`** *(−60% to −70%)* |
| **Subject Ranking & Paired Drug-Response Fidelity** | `ρ = 0.25 – 0.46` · Paired `Δρ = −0.04` | **`ρ = 0.93 – 0.97`** · Paired **`Δρ = +0.91`** |
| **Mixed-Effects Clinical Findings** *(Belgium & USA)* | **Erased** (`p = 0.112` KUL · `p = 0.076` E-LC) | **Preserved** (`p = 0.0095` KUL · `p = 3.0×10⁻⁵` E-LC) |
| **Safety, Causality & Single-Core Speed** | `6.2% – 10.1%` silent flips · No uncertainty | **`0.00% – 0.07%` safe flips** · **`1.10 ms/fr` (`907 Hz`)** · `0.0` leak |

---

## How It Works

Every component is **100% strictly causal** (frame-by-frame streaming with bit-exact `0.0` future leakage) and runs in pure NumPy/SciPy on a single CPU core (`< 3.4%` of a 30 Hz frame budget):

```mermaid
flowchart LR
    A["1. Monocular 3D Pose<br/>(Frame t only, 22 SMPL Joints)"] --> B["2. Pelvis-Local Turn-IMM<br/>(2P + 2L Modes · Zero-Lag Yaw Fusion<br/>+ 3-Tier Confidence-Free Anti-Swap Gate)"]
    B --> C["3. Vectorized M=500<br/>Monte Carlo Soft-BoS<br/>(Causal Floor and Pendulum → Hof MoS_ML)"]
    C --> D["4. Regime-Conditional<br/>Split Conformal Gate<br/>(Zero-Straddling Abstention)"]
    D --> E["Safe Clinical MoS_ML<br/>or Flagged Uncertain Frame"]
```

1. **Pelvis-Local Rotating Frame + Zero-Lag Yaw Fusion:** Separates whole-body turning rotation from relative limb swing so curved 180° trajectories stop fighting linear constant-velocity filters — even under `10°` AR(1) pelvis-yaw jitter.
2. **Two-Stage `2×2` Turn-IMM + 3-Tier Confidence-Free Anti-Swap Gate:** Switches dynamically between straight/pivot pelvis modes and stance/swing limb modes while a contralateral-directed whole-leg CUSUM + anatomical/Mahalanobis gate rejects swaps even when the pose estimator reports a flat `conf = 0.95`.
3. **Vectorized `M = 500` Monte Carlo Soft-BoS Engine:** Propagates full filter state covariance through causal floor height, causal pendulum length, and Hof's outer-lateral Margin of Stability to produce calibrated instability probabilities `P(MoS_ML < 0)`.
4. **Regime-Conditional Split Conformal Abstention:** Guarantees `90% / 95%` finite-sample coverage and flags zero-straddling frames before silent stability sign-flips can corrupt downstream clinical inference.

---

## Visual Proofs

### 1. Strictly Causal Conformal Hof Outer-Lateral MoS<sub>ML</sub> (Hero Proof)

![Strictly Causal Conformal Hof Outer-Lateral MoS](outputs/mc_probabilistic_mos.png)

*During normal visible walking, Hof's outer-lateral MoS<sub>ML</sub> stays positive with tight 90%/95% conformal bands and zero false flags. Across the `0.50 s` mid-pivot limb-swap occlusion (red shading), Causal CV-Kalman (dotted orange) plunges 20+ cm off ground truth, whereas strictly causal **Turn-IMM** (green) preserves the trajectory, expands uncertainty cleanly, and triggers the amber abstention gate only at genuine boundary transitions.*

### 2. Clinical Ranking Retention & Video-Rate Robustness (`KUL-DT-T`, `N = 593` Turns)

![Subject-Level Clinical Retention and Frame-Rate Robustness](outputs/study_clinical_retention.png)

*Left: Across all 27 `KUL-DT-T` subjects, Turn-IMM preserves individual turning stability nearly on the identity line (`ρ = 0.966`, `MAE = 0.73 cm`) while CV-Kalman collapses (`ρ = 0.350`, `MAE = 6.30 cm`). Right: Accuracy holds seamlessly from `100 Hz` MoCap (`1.59 cm`) down to `33.3 Hz` clinical video (`1.84 cm`).*

### 3. Frozen Two-Continent Generalization (`KUL-DT-T` Belgium → `E-LC` USA, `N = 1,154` Turns)

![Two-Continent Generalization and Zero-Shot Reliability](outputs/cross_site_elc_validation.png)

*Without re-tuning a single parameter, frozen Turn-IMM transfers from Belgium (`KUL-DT-T`) to 57 unseen US participants (`E-LC`, 561 turns) across both `120 Hz` (`2.67 vs. 7.77 cm`) and `30.0 Hz` (`2.80 vs. 7.10 cm`) with `ECE = 0.003–0.006` probabilistic calibration.*

### 4. Probabilistic Reliability & Safety Abstention (`KUL-DT-T`, LOSO Conformal)

![Calibration Reliability Diagram and Risk-Coverage Curve](outputs/study_calibration_and_abstention.png)

*Monte Carlo + Leave-One-Subject-Out (LOSO) conformal probabilities closely track perfect calibration (`ECE = 0.011` at `100 Hz`) and drive silent decision-flip rates down from `6.21%` (CV-Kalman) to `0.03%–0.07%` via selective abstention.*

### 5. Component Ablation & Occlusion Duration Scaling (`0.25 s → 0.75 s`)

![Component Ablation and Occlusion Duration Stress Sweep](outputs/study_ablation_and_duration.png)

*Left: Removing the anti-swap or anatomical gate causes error to jump from `1.59 cm` to `4.74–4.78 cm`. Right: Turn-IMM maintains a `2.2–4.9×` error reduction across short (`0.25 s`), standard (`0.50 s`), and prolonged (`0.75 s`) mid-pivot occlusions.*

---

## Benchmarks & Full Statistical Audit

### Headline Summary Across Two Continents & Four Sampling Rates

| Cohort & Sampling Rate | Turns / Subj | World CV-Kalman MoS<sub>ML</sub> MAE (`ρ`) | **Turn-IMM** MoS<sub>ML</sub> MAE (`ρ`) | Safe Flip% *(Raw → Guarded)* | Clinical LMM Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`KUL-DT-T` 100 Hz** *(Belgium MoCap)* | `593 / 27` | `5.38 cm` (`0.350`) | **`1.59 cm`** (**`0.966`**) | `1.70% →` **`0.03%`** | Preserved (`p = 0.0095` vs. CV `0.112`) |
| **`KUL-DT-T` 33.3 Hz** *(Belgium Video)* | `593 / 27` | `5.07 cm` (`0.456`) | **`1.84 cm`** (**`0.934`**) | `2.19% →` **`0.07%`** | Preserved (`p = 0.0107` vs. CV `0.079`) |
| **`E-LC` 120 Hz** *(USA MoCap, Frozen)* | `561 / 57` | `7.77 cm` (`0.250`) | **`2.67 cm`** (**`0.963`**) | `0.30% →` **`0.00%`** | Preserved (`p = 3.0×10⁻⁵` vs. CV `0.076`) |
| **`E-LC` 30.0 Hz** *(USA Video, Frozen)* | `561 / 57` | `7.10 cm` (`0.307`) | **`2.80 cm`** (**`0.926`**) | `0.49% →` **`0.01%`** | Preserved (`p = 0.0069` vs. CV `0.068`*) |

*\*Paired-17 within-subject `E-LC` LMM at `30.0 Hz`.*

---

<details>
<summary><strong>1. Full 4-Rate Deterministic Reconstruction Table (All 4 Baselines × 1,154 Turns)</strong></summary>

<br>

All causal estimators use bit-exact zero future leakage (`0.0` max diff under `+99 m` future perturbation), causal 5th-percentile floor height, causal pendulum length, and identical Classical Hof (2005/2008) Outer-Lateral MoS<sub>ML</sub>.

| Cohort & Rate | Method | Occ MPJPE | CoM Vel RMSE *(Occ / Reacq)* | Hof MoS<sub>ML</sub> MAE | Flip% *(Occ / Reacq)* | Subject `ρ` / MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`KUL-DT-T` 100 Hz** *(593 turns, 27 subj)* | Offline Spline* | `187.4 mm` | `32.8 / 47.6 cm/s` | `4.41 cm` | `7.96% / 1.66%` | `0.863` / `5.02 cm` |
| | World CV-Kalman | `178.6 mm` | `8.4 / 24.7 cm/s` | `5.38 cm` | `8.32% / 0.94%` | `0.350` / `6.30 cm` |
| | Gated+Damped World CV | `179.4 mm` | `8.4 / 15.6 cm/s` | `5.08 cm` | `12.58% / 0.94%` | `0.180` / `6.63 cm` |
| | **Turn-IMM (Ours)** | **`115.4 mm`** | **`6.1 / 4.2 cm/s`** | **`1.59 cm`** | **`2.24% / 0.46%`** | **`0.966` / `0.73 cm`** |
| **`KUL-DT-T` 33.3 Hz** *(593 turns, 27 subj)* | Offline Spline* | `180.3 mm` | `19.8 / 27.4 cm/s` | `4.53 cm` | `6.60% / 0.94%` | `0.767` / `4.54 cm` |
| | World CV-Kalman | `172.1 mm` | `8.3 / 26.1 cm/s` | `5.07 cm` | `7.64% / 0.94%` | `0.456` / `5.84 cm` |
| | Gated+Damped World CV | `173.6 mm` | `8.2 / 15.1 cm/s` | `4.68 cm` | `11.16% / 0.91%` | `0.273` / `5.96 cm` |
| | **Turn-IMM (Ours)** | **`121.0 mm`** | **`5.8 / 3.7 cm/s`** | **`1.84 cm`** | **`3.03% / 0.46%`** | **`0.934` / `1.22 cm`** |
| **`E-LC` 120 Hz** *(561 turns, 57 subj, Frozen)* | Offline Spline* | `173.8 mm` | `31.5 / 45.1 cm/s` | `5.41 cm` | `3.43% / 0.72%` | `0.849` / `5.22 cm` |
| | World CV-Kalman | `164.6 mm` | `8.0 / 22.0 cm/s` | `7.77 cm` | `10.09% / 0.25%` | `0.250` / `9.83 cm` |
| | Gated+Damped World CV | `168.5 mm` | `7.1 / 12.0 cm/s` | `7.40 cm` | `15.12% / 0.19%` | `0.194` / `10.43 cm` |
| | **Turn-IMM (Ours, Frozen)** | **`87.8 mm`** | **`5.8 / 4.7 cm/s`** | **`2.67 cm`** | **`0.40% / 0.10%`** | **`0.963` / `0.71 cm`** |
| **`E-LC` 30.0 Hz** *(561 turns, 57 subj, Frozen)* | Offline Spline* | `164.3 mm` | `16.5 / 22.5 cm/s` | `5.82 cm` | `3.74% / 0.18%` | `0.671` / `5.63 cm` |
| | World CV-Kalman | `155.5 mm` | `7.7 / 23.5 cm/s` | `7.10 cm` | `8.47% / 0.18%` | `0.307` / `8.85 cm` |
| | Gated+Damped World CV | `159.0 mm` | `6.8 / 11.6 cm/s` | `6.60 cm` | `13.56% / 0.12%` | `0.331` / `9.47 cm` |
| | **Turn-IMM (Ours, Frozen)** | **`92.7 mm`** | **`5.5 / 4.1 cm/s`** | **`2.80 cm`** | **`0.90% / 0.06%`** | **`0.926` / `1.00 cm`** |

*\*Offline Spline is non-causal (peeks at post-occlusion future frames).*

</details>

<details>
<summary><strong>2. Probabilistic Calibration, Rare-Event AUPRC Lift (17–580×) &amp; Abstention</strong></summary>

<br>

| Cohort & Regime | PICP 90 / 95% | Per-Subj PICP90 | MPIW 90% | Brier *(CV → MC)* | ECE | Flip AUROC | Flip AUPRC *(Lift)* | Flip: Raw → Safe *(Flag%)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `KUL-DT-T` 100 Hz — LOSO Visible | `89.8 / 94.9%` | `88.8 ± 4.9%` | `3.3 cm` | `0.0033 → 0.0024` | `0.002` | `0.942` | `0.302` *(`101×`)* | `0.30% → 0.06%` (`1.4%`) |
| `KUL-DT-T` 100 Hz — LOSO Occ+Reacq | `92.6 / 97.2%` | `92.8 ± 4.0%` | `7.6 cm` | `0.0621 → 0.0132` | `0.011` | **`0.974`** | **`0.366`** *(`21.6×`)* | **`1.70% → 0.03%`** (`11.4%`) |
| `KUL-DT-T` 33.3 Hz — LOSO Occ+Reacq | `92.2 / 96.9%` | `92.4 ± 4.6%` | `8.6 cm` | `0.0577 → 0.0164` | `0.018` | **`0.967`** | **`0.376`** *(`17.2×`)* | **`2.19% → 0.07%`** (`14.0%`) |
| `E-LC` 120 Hz — Zero-Shot KUL → E-LC (Occ+Re) | `82.0 / 90.0%` | `81.7 ± 10.7%` | `8.2 cm` | `0.0728 → 0.0024` | **`0.003`** | **`0.996`** | **`0.278`** *(`92.1×`)* | **`0.30% → 0.00%`** (`2.2%`) |
| `E-LC` 120 Hz — In-Site 57-Subj LOSO (Occ+Re) | **`90.1 / 95.0%`** | `89.3 ± 8.6%` | `11.4 cm` | `0.0728 → 0.0028` | `0.006` | **`0.996`** | **`0.276`** *(`91.5×`)* | **`0.30% → 0.00%`** (`3.9%`) |
| `E-LC` 30.0 Hz — Zero-Shot KUL → E-LC (Occ+Re) | `81.2 / 89.6%` | `81.3 ± 8.9%` | `9.6 cm` | `0.0621 → 0.0035` | `0.005` | **`0.994`** | **`0.431`** *(`87.1×`)* | **`0.49% → 0.02%`** (`3.5%`) |
| `E-LC` 30.0 Hz — In-Site 57-Subj LOSO (Occ+Re) | **`90.0 / 95.1%`** | `90.0 ± 7.9%` | `13.5 cm` | `0.0621 → 0.0042` | `0.011` | **`0.994`** | **`0.426`** *(`86.1×`)* | **`0.49% → 0.01%`** (`6.4%`) |

* **Rare-Event AUPRC Transparency:** Because Turn-IMM already keeps raw sign-flips ultra-rare (`0.30%–2.19%` occluded; `0.09%–0.32%` visible), a random baseline has AUPRC equal to that tiny prevalence (`0.003–0.022`). Exact tie-safe AUPRC confirms **`17–92×` lift** during occlusion and **`101–580×` lift** on visible frames (`E-LC 30 Hz` visible LOSO: `AUPRC = 0.525`, `580×` lift).

</details>

<details>
<summary><strong>3. Clinical Mixed-Effects LMM, Paired-17 Within-Subject, Mundlak Decomposition &amp; Biomechanical Mechanism</strong></summary>

<br>

| Method | `KUL-DT-T` 100 Hz: Freezer vs. Non-Freezer LMM | `E-LC` 120 Hz: Full OFF vs. ON LMM *(N=561)* | `E-LC` 120 Hz: Paired-17 Within-Subj LMM *(N=273)* | `E-LC` Paired-17 Drug-Response `Δρ` / `ΔMAE` *(120 / 30 Hz)* | Clinical Audit |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ground-Truth** | **`+3.29 ± 1.26 cm`** *(`p = 0.0107`, ICC `0.45`)* | **`+1.40 ± 0.41 cm`** *(`p = 6.65×10⁻⁴`)* | **`+1.14 ± 0.40 cm`** *(`p = 0.0043`)* | `1.000 / 0.00` \| `1.000 / 0.00 cm` | Reference |
| Offline Spline* | `+2.85 ± 1.08 cm` *(`p = 0.0099`, `5.0 cm` bias)* | `+1.47 ± 0.45 cm` *(`p = 0.0011`)* | `+1.14 ± 0.48 cm` *(`p = 0.0165`)* | `0.441 / 1.34` \| `0.520 / 1.39 cm` | Non-Causal / Degraded |
| World CV-Kalman | `+1.04 ± 0.66 cm` *(`p = 0.1117` — **erased**)* | `+0.91 ± 0.51 cm` *(`p = 0.0759` — **erased**)* | `+0.92 ± 0.56 cm` *(`p = 0.1034` — **erased**)* | **`−0.039` / `2.71`** \| **`−0.022` / `2.45 cm`** | **ALL LOST (Type II)** |
| Gated+Damped World CV | `+1.01 ± 0.89 cm` *(`p = 0.2443` — **erased**)* | `+1.92 ± 0.70 cm` *(`p = 0.0064`, SE `+71%`)* | `+1.99 ± 0.82 cm` *(`p = 0.0165`, SE `+107%`)* | **`−0.252` / `4.12`** \| **`+0.054` / `3.44 cm`** | **Type II + 30 Hz Type I** |
| **Turn-IMM (Ours)** | **`+3.52 ± 1.32 cm`** *(`p = 0.0095`, ICC `0.48`)* | **`+1.70 ± 0.40 cm`** *(`p = 2.95×10⁻⁵`)* | **`+1.47 ± 0.40 cm`** *(`p = 2.37×10⁻⁴`)* | **`+0.907` / `0.47`** \| **`+0.870` / `0.65 cm`** | **ALL PRESERVED** |

* **Mundlak Within–Between `E-LC` Decomposition (`18` OFF / `56` ON subjects; `17` paired subjects = `273` bouts):** Ground-truth `E-LC` exhibits both a genuine within-subject Levodopa effect (`β_within = +1.12 ± 0.43 cm, p = 0.0088` at `120 Hz`; `+1.13 cm, p = 0.0080` at `30 Hz`) and a between-subject severity gap (`β_between = +4.24 ± 1.32 cm, p = 0.0018`). World CV-Kalman erases both (`β_w p = 0.082`, `β_b p = 0.670`), and Gated-CV collapses individual drug responses (`Δρ = −0.252 / +0.054`) while fabricating a `30 Hz` paired Wilcoxon false positive (`p = 0.023` vs. GT `p = 0.548`). Frozen **Turn-IMM preserves both Mundlak components** (`β_w = +1.45, p = 6.17×10⁻⁴`; `β_b = +4.49, p = 0.0013`) and individual drug-response fidelity (`Δρ = +0.907 / +0.870`).
* **Biomechanical Interpretation (Cautious *En-Bloc* Turning):** Consistent with Parkinsonian turning biomechanics (Crenna et al., 2007; Spildooren et al., 2013, 2019; Curtze et al., 2015; Mellone et al., 2016; Watson et al., 2021), larger positive outer-lateral MoS<sub>ML</sub> reflects a **cautious, compensatory *en-bloc* safety buffer** rather than superior agility. Directly across our `1,154` ground-truth turns, Freezers (`KUL-DT-T`) and OFF-Levodopa turns (`E-LC`) both slash peak pelvis yaw rate (`−32.7°/s`, `p = 8.9×10⁻⁴`; `−35.1°/s`, `p = 1.6×10⁻²⁴`), slow horizontal CoM speed (`−6.1 cm/s`, `p = 0.041`; `−9.8 cm/s`, `p = 2.6×10⁻⁷`), prolong double-limb support (`+7.3%`, `p = 0.033`; `+9.8%`, `p = 9.1×10⁻⁸`), and on `E-LC` tighten axial shoulder–pelvis twist (`−1.19°`, `p = 3.7×10⁻⁵`) while reducing lateral velocity sway (`−1.52 cm`, `p = 1.7×10⁻¹²`).

</details>

<details>
<summary><strong>4. 8-Scenario Realism &amp; Adversarial Stress Tests (All 593 <code>KUL-DT-T</code> Turns)</strong></summary>

<br>

| Stress-Test Scenario | Turn-IMM (Ours) | Gated World CV | World CV-Kalman | Offline Spline* |
| :--- | :---: | :---: | :---: | :---: |
| **Occlusion Duration Sweep (`0.25 → 0.50 → 0.75 s`)** | **`0.90 → 1.59 → 2.90 cm`** | `2.83 → 5.08 → 6.63 cm` | `4.39 → 5.38 → 6.28 cm` | `4.55 → 4.41 → 4.72 cm` |
| **Inner-Pivot Leg Occlusion (`0.50 s`)** | **`1.76 cm`** (`3.34%` Flip) | `3.32 cm` | `4.46 cm` | `4.99 cm` |
| **15 mm AR(1) 22-Joint Pose Noise + Swap** | **`3.99 cm`** (`6.10%` Flip) | `6.60 cm` | `6.74 cm` | `6.43 cm` |
| **Virtual Fixed-Camera Ray-Cast (`591/593` turns) + 10 mm Noise** | **`3.52 cm`** (`3.73%` Flip) | `4.56 cm` | `5.08 cm` | `5.56 cm` |
| **Overconfident Smooth Swap (`conf = 0.95` flat)** | **`1.78 cm`** (`2.11%` Flip) | `5.57 cm` | `5.58 cm` | `4.46 cm` |
| **Overconfident Hard Instant Swap (`conf = 0.95` flat)** | **`1.37 cm`** (`1.20%` Flip) | `7.27 cm` | `7.31 cm` | `5.37 cm` |
| **Noisy Pelvis-Yaw (`10°` AR(1), `φ = 0.92`) + Swap** | **`2.20 cm`** *(yaw `7.97° → 5.15°`)* | `5.56 cm` | `5.80 cm` | `5.08 cm` |
| **Combined Overconfident (`conf = 0.95`) + `10°` Pelvis-Yaw** | **`2.34 cm`** (`3.76%` Flip) | `5.94 cm` | `5.95 cm` | `5.14 cm` |

*Under **Whole-Body `10°` AR(1) Yaw Jitter + Swap**, Turn-IMM remains **`3.27 cm`** vs. `5.39–5.63 cm` across all baselines.*

</details>

<details>
<summary><strong>5. Two-Continent <code>2×2</code> Turn-IMM vs. 1-Mode Pelvis-Local KF Audit &amp; Single-Core Latency</strong></summary>

<br>

| Cohort & Rate | Variant | MoS<sub>ML</sub> MAE | Q4 Fast Turns MAE | Yaw-Rate RMSE | Subj `ρ` | LOSO `MPIW 90 / 95` | 1-Core CPU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`KUL-DT-T` 100 Hz** | `full_2x2` (`2P+2L`) | `1.59 cm` | `1.54 cm` | **`20.64°/s`** | `0.966` | `7.58` / **`10.45 cm`** | `1.15 ms/fr` |
| | `pelvis_imm_1limb` (`2P+1L`) | **`1.56 cm`** | **`1.34 cm`** | **`20.64°/s`** | `0.968` | **`7.41`** / `10.99 cm` | `1.10 ms/fr` |
| | `pure_1x1` (`1P+1L`) | `1.60 cm` | `1.47 cm` | `26.14°/s` | **`0.969`** | `7.60 / 12.02 cm` | `1.06 ms/fr` |
| **`E-LC` 120 Hz** *(Zero-Shot USA)* | **`full_2x2` (`2P+2L`)** | **`2.67 cm`** | **`3.28 cm`** | **`16.84°/s`** | **`0.963`** | **`11.43 / 16.02 cm`** | `1.09 ms/fr` |
| | `pelvis_imm_1limb` (`2P+1L`) | `2.84 cm` | `3.46 cm` | **`16.84°/s`** | `0.926` | `12.57 / 18.94 cm` | `1.08 ms/fr` |
| | `pure_1x1` (`1P+1L`) | `2.80 cm` | `3.34 cm` | `24.53°/s` | `0.917` | `12.62 / 19.36 cm` | `1.05 ms/fr` |
| **`E-LC` 30.0 Hz** *(Zero-Shot Video)* | **`full_2x2` (`2P+2L`)** | **`2.80 cm`** | **`3.32 cm`** | **`15.77°/s`** | **`0.926`** | **`13.51 / 18.11 cm`** | `1.12 ms/fr` |
| | `pure_1x1` (`1P+1L`) | `2.95 cm` | `3.38 cm` | `23.36°/s` | `0.874` | `14.09 / 18.77 cm` | `1.04 ms/fr` |

* **Transparent Finding:** On the home cohort (`KUL-DT-T`), the Pelvis-Local rotating frame + Tier-2 Gate drives most point-MAE gain (`1.56–1.60 cm`), whereas full `2×2` IMM is indispensable for **turn yaw-rate dynamics** (`−21% to −32%` RMSE across both continents), **95% conformal tail sharpness** (`10.45 vs. 12.02 cm` on KUL; `16.02 vs. 19.36 cm` on E-LC), and **unseen cross-site generalization** (`E-LC` Subject `ρ`: `0.963/0.926` vs. `0.917/0.874`) for just **`+0.05 ms/frame`**.
* **Single-Core Streaming Latency (`OMP/BLAS threads = 1`, Apple ARM64, 20 real `E-LC` turns):**
  * **Bit-Exact Causality:** `+99 m` future perturbation yields **`0.0` max diff** across `rec_pos`, `rec_vel`, `local_covs`, `floor_y_causal`, `l_pend_causal`, and `MC-MoS`.
  * **120 Hz MoCap:** `1.114 ms/frame` (**`897.4 Hz`**, `7.5×` real-time) end-to-end (`Turn-IMM + M=500 MC + Conformal Gate`).
  * **30.0 Hz Clinical Video:** **`1.103 ms/frame`** (**`906.5 Hz`**, **`30.2×` real-time headroom**, `< 3.4%` of the 33.33 ms budget).

</details>

---

## Quickstart

### 1. Instant Offline Verification (No Private Datasets Required, `~0.5 s`)

Verify bit-exact `0.0` causality, frame-by-frame streaming equivalence, overconfident `conf = 0.95` swap + `10°` pelvis-yaw recovery, tie-safe `AUPRC`, REML/Mundlak LMM recovery, and strict RFC-8259 JSON compliance out of the box:

```bash
git clone https://github.com/kusalxn0506/turn-mos-probabilistic-pd.git
cd turn-mos-probabilistic-pd

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m unittest discover -s tests -v
```

### 2. Full Two-Continent Benchmark Reproduction (Optional)

The benchmark scripts require two externally licensed datasets (gitignored under `data/` and `models/`):
1. **CARE-PD Dataset** — request access at [vida-adl/CARE-PD (HuggingFace)](https://huggingface.co/datasets/vida-adl/CARE-PD) and place `KUL-DT-T_canonical.pkl` and `E-LC.pkl` inside `data/`.
2. **SMPL Neutral Model** — register at [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de/) and place `SMPL_NEUTRAL.pkl` inside `models/smpl/`.

```bash
# Verify bit-exact causality (0.0 leak) & single-core streaming latency (~1.10 ms/frame)
python run_latency_benchmark.py

# Generate hero Figure 1 (24-subject strictly causal conformal Hof MoS_ML)
python run_probabilistic_eval.py

# Run full two-continent benchmarks, ablations, stress tests & mixed-effects LMMs
python run_full_study.py
python run_ablation_study.py
python run_imm_vs_1mode_audit.py
python run_cross_site_elc.py
python run_clinical_stats_audit.py
```

---

## Repository Structure

```text
turn_mos_gate/
├── src/
│   ├── kinematics.py               # Pure-NumPy SMPL FK, de Leva CoM, Soft-BoS & Classical Hof Outer-Lateral MoS_ML
│   ├── imm_filter.py               # Strictly causal TurnIMMOnlineTracker.step(), 3-Tier Anti-Swap Gate & CV baselines
│   ├── mc_mos.py                   # Vectorized M=500 Monte Carlo Soft-BoS propagation & tie-safe AUROC/AUPRC
│   └── corruption.py               # AR(1) / overconfident swaps, 10° yaw jitter, 22-joint noise, ray-cast occlusion
├── run_full_study.py               # 593-turn KUL-DT-T study (100 & 33.3 Hz), 27-subject LOSO conformal & clinical retention
├── run_ablation_study.py           # 593-turn ablation, duration sweep, overconfident conf=0.95 swap, 10° yaw & ray-cast audits
├── run_imm_vs_1mode_audit.py       # Two-continent 2×2 Turn-IMM vs. 1-mode Pelvis-Local KF probabilistic & fast-turn audit
├── run_cross_site_elc.py           # 561-bout deduplicated Emory E-LC validation (120 & 30.0 Hz), zero-shot vs. in-site LOSO
├── run_clinical_stats_audit.py     # Two-continent MWU, Paired-17 Wilcoxon, REML LMM, Mundlak W/B & kinematic mechanism audit
├── run_latency_benchmark.py        # Bit-exact causality assertion + single-core true frame-by-frame streaming latency
├── run_probabilistic_eval.py       # 24-subject probabilistic verification & hero Figure 1 generator
├── tests/
│   └── test_core_pipeline.py       # Self-contained offline verification suite (6/6 tests, ~0.5 s, zero dataset files)
├── outputs/                        # All 5 300 DPI publication figures and 6 strict RFC-8259 JSON summaries
├── requirements.txt                # Minimal dependencies (numpy, scipy, matplotlib)
├── LICENSE                         # MIT License
├── data/                           # [Gitignored] CARE-PD pickles (KUL-DT-T_canonical.pkl, E-LC.pkl)
└── models/                         # [Gitignored] SMPL_NEUTRAL.pkl under models/smpl/
```

---

## Citation & Disclaimer

If you build on this code or benchmark findings, please cite:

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

> **Clinical Disclaimer:** This codebase is developed strictly for academic computational biomechanics research. Model-derived Margin of Stability distributions and boundary-crossing probabilities $`\hat{P}(\text{MoS}_{ML} < 0 \mid \mathbf{z}_{1:t})`$ reflect kinematic uncertainty and are **not** clinical fall-risk diagnoses or medical advice.
