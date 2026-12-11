# From Occluded Joints to Uncertain Stability
### Strictly Causal Turn-Aware Probabilistic Biomechanical Assessment of Parkinsonian Turning

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Core: Pure NumPy / SciPy](https://img.shields.io/badge/Core-Pure%20NumPy%20%2F%20SciPy-013243.svg)](https://numpy.org/)
[![Benchmark: CARE-PD Two-Continent](https://img.shields.io/badge/CARE--PD-1%2C154%20Turns%20%7C%2084%20Subjects-brightgreen.svg)](https://huggingface.co/datasets/vida-adl/CARE-PD)
[![Causality: Verified 0.0 Leak](https://img.shields.io/badge/Causality-Bit--Exact%200.0%20Leak-success.svg)](#single-core-streaming-latency--causality)
[![Throughput: 907 Hz @ 1 Core](https://img.shields.io/badge/1--Core%20CPU-907%20Hz%20(30.2x%20RT)-blueviolet.svg)](#single-core-streaming-latency--causality)

> **Core Scientific Question:** *Can we trust markerless dynamic lateral stability metrics ($\text{XCoM}$ and Hof's outer-lateral Margin of Stability, $\text{MoS}_{ML}$) during Parkinsonian turning when monocular self-occlusion induces limb-swaps, and can calibrated probabilistic intervals protect clinical inference?*

Standard 3D pose benchmarks judge accuracy by spatial joint error (**MPJPE**). Dynamic balance indicators, however, scale directly with **Center of Mass velocity** ($\text{XCoM}_t = \mathbf{c}_t + \dot{\mathbf{c}}_t/\omega_0$). Across **1,154 Parkinsonian turning bouts and 84 unique participants from two continents** (`KUL-DT-T`, Belgium and `E-LC`, USA via CARE-PD), we demonstrate that deceptive mid-pivot contralateral limb-swaps inject $22\text{–}48\text{ cm/s}$ CoM velocity spikes into deterministic baselines—collapsing subject-level turning stability rankings ($\rho = 0.25\text{–}0.35$) and **erasing genuine mixed-effects clinical findings** on *both* continents (`KUL-DT-T` Freezer vs. Non-Freezer LMM $p = 0.112$; `E-LC` OFF vs. ON Levodopa LMM $p = 0.076$).

This repository implements a **100% strictly causal, frame-by-frame streaming** **Two-Stage Turn-Aware Interacting Multiple Model (`TurnIMMOnlineTracker`)** hardened with a **confidence-free contralateral-directed whole-leg CUSUM anti-swap gate** and **zero-lag multi-segment yaw fusion**, coupled with a **Vectorized $M=500$ Monte Carlo Soft-BoS Stability Engine** and **Regime-Conditional Split Conformal Abstention**, running end-to-end at **`1.103 ms/frame` (`906.5 Hz`, `30.2×` real-time headroom at 30 Hz)** on a single ARM64 CPU core.

---

## Visual Proof — Strictly Causal Conformal Hof Outer-Lateral $\text{MoS}_{ML}$

![Strictly Causal Conformal Hof Outer-Lateral MoS](outputs/mc_probabilistic_mos.png)

*During normal visible walking, Hof's outer-lateral $\text{MoS}_{ML}$ remains comfortably positive with tight 90%/95% conformal bands and zero false flags. Across the 0.50 s mid-pivot limb-swap occlusion (red shading), Causal CV-Kalman (dotted orange) plunges 20+ cm off ground truth, whereas strictly causal **Turn-IMM** (green) preserves the trajectory, expands uncertainty cleanly, and triggers the amber zero-straddling abstention gate only across the true outer-lateral boundary entry/exit transitions.*

---

## Validated Two-Continent Results (1,154 Turns | 84 Unique Subjects | 100% Strictly Causal)

All causal estimators (World CV-Kalman, Gated+Damped World CV, and frozen Turn-IMM) are evaluated strictly causally with **bit-exact zero future leakage** (`0.0` max diff under future perturbation), causal 5th-percentile floor height, causal pendulum length, and identical Classical Hof (2005/2008) Outer-Lateral $\text{MoS}_{ML}$.

### 1. Deterministic Reconstruction Across Two Continents & Four Sampling Rates (0.50 s Limb-Swap)

| Cohort & Rate | Method | Occ MPJPE | CoM Vel RMSE *(Occ / Reacq)* | Hof $\text{MoS}_{ML}$ MAE | Flip% *(Occ / Reacq)* | Subject $\rho$ / MAE |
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

### 2. Probabilistic Calibration & Clinical Abstention ($M = 500$ Monte Carlo + LOSO Conformal)

| Cohort & Regime | PICP 90 / 95% | Per-Subj PICP90 | MPIW 90% | Brier *(CV $\to$ MC)* | ECE | Flip AUROC | Flip AUPRC *(Lift vs. Base)* | Flip: Raw $\to$ Safe *(Flag%)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `KUL-DT-T` 100 Hz — LOSO Visible | `89.8 / 94.9%` | `88.8 ± 4.9%` | `3.3 cm` | `0.0033 → 0.0024` | `0.002` | `0.942` | `0.302` *(`101×`)* | `0.30% → 0.06%` (`1.4%`) |
| `KUL-DT-T` 100 Hz — LOSO Occ+Reacq | `92.6 / 97.2%` | `92.8 ± 4.0%` | `7.6 cm` | `0.0621 → 0.0132` | `0.011` | **`0.974`** | **`0.366`** *(`21.6×`)* | **`1.70% → 0.03%`** (`11.4%`) |
| `KUL-DT-T` 33.3 Hz — LOSO Occ+Reacq | `92.2 / 96.9%` | `92.4 ± 4.6%` | `8.6 cm` | `0.0577 → 0.0164` | `0.018` | **`0.967`** | **`0.376`** *(`17.2×`)* | **`2.19% → 0.07%`** (`14.0%`) |
| `E-LC` 120 Hz — Zero-Shot KUL $\to$ E-LC (Occ+Re) | `82.0 / 90.0%` | `81.7 ± 10.7%` | `8.2 cm` | `0.0728 → 0.0024` | **`0.003`** | **`0.996`** | **`0.278`** *(`92.1×`)* | **`0.30% → 0.00%`** (`2.2%`) |
| `E-LC` 120 Hz — In-Site 57-Subj LOSO (Occ+Re) | **`90.1 / 95.0%`** | `89.3 ± 8.6%` | `11.4 cm` | `0.0728 → 0.0028` | `0.006` | **`0.996`** | **`0.276`** *(`91.5×`)* | **`0.30% → 0.00%`** (`3.9%`) |
| `E-LC` 30.0 Hz — Zero-Shot KUL $\to$ E-LC (Occ+Re) | `81.2 / 89.6%` | `81.3 ± 8.9%` | `9.6 cm` | `0.0621 → 0.0035` | `0.005` | **`0.994`** | **`0.431`** *(`87.1×`)* | **`0.49% → 0.02%`** (`3.5%`) |
| `E-LC` 30.0 Hz — In-Site 57-Subj LOSO (Occ+Re) | **`90.0 / 95.1%`** | `90.0 ± 7.9%` | `13.5 cm` | `0.0621 → 0.0042` | `0.011` | **`0.994`** | **`0.426`** *(`86.1×`)* | **`0.49% → 0.01%`** (`6.4%`) |

* **Rare-Event AUPRC Transparency:** Because Turn-IMM already keeps raw sign-flips ultra-rare (`0.30%–2.19%` during occlusion; `0.09%–0.32%` visible), a random predictor has AUPRC equal to that tiny positive prevalence (`0.003–0.022`). Exact tie-safe AUPRC confirms **`17–92×` lift** over random prevalence during occlusion and **`101–580×` lift** on visible frames (`E-LC` `30 Hz` visible LOSO: `AUPRC = 0.525`, `580×` lift).

### 3. Clinical Mixed-Effects LMM & Paired-17 Within-Subject Inference Audit (`run_clinical_stats_audit.py`)

| Method | `KUL-DT-T` 100 Hz: Freezer vs. Non-Freezer LMM *(LRT $p$)* | `E-LC` 120 Hz: Full OFF vs. ON LMM *(N=561)* | `E-LC` 120 Hz: Paired-17 Within-Subj LMM *(N=273)* | `E-LC` Paired-17 Drug-Response $\Delta\rho$ / $\Delta\text{MAE}$ *(120 / 30 Hz)* | Clinical Audit |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ground-Truth** | **`+3.29 ± 1.26 cm`** *($p = 0.0107$, ICC `0.45`)* | **`+1.40 ± 0.41 cm`** *($p = 6.65\times 10^{-4}$)* | **`+1.14 ± 0.40 cm`** *($p = 0.0043$)* | `1.000 / 0.00` \| `1.000 / 0.00 cm` | Reference |
| Offline Spline\* | `+2.85 ± 1.08 cm` *($p = 0.0099$, `5.0 cm` bias)* | `+1.47 ± 0.45 cm` *($p = 0.0011$)* | `+1.14 ± 0.48 cm` *($p = 0.0165$)* | `0.441 / 1.34` \| `0.520 / 1.39 cm` | Non-Causal / Degraded $\Delta_i$ |
| World CV-Kalman | `+1.04 ± 0.66 cm` *($p = 0.1117$ — **erased**)* | `+0.91 ± 0.51 cm` *($p = 0.0759$ — **erased**)* | `+0.92 ± 0.56 cm` *($p = 0.1034$ — **erased**)* | **`-0.039` / `2.71`** \| **`-0.022` / `2.45 cm`** | **ALL LOST (Type II)** |
| Gated+Damped World CV | `+1.01 ± 0.89 cm` *($p = 0.2443$ — **erased**)* | `+1.92 ± 0.70 cm` *($p = 0.0064$, SE `+71%`)* | `+1.99 ± 0.82 cm` *($p = 0.0165$, SE `+107%`)* | **`-0.252` / `4.12`** \| **`+0.054` / `3.44 cm`** | **Type II + 30 Hz Type I** |
| **Turn-IMM (Ours)** | **`+3.52 ± 1.32 cm`** *($p = 0.0095$, ICC `0.48`)* | **`+1.70 ± 0.40 cm`** *($p = 2.95\times 10^{-5}$)* | **`+1.47 ± 0.40 cm`** *($p = 2.37\times 10^{-4}$)* | **`+0.907` / `0.47`** \| **`+0.870` / `0.65 cm`** | **ALL PRESERVED** |

* **Mundlak Within–Between `E-LC` Decomposition (`18` OFF / `56` ON subjects; `17` paired subjects contributing `273` bouts = `150` OFF / `123` ON):** Ground-truth `E-LC` exhibits **both** a genuine within-subject Levodopa effect ($\beta_{\text{within}} = +1.12 \pm 0.43\text{ cm}, p = 0.0088$ at `120 Hz`; $+1.13\text{ cm}, p = 0.0080$ at `30 Hz`) and a larger between-subject severity gap ($\beta_{\text{between}} = +4.24 \pm 1.32\text{ cm}, p = 0.0018$). World CV-Kalman erases **both** ($\beta_w$ $p=0.082$, $\beta_b$ $p=0.670$; Paired-17 LMM lost at both `120 Hz` $p=0.103$ and `30 Hz` $p=0.068$), and Gated-CV collapses individual patient drug responses ($\Delta_i = \text{OFF}_i - \text{ON}_i$, $\Delta\rho = -0.252 / +0.054$) while fabricating a `30 Hz` paired Wilcoxon false positive ($p=0.023$ vs. Ground-Truth $p=0.548$, whose right-skewed subject-level median is $-0.15\text{ cm}$). Frozen **Turn-IMM preserves both Mundlak components** ($\beta_w = +1.45, p = 6.17\times 10^{-4}$; $\beta_b = +4.49, p = 0.0013$ at `120 Hz`) and individual drug-response fidelity ($\Delta\rho = +0.907$ at `120 Hz`, $+0.870$ at `30 Hz`).
* **Why Freezers & OFF-Levodopa Show Larger Positive $\text{MoS}_{ML}$ (Cautious *En-Bloc* Turning Biomechanics):** Consistent with Parkinsonian turning biomechanics (Crenna et al., 2007; Spildooren et al., 2013, 2019; Curtze et al., 2015; Mellone et al., 2016; Watson et al., 2021), larger positive outer-lateral $\text{MoS}_{ML}$ reflects a **cautious, compensatory *en-bloc* safety buffer** rather than superior dynamic agility. Directly across our `1,154` ground-truth turns, Freezers (`KUL-DT-T`) and OFF-Levodopa turns (`E-LC`) both slash peak pelvis yaw rate (`97.6 vs. 129.0°/s`, `-32.7°/s`, $p = 8.9\times 10^{-4}$; `79.3 vs. 110.0°/s`, `-35.1°/s`, $p = 1.6\times 10^{-24}$), slow horizontal CoM speed (`-6.1 cm/s`, $p = 0.041$; `-9.8 cm/s`, $p = 2.6\times 10^{-7}$), prolong double-limb support (`+7.3%`, $p = 0.033$; `+9.8%`, $p = 9.1\times 10^{-8}$), and on `E-LC` tighten axial shoulder–pelvis twist (`3.66° vs. 4.75°`, `-1.19°`, $p = 3.7\times 10^{-5}$) while lowering lateral velocity sway $|v_{ML}|/\omega_0$ (`-1.52 cm`, $p = 1.7\times 10^{-12}$).

### 4. Realism & Adversarial Stress Audits Across All 593 `KUL-DT-T` Turns (`run_ablation_study.py`)

* **Occlusion Duration Sweep (`0.25 s → 0.50 s → 0.75 s`):** Turn-IMM **`0.90 → 1.59 → 2.90 cm`** vs. World CV-Kalman (`4.39 → 5.38 → 6.28 cm`) and Gated World CV (`2.83 → 5.08 → 6.63 cm`).
* **Inner-Pivot Leg Occlusion (`0.50 s`):** Turn-IMM **`1.76 cm`** (`86.9 mm` MPJPE, `3.34%` Flip) vs. Gated World CV (`3.32 cm`), World CV (`4.46 cm`), Offline Spline (`4.99 cm`).
* **15 mm AR(1) 22-Joint Monocular Pose Noise + Limb-Swap:** Turn-IMM **`3.99 cm`** (`6.10%` Flip) vs. Spline (`6.43 cm`), Gated World CV (`6.60 cm`), World CV (`6.74 cm`).
* **Virtual Fixed-Camera Ray-Cast Self-Occlusion + 10 mm AR(1) Noise (`591/593` turns naturally triggered):** Turn-IMM **`3.52 cm`** (`83.5 mm` MPJPE, `3.73%` Flip) vs. Gated World CV (`4.56 cm`), World CV (`5.08 cm`), Spline (`5.56 cm`).
* **Overconfident Smooth Limb-Swap (`conf = 0.95` flat, zero confidence dip):** Turn-IMM **`1.78 cm`** (`118.8 mm` MPJPE, `2.11%` Flip) vs. Offline Spline (`4.46 cm`), Gated World CV (`5.57 cm`), World CV (`5.58 cm`) — `-68%` vs. Gated-CV/CV.
* **Overconfident Hard Instant Swap (`conf = 0.95` flat):** Turn-IMM **`1.37 cm`** (`106.3 mm` MPJPE, `1.20%` Flip) vs. Spline (`5.37 cm`), Gated World CV (`7.27 cm`), World CV (`7.31 cm`) — `-81%` vs. Gated-CV/CV.
* **Noisy Pelvis-Yaw (`10°` AR(1) $\phi=0.92$) + Swap:** Turn-IMM **`2.20 cm`** (heading MAE attenuated `7.97° → 5.15°` zero-lag) vs. Spline (`5.08 cm`), Gated World CV (`5.56 cm`), World CV (`5.80 cm`); remains **`3.27 cm`** under **Whole-Body `10°` AR(1) Yaw Jitter** vs. `5.39–5.63 cm`.
* **Combined Overconfident (`conf = 0.95`) + `10°` AR(1) Pelvis-Yaw:** Turn-IMM **`2.34 cm`** (`3.76%` Flip) vs. Spline (`5.14 cm`), Gated World CV (`5.94 cm`), World CV (`5.95 cm`).

### 5. Two-Continent `2×2` Turn-IMM vs. 1-Mode Pelvis-Local KF Audit (`run_imm_vs_1mode_audit.py`)

Directly evaluates full `2×2` Turn-IMM (`use_turn_pelvis=True, single_mode_limb=False`) against `pelvis_imm_1limb` (`2P+1L`) and `pure_1x1` (`1P+1L`, zero IMM) across all `593` `KUL-DT-T` turns and all `561` zero-shot external `E-LC` bouts (`M=500` MC):

| Cohort & Rate | Variant | MoS MAE | Q4 Fast Turns MAE | Yaw-Rate RMSE | Subj Spearman $\rho$ | LOSO `MPIW 90/95` | 1-Core CPU Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`KUL-DT-T` 100 Hz** | `full_2x2` (`2P+2L`) | `1.59 cm` | `1.54 cm` | **`20.64°/s`** | `0.966` | `7.58` / **`10.45 cm`** | `1.15 ms/fr` |
| | `pelvis_imm_1limb` (`2P+1L`) | **`1.56 cm`** | **`1.34 cm`** | **`20.64°/s`** | `0.968` | **`7.41`** / `10.99 cm` | `1.10 ms/fr` |
| | `pure_1x1` (`1P+1L`) | `1.60 cm` | `1.47 cm` | `26.14°/s` | **`0.969`** | `7.60 / 12.02 cm` | `1.06 ms/fr` |
| **`E-LC` 120 Hz** | **`full_2x2` (`2P+2L`)** | **`2.67 cm`** | **`3.28 cm`** | **`16.84°/s`** | **`0.963`** | **`11.43 / 16.02 cm`** | `1.09 ms/fr` |
| *(Zero-Shot USA)* | `pelvis_imm_1limb` (`2P+1L`) | `2.84 cm` | `3.46 cm` | **`16.84°/s`** | `0.926` | `12.57 / 18.94 cm` | `1.08 ms/fr` |
| | `pure_1x1` (`1P+1L`) | `2.80 cm` | `3.34 cm` | `24.53°/s` | `0.917` | `12.62 / 19.36 cm` | `1.05 ms/fr` |
| **`E-LC` 30.0 Hz** | **`full_2x2` (`2P+2L`)** | **`2.80 cm`** | **`3.32 cm`** | **`15.77°/s`** | **`0.926`** | **`13.51 / 18.11 cm`** | `1.12 ms/fr` |
| *(Zero-Shot Video)* | `pure_1x1` (`1P+1L`) | `2.95 cm` | `3.38 cm` | `23.36°/s` | `0.874` | `14.09 / 18.77 cm` | `1.04 ms/fr` |

* **Transparent Finding:** On the pre-smoothed home cohort (`KUL-DT-T`), the Pelvis-Local rotating frame + Tier-2 Gate drives most point-MAE gain (`1.56–1.60 cm`), whereas full `2×2` IMM proves indispensable on **turn yaw-rate dynamics** (`−21–32%` RMSE across both continents), **95% conformal tail sharpness** (`10.45 vs. 12.02 cm` on KUL; `16.02 vs. 19.36 cm` on E-LC), and **unseen cross-site generalization** (`E-LC` `120/30 Hz`: MAE `2.67/2.80 vs. 2.80/2.95 cm`, Subject $\rho$ `0.963/0.926 vs. 0.917/0.874`) for just **`+0.05 ms/frame`**.

---

## Single-Core Streaming Latency & Causality

Measured strictly frame-by-frame (`TurnIMMOnlineTracker.step()` + `propagate_mc_mos_frame()` + online conformal gate) on a single ARM64 CPU thread (`OMP/BLAS threads = 1`, 20 real `E-LC` turns):
* **Bit-Exact Causality Invariance Verified:** Perturbing all future frames $t > t_{\text{cut}}$ by $+99\text{ m}$ yields `0.0` difference across `rec_pos`, `rec_vel`, `local_covs`, `floor_y_causal`, `l_pend_causal`, and `MC-MoS`.
* **120 Hz MoCap:** `1.114 ms/frame` (**`897.4 Hz`**, `7.5×` real-time) for full end-to-end `Turn-IMM + M=500 MC + Conformal Gate`.
* **30.0 Hz Clinical Video:** **`1.103 ms/frame`** (**`906.5 Hz`**, **`30.2×` real-time headroom**, `< 3.4%` of the 33.33 ms budget).

---

## Repository Structure

```text
turn_mos_gate/
├── src/
│   ├── kinematics.py               # Pure-NumPy SMPL FK, de Leva CoM, Soft-BoS & Classical Hof Outer-Lateral MoS_ML
│   ├── imm_filter.py               # Strictly causal TurnIMMOnlineTracker.step(), 3-Tier Anti-Swap Gate & causal CV baselines
│   ├── mc_mos.py                   # Vectorized M=500 Monte Carlo Soft-BoS propagation (batch + single-frame streaming)
│   └── corruption.py               # AR(1) limb-swap, 22-joint AR(1) pose noise, virtual camera ray-cast self-occlusion, Spline
├── run_full_study.py               # 593-turn KUL-DT-T study (100 & 33.3 Hz), 27-subject LOSO conformal & clinical retention
├── run_ablation_study.py           # 593-turn component ablation, duration sweep, inner-pivot, 15 mm noise & ray-cast audits
├── run_imm_vs_1mode_audit.py       # Two-continent 2-mode Turn-IMM vs 1-mode Pelvis-Local KF probabilistic & fast-turn audit
├── run_cross_site_elc.py           # 561-bout deduplicated Emory E-LC validation (120 & 30.0 Hz), zero-shot vs. in-site LOSO
├── run_clinical_stats_audit.py     # Two-continent Bout MWU, Subject MWU/Welch, Paired Wilcoxon & Sherman-Morrison REML LMM
├── run_latency_benchmark.py        # Bit-exact causality assertion + single-core true frame-by-frame streaming latency
├── run_probabilistic_eval.py       # 24-subject probabilistic verification & hero Figure 1 generator
├── tests/
│   └── test_core_pipeline.py       # Offline verification suite (0.0 causality, AUPRC, Mundlak LMM, RFC-8259 JSON; no dataset required)
├── outputs/                        # All 5 300 DPI publication figures and 6 strict RFC-8259 JSON summaries
├── requirements.txt                # Minimal dependencies (numpy, scipy, matplotlib)
├── LICENSE                         # MIT License
├── data/                           # [Gitignored] CARE-PD pickles (KUL-DT-T_canonical.pkl, E-LC.pkl)
└── models/                         # [Gitignored] SMPL_NEUTRAL.pkl under models/smpl/
```

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 0. Run fast offline verification suite (zero CARE-PD / SMPL files required, ~1-2 s)
python -m unittest discover -s tests -v

# 1. Verify bit-exact causality (0.0 leak) & single-core streaming latency (~1.10 ms/frame)
python run_latency_benchmark.py

# 2. Generate hero Figure 1 (24-subject strictly causal conformal Hof MoS_ML)
python run_probabilistic_eval.py

# 3. Run full two-continent benchmarks, ablations, realism audits & mixed-effects LMMs
python run_full_study.py
python run_ablation_study.py
python run_imm_vs_1mode_audit.py
python run_cross_site_elc.py
python run_clinical_stats_audit.py
```

---

## Citation & Disclaimer

```bibtex
@misc{nirmala2026turnmos,
  author       = {Nirmala, SWM Kusal},
  title        = {From Occluded Joints to Uncertain Stability: Strictly Causal Turn-Aware Probabilistic Biomechanical Assessment of Parkinsonian Turning},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/kusalxn0506/turn-mos-probabilistic-pd}}
}
```

> **Clinical Disclaimer:** This codebase is developed strictly for academic computational biomechanics research. Model-derived Margin of Stability distributions and boundary-crossing probabilities $\hat{P}(\text{MoS}_{ML} < 0 \mid \mathbf{z}_{1:t})$ reflect kinematic uncertainty and are **not** clinical fall-risk diagnoses or medical advice.
