# Milestone 3: Full-Cohort Clinical Study & 33.3 Hz Video-Rate Benchmark
# Evaluates all 593 turning trials (29 unique subjects: Freezer vs. Non-Freezer) from KUL-DT-T
# at both native 100 Hz and 3x-downsampled 33.3 Hz clinical video rate with strict LOSO calibration.
# Note: For academic research/informational purposes only; not a medical device.

import json
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

from src.kinematics import (
    load_smpl_skeleton,
    smpl_forward_kinematics,
    compute_biomechanics,
)
from src.imm_filter import reconstruct_turn_aware_imm
from src.mc_mos import (
    propagate_mc_mos,
    compute_empirical_crps,
    compute_roc_auc,
    causal_disturbed_mask,
)
from run_48hr_gate import (
    LEFT_LEG_JOINTS,
    RIGHT_LEG_JOINTS,
    inject_limb_swap_and_lag,
    reconstruct_spline,
    reconstruct_cv_kalman,
)
from run_imm_benchmark import compute_mos_ml_sequence

warnings.filterwarnings("ignore")

ALL_LEG_JOINTS = LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS
SIGMA_MEAS_CLEAN = 0.0035
MC_SAMPLES = 300


# =====================================================================
# 1. PARALLEL TRIAL WORKER (Runs 100 Hz + Exact 3x-Downsampled 33.3 Hz)
# =====================================================================
def _process_single_trial(task: tuple) -> dict | None:
    """
    Reconstructs 3D SMPL kinematics, screens for valid turns (>=75 deg, >=2.2s),
    injects realistic AR(1) contralateral limb-swap occlusion, and benchmarks
    Spline, 6-joint Causal CV-Kalman, and Turn-IMM + Monte Carlo at 100 Hz and 33.3 Hz.
    """
    idx_seed, subj_id, walk_id, pose, trans, fps_native, label, j_rest, parents = task

    if len(pose) < int(2.2 * fps_native):
        return None

    joints_100 = smpl_forward_kinematics(pose, trans, j_rest, parents)
    bio_100 = compute_biomechanics(joints_100, fps_native)
    yaw_span_deg = float(np.rad2deg(np.max(bio_100["yaw"]) - np.min(bio_100["yaw"])))
    if yaw_span_deg < 75.0:
        return None

    bio_100["mos_ml"] = compute_mos_ml_sequence(joints_100, bio_100)
    raw_glitch = bool(np.max(np.abs(np.diff(bio_100["yaw"]))) > 0.35)

    # Identify smoothed mid-pivot peak turn frame once at 100 Hz
    half_win_100 = int(0.25 * fps_native)
    edge_margin_100 = half_win_100 + int(0.75 * fps_native)
    yaw_rate_100 = bio_100["yaw_rate"]
    peak_t_100 = int(np.argmax(np.abs(yaw_rate_100[edge_margin_100:-edge_margin_100])) + edge_margin_100)
    occ_joints = LEFT_LEG_JOINTS if yaw_rate_100[peak_t_100] < 0 else RIGHT_LEG_JOINTS

    occ_100 = np.arange(peak_t_100 - half_win_100, peak_t_100 + half_win_100)
    reacq_100 = np.arange(peak_t_100 + half_win_100, peak_t_100 + half_win_100 + int(0.20 * fps_native))

    # Generate identical physical Limb-Swap/Lag corruption at 100 Hz
    rng = np.random.default_rng(1000 + idx_seed)
    obs_100, conf_100 = inject_limb_swap_and_lag(joints_100, occ_100, occ_joints, rng)

    out = {
        "subj_id": subj_id,
        "walk_id": walk_id,
        "label": label,
        "yaw_span_deg": yaw_span_deg,
        "raw_glitch": raw_glitch,
    }

    # Evaluate both native 100 Hz (stride=1) and 33.3 Hz clinical video rate (stride=3)
    for tag, stride in (("100hz", 1), ("33hz", 3)):
        fps = fps_native / float(stride)
        j_ref = joints_100[::stride]
        j_obs = obs_100[::stride]
        c_obs = conf_100[::stride]
        valid_swap = c_obs >= 0.35

        if stride == 1:
            b_ref = bio_100
        else:
            b_ref = compute_biomechanics(j_ref, fps, floor_y_ref=bio_100["floor_y"])
            b_ref["mos_ml"] = compute_mos_ml_sequence(j_ref, b_ref)

        occ_fr = np.unique(occ_100 // stride)
        reacq_fr = np.unique(reacq_100 // stride)
        reacq_fr = reacq_fr[(reacq_fr < len(j_ref)) & (~np.isin(reacq_fr, occ_fr))]
        eval_fr = np.concatenate([occ_fr, reacq_fr])

        vis_mask = np.ones(len(j_ref), dtype=bool)
        vis_mask[eval_fr] = False
        buf = max(int(0.25 * fps), 4)
        vis_mask[:buf] = False
        vis_mask[-buf:] = False
        vis_all = np.where(vis_mask)[0]
        # Subsample visible frames (every 5th at 100Hz, every 2nd at 33Hz) for lean IPC memory
        vis_sub = vis_all[:: (5 if stride == 1 else 2)]

        # 1. Offline Spline (Limb-Swap)
        sp_pos, sp_vel = reconstruct_spline(j_obs, valid_swap, occ_joints, fps)
        sp_bio = compute_biomechanics(sp_pos, fps, joints_vel=sp_vel, floor_y_ref=b_ref["floor_y"])
        sp_mos_ml = compute_mos_ml_sequence(sp_pos, sp_bio)

        # 2. Equalized 6-joint Causal CV-Kalman (Limb-Swap)
        cv_pos, cv_vel = reconstruct_cv_kalman(
            j_obs, valid_swap, ALL_LEG_JOINTS, fps, sigma_meas=SIGMA_MEAS_CLEAN
        )
        cv_bio = compute_biomechanics(cv_pos, fps, joints_vel=cv_vel, floor_y_ref=b_ref["floor_y"])
        cv_mos_ml = compute_mos_ml_sequence(cv_pos, cv_bio)

        # 3. Proposed 2-Mode Turn-Aware IMM + Monte Carlo Soft-BoS
        imm_out = reconstruct_turn_aware_imm(j_obs, c_obs, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN)
        imm_bio = compute_biomechanics(
            imm_out["rec_pos"], fps, joints_vel=imm_out["rec_vel"], floor_y_ref=b_ref["floor_y"]
        )
        imm_mos_ml = compute_mos_ml_sequence(imm_out["rec_pos"], imm_bio)

        mc_out = propagate_mc_mos(
            imm_out,
            floor_y=b_ref["floor_y"],
            l_pend=b_ref["l_pend"],
            n_samples=MC_SAMPLES,
            sigma_meas=SIGMA_MEAS_CLEAN,
            seed=5000 + idx_seed * 2 + (0 if stride == 1 else 1),
        )
        dist_mask = causal_disturbed_mask(imm_out["gated_mask"], tail_frames=max(int(round(0.20 * fps)), 3))

        # Deterministic point metrics per trial
        def _det_metrics(rec_pos, rec_bio, rec_ml):
            err_3d = np.linalg.norm(rec_pos[occ_fr] - j_ref[occ_fr], axis=-1) * 1000.0
            occ_mpjpe = float(np.mean(err_3d[:, occ_joints]))
            v_sq = np.sum((rec_bio["com_vel"][:, [0, 2]] - b_ref["com_vel"][:, [0, 2]]) ** 2, axis=-1)
            v_occ = float(np.sqrt(np.mean(v_sq[occ_fr])) * 100.0)
            v_reacq = float(np.sqrt(np.mean(v_sq[reacq_fr])) * 100.0)
            ml_mae = float(np.mean(np.abs(rec_ml[eval_fr] - b_ref["mos_ml"][eval_fr])) * 100.0)
            flips = (rec_ml < 0.0) != (b_ref["mos_ml"] < 0.0)
            return {
                "occ_mpjpe": occ_mpjpe,
                "vel_occ": v_occ,
                "vel_reacq": v_reacq,
                "mos_ml_mae": ml_mae,
                "flip_occ": float(np.mean(flips[occ_fr]) * 100.0),
                "flip_reacq": float(np.mean(flips[reacq_fr]) * 100.0),
                # Clinical turning biomarker: 5th-percentile MoS_ML during pivot occlusion+reacq
                "min_mos_ml_cm": float(np.percentile(rec_ml[eval_fr], 5) * 100.0),
            }

        # Store compact probabilistic arrays (eval + subsampled visible) for exact LOSO calibration
        out[tag] = {
            "det": {
                "Spline": _det_metrics(sp_pos, sp_bio, sp_mos_ml),
                "CV-Kalman": _det_metrics(cv_pos, cv_bio, cv_mos_ml),
                "Turn-IMM": _det_metrics(imm_out["rec_pos"], imm_bio, imm_mos_ml),
            },
            "gt_min_mos_ml_cm": float(np.percentile(b_ref["mos_ml"][eval_fr], 5) * 100.0),
            # Calibration pool arrays (full sequence compact summaries)
            "mos_ref": b_ref["mos_ml"].astype(np.float32),
            "mc_med": mc_out["median"].astype(np.float32),
            "mc_std": mc_out["std"].astype(np.float32),
            "mc_q05": mc_out["q05"].astype(np.float32),
            "mc_q95": mc_out["q95"].astype(np.float32),
            "mc_q025": mc_out["q025"].astype(np.float32),
            "mc_q975": mc_out["q975"].astype(np.float32),
            "mc_p_u": mc_out["p_unstable"].astype(np.float32),
            "cv_mos_ml": cv_mos_ml.astype(np.float32),
            "dist_mask": dist_mask,
            # Index partitions
            "occ_fr": occ_fr.astype(np.int32),
            "reacq_fr": reacq_fr.astype(np.int32),
            "eval_fr": eval_fr.astype(np.int32),
            "vis_sub": vis_sub.astype(np.int32),
            # Ensemble samples strictly on eval_fr & vis_sub for exact conformal CRPS/P(MoS<0)
            "samples_eval": mc_out["samples"][eval_fr].astype(np.float32),
            "samples_vis": mc_out["samples"][vis_sub].astype(np.float32),
        }

    return out


# =====================================================================
# 2. STRICT 29-SUBJECT LEAVE-ONE-SUBJECT-OUT CONFORMAL CALIBRATION
# =====================================================================
def run_subject_loso_conformal(records: list[dict], tag: str) -> dict:
    """
    Strictly leak-free Leave-One-Subject-Out (LOSO) normalized split conformal calibration
    across all unique subjects in `records`, conditioned ONLY on causal `dist_mask`.
    """
    sigma_floor = 0.003
    subjects = sorted({r["subj_id"] for r in records})

    # Precompute per-subject calibration score pools
    subj_clean_scores = {s: [] for s in subjects}
    subj_dist_scores = {s: [] for s in subjects}

    for r in records:
        d = r[tag]
        s_id = r["subj_id"]
        resid = np.abs(d["mos_ref"].astype(np.float64) - d["mc_med"].astype(np.float64))
        scale = np.maximum(d["mc_std"].astype(np.float64), sigma_floor)
        s_norm = resid / scale
        dm = d["dist_mask"]

        vis_clean = d["vis_sub"][~dm[d["vis_sub"]]]
        if len(vis_clean) > 0:
            subj_clean_scores[s_id].append(s_norm[vis_clean])
        if np.any(dm):
            subj_dist_scores[s_id].append(s_norm[dm])

    subj_clean_cat = {
        s: (np.concatenate(v) if v else np.array([], dtype=np.float64))
        for s, v in subj_clean_scores.items()
    }
    subj_dist_cat = {
        s: (np.concatenate(v) if v else np.array([], dtype=np.float64))
        for s, v in subj_dist_scores.items()
    }

    def _conf_q(arr: np.ndarray, alpha: float) -> float:
        n = len(arr)
        level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
        return float(np.quantile(arr, level))

    # Compute held-out conformal multipliers per unique subject
    subj_mults = {}
    for s_hold in subjects:
        sc_c = np.concatenate([v for s, v in subj_clean_cat.items() if s != s_hold and len(v) > 0])
        sc_d = np.concatenate([v for s, v in subj_dist_cat.items() if s != s_hold and len(v) > 0])
        subj_mults[s_hold] = (
            _conf_q(sc_c, 0.10),
            _conf_q(sc_c, 0.05),
            _conf_q(sc_d, 0.10),
            _conf_q(sc_d, 0.05),
        )

    # Apply held-out multipliers and aggregate evaluation arrays
    agg = {
        regime: {
            "y": [], "med": [], "cv": [],
            "lo90_raw": [], "hi90_raw": [], "lo95_raw": [], "hi95_raw": [],
            "lo90_cal": [], "hi90_cal": [], "lo95_cal": [], "hi95_cal": [],
            "p_u_raw": [], "p_u_cal": [], "crps_raw": [], "crps_cal": [],
            "label_is_freezer": [],
        }
        for regime in ("vis", "eval", "occ")
    }

    for r in records:
        d = r[tag]
        q90_c, q95_c, q90_d, q95_d = subj_mults[r["subj_id"]]
        is_f = (r["label"] == "freezer")

        for regime, idx_key, samp_key in (
            ("vis", "vis_sub", "samples_vis"),
            ("eval", "eval_fr", "samples_eval"),
        ):
            idx = d[idx_key]
            y = d["mos_ref"][idx].astype(np.float64)
            med = d["mc_med"][idx].astype(np.float64)
            std = np.maximum(d["mc_std"][idx].astype(np.float64), sigma_floor)
            cv = d["cv_mos_ml"][idx].astype(np.float64)
            dm = d["dist_mask"][idx]
            samps = d[samp_key].astype(np.float64)

            k90 = np.where(dm, q90_d, q90_c)
            k95 = np.where(dm, q95_d, q95_c)

            lo90_cal = med - k90 * std
            hi90_cal = med + k90 * std
            lo95_cal = med - k95 * std
            hi95_cal = med + k95 * std

            spread_mult = np.maximum(k90 / 1.64485, 1.0)
            samps_cal = med[:, None] + spread_mult[:, None] * (samps - med[:, None])

            p_u_raw = d["mc_p_u"][idx].astype(np.float64)
            p_u_cal = np.mean(samps_cal < 0.0, axis=1)
            crps_raw = compute_empirical_crps(samps, y)
            crps_cal = compute_empirical_crps(samps_cal, y)

            entry = {
                "y": y, "med": med, "cv": cv,
                "lo90_raw": d["mc_q05"][idx].astype(np.float64),
                "hi90_raw": d["mc_q95"][idx].astype(np.float64),
                "lo95_raw": d["mc_q025"][idx].astype(np.float64),
                "hi95_raw": d["mc_q975"][idx].astype(np.float64),
                "lo90_cal": lo90_cal, "hi90_cal": hi90_cal,
                "lo95_cal": lo95_cal, "hi95_cal": hi95_cal,
                "p_u_raw": p_u_raw, "p_u_cal": p_u_cal,
                "crps_raw": crps_raw, "crps_cal": crps_cal,
                "label_is_freezer": np.full(len(y), is_f, dtype=bool),
            }
            for k, v in entry.items():
                agg[regime][k].append(v)

            # Extract Occ-Only slice from the front of eval_fr
            if regime == "eval":
                n_occ = len(d["occ_fr"])
                for k, v in entry.items():
                    agg["occ"][k].append(v[:n_occ])

    return {
        regime: {k: np.concatenate(v) for k, v in data.items()}
        for regime, data in agg.items()
    }


def compute_regime_summary(data: dict, calibrated: bool = True, mask: np.ndarray | None = None) -> dict:
    """Compute full suite of probabilistic calibration, ECE, Brier, AUROC, and Abstention metrics."""
    if mask is None:
        mask = np.ones(len(data["y"]), dtype=bool)

    y = data["y"][mask]
    med = data["med"][mask]
    cv = data["cv"][mask]
    suf = "cal" if calibrated else "raw"

    lo90 = data[f"lo90_{suf}"][mask]
    hi90 = data[f"hi90_{suf}"][mask]
    lo95 = data[f"lo95_{suf}"][mask]
    hi95 = data[f"hi95_{suf}"][mask]
    p_u = data[f"p_u_{suf}"][mask]
    crps = data[f"crps_{suf}"][mask]

    y_u = (y < 0.0).astype(np.float64)
    imm_flip = (med < 0.0) != (y < 0.0)
    cv_flip = (cv < 0.0) != (y < 0.0)
    u_score = 1.0 - np.abs(2.0 * p_u - 1.0)

    # Expected Calibration Error (10 equal-width bins)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n_tot = len(p_u)
    for b in range(10):
        in_b = (p_u >= bins[b]) & (p_u <= bins[b + 1] if b == 9 else p_u < bins[b + 1])
        if np.any(in_b):
            ece += (np.sum(in_b) / n_tot) * abs(float(np.mean(y_u[in_b])) - float(np.mean(p_u[in_b])))

    flagged = (lo90 < 0.0) & (hi90 > 0.0)
    accepted = ~flagged
    res_flip = float(np.mean(imm_flip[accepted]) * 100.0) if np.any(accepted) else 0.0

    return {
        "n_frames": int(n_tot),
        "picp90": float(np.mean((y >= lo90) & (y <= hi90)) * 100.0),
        "picp95": float(np.mean((y >= lo95) & (y <= hi95)) * 100.0),
        "mpiw90": float(np.mean(hi90 - lo90) * 100.0),
        "mpiw95": float(np.mean(hi95 - lo95) * 100.0),
        "crps_cm": float(np.mean(crps) * 100.0),
        "brier_cv": float(np.mean(cv_flip)),
        "brier_mc": float(np.mean((p_u - y_u) ** 2)),
        "ece": float(ece),
        "flip_auroc": float(compute_roc_auc(imm_flip, u_score)),
        "raw_flip": float(np.mean(imm_flip) * 100.0),
        "safe_flip": res_flip,
        "flag_rate": float(np.mean(flagged) * 100.0),
    }


# =====================================================================
# 3. CLINICAL ASSOCIATION RETENTION (Subject Ranking & FoG Separation)
# =====================================================================
def evaluate_clinical_retention(records: list[dict], tag: str) -> dict:
    """
    Audits whether occlusion preserves:
      (1) Subject-level turning instability rankings (Spearman rho across all 29 subjects)
      (2) Trial-level turning instability rankings (Spearman rho across all 593 trials)
      (3) Freezer vs. Non-Freezer minimum MoS_ML group separation (Cohen's d & Mann-Whitney p)
    """
    gt_t, sp_t, cv_t, imm_t, lbl_t = [], [], [], [], []
    by_subj = {}

    for r in records:
        d = r[tag]
        s_id = r["subj_id"]
        is_f = (r["label"] == "freezer")
        g_val = d["gt_min_mos_ml_cm"]
        sp_val = d["det"]["Spline"]["min_mos_ml_cm"]
        cv_val = d["det"]["CV-Kalman"]["min_mos_ml_cm"]
        im_val = d["det"]["Turn-IMM"]["min_mos_ml_cm"]

        gt_t.append(g_val)
        sp_t.append(sp_val)
        cv_t.append(cv_val)
        imm_t.append(im_val)
        lbl_t.append(is_f)

        by_subj.setdefault(s_id, {"is_f": is_f, "gt": [], "sp": [], "cv": [], "im": []})
        by_subj[s_id]["gt"].append(g_val)
        by_subj[s_id]["sp"].append(sp_val)
        by_subj[s_id]["cv"].append(cv_val)
        by_subj[s_id]["im"].append(im_val)

    s_gt = np.array([np.mean(v["gt"]) for v in by_subj.values()])
    s_sp = np.array([np.mean(v["sp"]) for v in by_subj.values()])
    s_cv = np.array([np.mean(v["cv"]) for v in by_subj.values()])
    s_im = np.array([np.mean(v["im"]) for v in by_subj.values()])
    s_f = np.array([v["is_f"] for v in by_subj.values()], dtype=bool)

    def _group_stats(vals, f_mask):
        v_f, v_nf = vals[f_mask], vals[~f_mask]
        pooled = np.sqrt(0.5 * (np.var(v_f, ddof=1) + np.var(v_nf, ddof=1)))
        d_eff = float((np.mean(v_f) - np.mean(v_nf)) / max(pooled, 1e-8))
        _, p_val = mannwhitneyu(v_f, v_nf, alternative="two-sided")
        return {
            "freezer_mean": float(np.mean(v_f)),
            "nonfreezer_mean": float(np.mean(v_nf)),
            "cohens_d": d_eff,
            "mwu_p": float(p_val),
        }

    lbl_arr = np.array(lbl_t, dtype=bool)
    gt_arr, sp_arr, cv_arr, imm_arr = map(np.array, (gt_t, sp_t, cv_t, imm_t))

    return {
        "n_subjects": len(by_subj),
        "n_freezer_subjs": int(np.sum(s_f)),
        "n_nonfreezer_subjs": int(np.sum(~s_f)),
        "trial_spearman": {
            "Spline": float(spearmanr(gt_arr, sp_arr).statistic),
            "CV-Kalman": float(spearmanr(gt_arr, cv_arr).statistic),
            "Turn-IMM": float(spearmanr(gt_arr, imm_arr).statistic),
        },
        "subject_spearman": {
            "Spline": float(spearmanr(s_gt, s_sp).statistic),
            "CV-Kalman": float(spearmanr(s_gt, s_cv).statistic),
            "Turn-IMM": float(spearmanr(s_gt, s_im).statistic),
        },
        "subject_mae_cm": {
            "Spline": float(np.mean(np.abs(s_sp - s_gt))),
            "CV-Kalman": float(np.mean(np.abs(s_cv - s_gt))),
            "Turn-IMM": float(np.mean(np.abs(s_im - s_gt))),
        },
        "trial_fog_separation": {
            "Ground-Truth": _group_stats(gt_arr, lbl_arr),
            "Spline": _group_stats(sp_arr, lbl_arr),
            "CV-Kalman": _group_stats(cv_arr, lbl_arr),
            "Turn-IMM": _group_stats(imm_arr, lbl_arr),
        },
        "raw_subject_arrays": {
            "s_gt": s_gt, "s_cv": s_cv, "s_im": s_im, "s_f": s_f,
        },
    }


# =====================================================================
# 4. PUBLICATION-GRADE FIGURES
# =====================================================================
def plot_calibration_and_abstention(agg_100: dict, agg_33: dict, out_path: Path) -> None:
    """Figure A: Reliability Diagram + Selective Abstention Risk-Coverage Curve (N=593)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7))

    # --- Panel 1: Reliability Diagram on Occ+Reacq ---
    ax1.plot([0, 1], [0, 1], "k--", lw=1.3, label="Perfect Calibration")
    for label, d_eval, cal, color, marker in (
        ("Raw Turn-IMM MC (100 Hz)", agg_100["eval"], False, "#ff7f0e", "s"),
        ("LOSO Conformal MC (100 Hz)", agg_100["eval"], True, "#2ca02c", "o"),
        ("LOSO Conformal MC (33.3 Hz)", agg_33["eval"], True, "#1f77b4", "^"),
    ):
        p_u = d_eval["p_u_cal" if cal else "p_u_raw"]
        y_u = (d_eval["y"] < 0.0).astype(np.float64)
        bins = np.linspace(0.0, 1.0, 11)
        xs, ys = [], []
        for b in range(10):
            in_b = (p_u >= bins[b]) & (p_u <= bins[b + 1] if b == 9 else p_u < bins[b + 1])
            if np.sum(in_b) >= 20:
                xs.append(float(np.mean(p_u[in_b])))
                ys.append(float(np.mean(y_u[in_b])))
        s = compute_regime_summary(d_eval, calibrated=cal)
        ax1.plot(xs, ys, color=color, marker=marker, lw=2.0, ms=6, label=f"{label} (ECE={s['ece']:.3f})")

    ax1.set_title("Reliability Diagram — Mid-Pivot Occlusion + Reacq (N=593)")
    ax1.set_xlabel("Predicted Instability Probability P(MoS_ML < 0)")
    ax1.set_ylabel("Empirical Frequency (True MoS_ML < 0)")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.3)

    # --- Panel 2: Selective Abstention Risk-Coverage Curve ---
    for label, d_eval, color, ls in (
        ("Turn-IMM Conformal (100 Hz, Occ+Reacq)", agg_100["eval"], "#2ca02c", "-"),
        ("Turn-IMM Conformal (33.3 Hz, Occ+Reacq)", agg_33["eval"], "#1f77b4", "-."),
        ("Turn-IMM Conformal (100 Hz, Occ Only)", agg_100["occ"], "#6a3d9a", "--"),
    ):
        y = d_eval["y"]
        med = d_eval["med"]
        p_u = d_eval["p_u_cal"]
        flips = (med < 0.0) != (y < 0.0)
        # Confidence = |2p - 1| in [0, 1]; sort descending to retain most confident frames first
        conf_score = np.abs(2.0 * p_u - 1.0)
        order = np.argsort(-conf_score)
        flips_sorted = flips[order]
        cum_err = np.cumsum(flips_sorted) / np.arange(1, len(flips_sorted) + 1)
        cov_grid = np.linspace(0.15, 1.0, 60)
        idxs = np.clip((cov_grid * len(flips_sorted)).astype(int) - 1, 0, len(flips_sorted) - 1)
        ax2.plot(cov_grid * 100.0, cum_err[idxs] * 100.0, color=color, ls=ls, lw=2.1, label=label)

    # Horizontal baseline: Deterministic Causal CV-Kalman (cannot abstain!)
    cv_flip_100 = float(np.mean(((agg_100["eval"]["cv"] < 0.0) != (agg_100["eval"]["y"] < 0.0))) * 100.0)
    ax2.axhline(cv_flip_100, color="#d62728", ls=":", lw=1.8, label=f"Causal CV-Kalman (No Uncertainty: {cv_flip_100:.1f}%)")

    ax2.set_title("Risk-Coverage Abstention Curve (Limb-Swap Occlusion)")
    ax2.set_xlabel("Retained Clinical Frames (%)")
    ax2.set_ylabel("Silent Stability Decision-Flip Rate (%)")
    ax2.set_xlim(15, 102)
    ax2.set_ylim(0, max(cv_flip_100 + 5.0, 40.0))
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.1)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_clinical_retention(clin_100: dict, det_100: dict, det_33: dict, out_path: Path) -> None:
    """Figure B: Subject-Level Stability Ranking Retention + 100 Hz vs. 33.3 Hz Generalization."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7))

    # --- Panel 1: Subject-Level Turning Stability Retention (29 Unique Subjects) ---
    arr = clin_100["raw_subject_arrays"]
    s_gt, s_cv, s_im, s_f = arr["s_gt"], arr["s_cv"], arr["s_im"], arr["s_f"]
    lo = min(float(np.min(s_gt)), float(np.min(s_cv)), float(np.min(s_im))) - 1.5
    hi = max(float(np.max(s_gt)), float(np.max(s_cv)), float(np.max(s_im))) + 1.5

    ax1.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="Ideal Identity (y = x)")
    ax1.scatter(
        s_gt, s_cv, color="#ff7f0e", marker="x", s=55, alpha=0.85,
        label=f"CV-Kalman (ρ={clin_100['subject_spearman']['CV-Kalman']:.3f}, MAE={clin_100['subject_mae_cm']['CV-Kalman']:.2f}cm)"
    )
    ax1.scatter(
        s_gt[s_f], s_im[s_f], color="#2ca02c", marker="o", s=60, edgecolor="black", lw=0.6,
        label=f"Turn-IMM Freezer (ρ={clin_100['subject_spearman']['Turn-IMM']:.3f}, MAE={clin_100['subject_mae_cm']['Turn-IMM']:.2f}cm)"
    )
    ax1.scatter(
        s_gt[~s_f], s_im[~s_f], color="#1f77b4", marker="^", s=62, edgecolor="black", lw=0.6,
        label="Turn-IMM Non-Freezer"
    )
    ax1.set_title(f"Subject-Level Turning Stability Retention (n={clin_100['n_subjects']} Subjects)")
    ax1.set_xlabel("Ground-Truth 5th-Pct Turning MoS_ML (cm)")
    ax1.set_ylabel("Reconstructed 5th-Pct Turning MoS_ML (cm)")
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=7.8)

    # --- Panel 2: 100 Hz MoCap vs. 33.3 Hz Clinical Video Rate (MoS_ML MAE) ---
    methods = ["Spline", "CV-Kalman", "Turn-IMM"]
    x = np.arange(len(methods))
    width = 0.34
    mae_100 = [det_100[m]["mos_ml_mae"] for m in methods]
    mae_33 = [det_33[m]["mos_ml_mae"] for m in methods]

    b1 = ax2.bar(x - width / 2, mae_100, width, color="#2ca02c", alpha=0.85, label="Native 100 Hz (MoCap)")
    b2 = ax2.bar(x + width / 2, mae_33, width, color="#1f77b4", alpha=0.85, label="33.3 Hz (Clinical Video Rate)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)

    ax2.set_title("Frame-Rate Robustness Under Limb-Swap (N=593 Turns)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Offline Spline\n(Limb-Swap)", "Causal CV-Kalman\n(Limb-Swap)", "Proposed Turn-IMM\n(Limb-Swap)"])
    ax2.set_ylabel("Turning MoS_ML MAE (cm)")
    ax2.set_ylim(0, max(mae_100 + mae_33) + 1.1)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


# =====================================================================
# 5. MAIN EXECUTION
# =====================================================================
def main():
    t0 = time.time()
    j_rest, parents = load_smpl_skeleton("models/smpl/SMPL_NEUTRAL.pkl")
    with open("data/KUL-DT-T_canonical.pkl", "rb") as f:
        dataset = pickle.load(f)

    tasks = []
    idx_seed = 0
    for subj_id in sorted(dataset.keys()):
        walks = dataset[subj_id]
        for walk_id in sorted(walks.keys()):
            item = walks[walk_id]
            pose = np.asarray(item["pose"])
            trans = np.asarray(item["trans"])
            fps = float(item.get("fps", 100.0))
            label = str(item.get("other", "unknown"))
            tasks.append((idx_seed, subj_id, walk_id, pose, trans, fps, label, j_rest, parents))
            idx_seed += 1

    n_workers = min(8, os.cpu_count() or 4)
    print(f"Launching Full-Cohort KUL-DT-T Study across {len(tasks)} walks using {n_workers} CPU workers...")

    records = []
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_process_single_trial, tasks, chunksize=8):
            done_cnt += 1
            if res is not None:
                records.append(res)
            if done_cnt % 150 == 0 or done_cnt == len(tasks):
                print(f"  Processed {done_cnt}/{len(tasks)} walks -> {len(records)} valid turns so far ({time.time() - t0:.1f}s)")

    n_f = sum(1 for r in records if r["label"] == "freezer")
    n_nf = sum(1 for r in records if r["label"] == "nonfreezer")
    n_subjs = len({r["subj_id"] for r in records})
    n_glitch = sum(1 for r in records if r["raw_glitch"])
    print(
        f"\nCompleted {len(records)} valid turning trials across {n_subjs} unique subjects "
        f"({n_f} Freezer | {n_nf} Non-Freezer; {n_glitch} raw MoCap yaw-glitch clips flagged for transparency).\n"
    )

    summary_export = {
        "n_trials": len(records),
        "n_freezers": n_f,
        "n_nonfreezers": n_nf,
        "n_subjects": n_subjs,
        "n_raw_glitches": n_glitch,
    }

    det_tables = {}
    agg_by_rate = {}

    for tag, rate_label in (("100hz", "Native 100 Hz"), ("33hz", "Clinical 33.3 Hz")):
        # Table 1A: Deterministic comparison
        det_summary = {}
        print("=" * 114)
        print(f"TABLE 1A — DETERMINISTIC RECONSTRUCTION UNDER LIMB-SWAP ({rate_label}, N={len(records)} Turns, {n_subjs} Subjects)")
        print("=" * 114)
        print(f"{'Method':<18} | {'Occ MPJPE':>10} | {'Vel (Occ / Reacq)':>19} | {'MoS_ML MAE':>11} | {'ML Flip% (Occ / Reacq)':>23}")
        print("-" * 114)
        for m_name in ("Spline", "CV-Kalman", "Turn-IMM"):
            m_vals = [r[tag]["det"][m_name] for r in records]
            d_m = {
                k: float(np.mean([x[k] for x in m_vals]))
                for k in ("occ_mpjpe", "vel_occ", "vel_reacq", "mos_ml_mae", "flip_occ", "flip_reacq")
            }
            det_summary[m_name] = d_m
            print(
                f"{m_name:<18} | {d_m['occ_mpjpe']:7.1f} mm | "
                f"{d_m['vel_occ']:6.1f} / {d_m['vel_reacq']:6.1f} cm/s | "
                f"{d_m['mos_ml_mae']:8.2f} cm | "
                f"{d_m['flip_occ']:7.1f}% / {d_m['flip_reacq']:7.1f}%"
            )
        print("=" * 114 + "\n")
        det_tables[tag] = det_summary

        # Table 1B: Probabilistic Calibration & Abstention (29-Subject LOSO)
        agg = run_subject_loso_conformal(records, tag)
        agg_by_rate[tag] = agg

        print("=" * 130)
        print(f"TABLE 1B — {n_subjs}-SUBJECT LOSO PROBABILISTIC CALIBRATION & ABSTENTION ({rate_label}, N={len(records)} Turns)")
        print("=" * 130)
        print(
            f"{'Regime & Calibration':<31} | {'PICP 90/95':>12} | {'MPIW 90/95':>12} | {'CRPS':>7} | "
            f"{'Brier (CV->MC)':>14} | {'ECE':>5} | {'AUROC':>6} | {'Flip: Raw->Safe (Flag%)':>23}"
        )
        print("-" * 130)

        prob_summary = {}
        for row_name, reg_key, use_cal in (
            ("Raw MC (Visible)", "vis", False),
            ("Raw MC (Occ+Reacq)", "eval", False),
            ("LOSO Conformal (Visible)", "vis", True),
            ("LOSO Conformal (Occ+Reacq)", "eval", True),
            ("LOSO Conformal (Occ Only)", "occ", True),
        ):
            s = compute_regime_summary(agg[reg_key], calibrated=use_cal)
            prob_summary[row_name] = s
            print(
                f"{row_name:<31} | {s['picp90']:5.1f}/{s['picp95']:5.1f}% | "
                f"{s['mpiw90']:4.1f}/{s['mpiw95']:4.1f} cm | {s['crps_cm']:4.2f} cm | "
                f"{s['brier_cv']:.3f} -> {s['brier_mc']:.3f} | {s['ece']:.3f} | "
                f"{s['flip_auroc']:6.3f} | {s['raw_flip']:4.1f}% -> {s['safe_flip']:4.1f}% ({s['flag_rate']:4.1f}%)"
            )

        # Freezer vs. Non-Freezer subgroup split on Occ+Reacq
        print("-" * 130)
        f_mask = agg["eval"]["label_is_freezer"]
        for sub_name, m_sub in (("Subgroup: Freezer (Occ+Reacq)", f_mask), ("Subgroup: Non-Freezer (Occ+Re)", ~f_mask)):
            s = compute_regime_summary(agg["eval"], calibrated=True, mask=m_sub)
            prob_summary[sub_name] = s
            print(
                f"{sub_name:<31} | {s['picp90']:5.1f}/{s['picp95']:5.1f}% | "
                f"{s['mpiw90']:4.1f}/{s['mpiw95']:4.1f} cm | {s['crps_cm']:4.2f} cm | "
                f"{s['brier_cv']:.3f} -> {s['brier_mc']:.3f} | {s['ece']:.3f} | "
                f"{s['flip_auroc']:6.3f} | {s['raw_flip']:4.1f}% -> {s['safe_flip']:4.1f}% ({s['flag_rate']:4.1f}%)"
            )
        print("=" * 130 + "\n")

        summary_export[tag] = {"deterministic": det_summary, "probabilistic": prob_summary}

    # Table 2: Clinical Association & Ranking Retention (100 Hz & 33.3 Hz)
    clin_100 = evaluate_clinical_retention(records, "100hz")
    clin_33 = evaluate_clinical_retention(records, "33hz")

    print("=" * 114)
    print(f"TABLE 2 — CLINICAL ASSOCIATION RETENTION (5th-Pct Turning MoS_ML across {n_subjs} Subjects / {len(records)} Turns)")
    print("=" * 114)
    print(f"{'Method (100 Hz)':<16} | {'Subj Spearman ρ':>15} | {'Trial Spearman ρ':>16} | {'Subj MAE':>9} | {'FoG vs Non-FoG Cohen d (p-val)':>32}")
    print("-" * 114)
    for m_name in ("Ground-Truth", "Spline", "CV-Kalman", "Turn-IMM"):
        gs = clin_100["trial_fog_separation"][m_name]
        s_rho = 1.000 if m_name == "Ground-Truth" else clin_100["subject_spearman"][m_name]
        t_rho = 1.000 if m_name == "Ground-Truth" else clin_100["trial_spearman"][m_name]
        s_mae = 0.00 if m_name == "Ground-Truth" else clin_100["subject_mae_cm"][m_name]
        print(
            f"{m_name:<16} | {s_rho:15.3f} | {t_rho:16.3f} | {s_mae:6.2f} cm | "
            f"d = {gs['cohens_d']:+.3f} (p = {gs['mwu_p']:.3e})"
        )
    print("=" * 114)

    # Save figures & machine-readable JSON summary
    Path("outputs").mkdir(exist_ok=True)
    fig_a = Path("outputs/study_calibration_and_abstention.png")
    fig_b = Path("outputs/study_clinical_retention.png")
    plot_calibration_and_abstention(agg_by_rate["100hz"], agg_by_rate["33hz"], fig_a)
    plot_clinical_retention(clin_100, det_tables["100hz"], det_tables["33hz"], fig_b)

    # Strip numpy arrays before JSON export
    clin_100_json = {k: v for k, v in clin_100.items() if k != "raw_subject_arrays"}
    clin_33_json = {k: v for k, v in clin_33.items() if k != "raw_subject_arrays"}
    summary_export["clinical_retention_100hz"] = clin_100_json
    summary_export["clinical_retention_33hz"] = clin_33_json

    json_path = Path("outputs/full_study_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary_export, f, indent=2)

    print(f"\nSaved Figure A -> {fig_a}")
    print(f"Saved Figure B -> {fig_b}")
    print(f"Saved JSON     -> {json_path}")
    print(f"Total Runtime  -> {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
